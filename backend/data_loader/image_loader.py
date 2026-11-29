"""Load single-frame PNG and JPEG images into NumPy arrays.

Pixel orientation follows the encoded raster. EXIF orientation is preserved as
metadata and is not applied automatically. Palette images are expanded using
their palette to RGB or RGBA, and CMYK JPEGs are converted to RGB; both
conversions are reported in result metadata and warnings.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Optional
import warnings

import numpy as np
from PIL import Image, UnidentifiedImageError


DEFAULT_MAX_FILE_SIZE_BYTES = 256 * 1024 * 1024
_SUPPORTED_FORMATS = {"PNG", "JPEG"}
_SUPPORTED_EXTENSIONS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
_INFO_KEYS = {
    "adobe",
    "adobe_transform",
    "chromaticity",
    "dpi",
    "gamma",
    "icc_profile",
    "jfif",
    "jfif_density",
    "jfif_unit",
    "jfif_version",
    "progressive",
    "progression",
    "srgb",
    "transparency",
}


@dataclass
class ImageMetadata:
    """Source and decoded properties for one image."""

    filename: Optional[str]
    source_format: str
    original_mode: str
    decoded_mode: str
    width: int
    height: int
    channels: int
    dtype: str
    bit_depth: int
    file_size_bytes: int
    color_mode: str
    exif_orientation: Optional[int] = None
    exif_orientation_applied: bool = False
    conversion: Optional[str] = None
    image_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ImageLoadResult:
    """Result of loading an image without applying image preprocessing."""

    status: str
    image: Optional[np.ndarray] = None
    metadata: Optional[ImageMetadata] = None
    warnings: list[str] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def success(self) -> bool:
        """Whether an image was decoded successfully."""
        return self.status == "success" and self.image is not None


@contextmanager
def _open_source(source: Any) -> Iterator[tuple[BinaryIO, int, Optional[str]]]:
    """Open a path or borrow a seekable binary stream without closing it."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Image file does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"Image path is not a file: {path}")
        file_size = path.stat().st_size
        with path.open("rb") as stream:
            yield stream, file_size, path.name
        return

    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
        with BytesIO(raw) as stream:
            yield stream, len(raw), None
        return

    if not hasattr(source, "read"):
        raise TypeError(
            "source must be a file path, bytes, or a seekable binary file-like object"
        )
    if not hasattr(source, "seek") or not hasattr(source, "tell"):
        raise TypeError("file-like image sources must support seek() and tell()")
    if hasattr(source, "seekable") and not source.seekable():
        raise TypeError("file-like image sources must be seekable")

    original_position = source.tell()
    try:
        source.seek(0, 2)
        file_size = source.tell()
        source.seek(0)
        probe = source.read(0)
        if isinstance(probe, str):
            raise TypeError("image source must be opened in binary mode")
        source.seek(0)
        filename_value = getattr(source, "name", None)
        filename = Path(str(filename_value)).name if filename_value else None
        yield source, file_size, filename
    finally:
        source.seek(original_position)


def _failure(message: str, warnings_found: Optional[list[str]] = None) -> ImageLoadResult:
    return ImageLoadResult(
        status="error",
        warnings=list(warnings_found or []),
        error=message,
    )


def _check_name_format(filename: Optional[str], source_format: str) -> Optional[str]:
    if not filename:
        return None
    suffix = Path(filename).suffix.casefold()
    if not suffix:
        return None
    expected_format = _SUPPORTED_EXTENSIONS.get(suffix)
    if expected_format is None:
        return f"Unsupported image extension {suffix!r}; supported extensions are .png, .jpg, and .jpeg."
    if expected_format != source_format:
        return (
            f"Image extension {suffix!r} does not match the detected "
            f"{source_format} content."
        )
    return None


def _color_mode(mode: str, array: np.ndarray) -> str:
    if array.ndim == 2:
        return "grayscale"
    if array.ndim == 3 and array.shape[2] == 3:
        return "rgb"
    if array.ndim == 3 and array.shape[2] == 4:
        return "rgba"
    raise ValueError(f"Decoded image mode {mode!r} has an unsupported array shape {array.shape}.")


def _extract_info(image: Image.Image) -> dict[str, Any]:
    """Retain common color, density, transparency, and encoding metadata."""
    return {key: image.info[key] for key in _INFO_KEYS if key in image.info}


def _exif_orientation(image: Image.Image) -> Optional[int]:
    try:
        value = image.getexif().get(274)
        return int(value) if value is not None else None
    except (OSError, TypeError, ValueError):
        return None


def _decode_array(image: Image.Image) -> tuple[np.ndarray, Optional[str]]:
    """Apply only the documented mode conversions and return an owned array."""
    mode = image.mode
    conversion: Optional[str] = None
    decoded = image

    if mode == "P":
        if "transparency" in image.info:
            decoded = image.convert("RGBA")
            conversion = "palette expanded through its palette to RGBA (transparency preserved)"
        else:
            decoded = image.convert("RGB")
            conversion = "palette expanded through its palette to RGB"
    elif mode == "CMYK":
        decoded = image.convert("RGB")
        conversion = "CMYK converted to RGB using Pillow's standard conversion"
    elif mode == "1":
        decoded = image.convert("L")
        conversion = "1-bit grayscale expanded to 8-bit grayscale"
    elif mode == "LA":
        decoded = image.convert("RGBA")
        conversion = "grayscale with alpha converted to RGBA"
    elif mode == "YCbCr":
        decoded = image.convert("RGB")
        conversion = "YCbCr converted to RGB"
    elif mode not in {"L", "RGB", "RGBA", "I;16", "I;16L", "I;16B"}:
        raise ValueError(f"Unsupported decoded image mode {mode!r}.")

    if decoded.mode == "I":
        # Pillow may expose 16-bit PNG grayscale as mode I on some plugin or
        # file variants. Retain unsigned 16-bit samples only when the range fits.
        values = np.asarray(decoded)
        if image.format == "PNG" and values.size and values.min() >= 0 and values.max() <= 65535:
            array = values.astype(np.uint16, copy=True)
            conversion = conversion or "16-bit PNG grayscale represented as unsigned 16-bit samples"
        else:
            raise ValueError("32-bit integer grayscale images are not supported in this loader.")
    else:
        array = np.asarray(decoded).copy()

    return array, conversion


def load_image(
    source: Any,
    *,
    max_file_size_bytes: Optional[int] = DEFAULT_MAX_FILE_SIZE_BYTES,
) -> ImageLoadResult:
    """Load a single PNG or JPEG image into an owned NumPy array.

    Supports local paths, bytes, and seekable binary file-like objects such as
    Streamlit UploadedFile. Borrowed streams are read from the beginning and
    restored to their original position; they are not closed. Paths opened by
    this function are always closed. The default encoded-file limit is 256 MiB;
    Pillow's decompression-bomb warning and error thresholds are also enforced.

    EXIF orientation is retained in metadata but not applied. Grayscale arrays
    remain two-dimensional; RGB and RGBA arrays retain Pillow's channel order.
    """
    if max_file_size_bytes is not None and (
        isinstance(max_file_size_bytes, bool)
        or not isinstance(max_file_size_bytes, int)
        or max_file_size_bytes < 1
    ):
        return _failure("max_file_size_bytes must be a positive integer or None.")

    warning_messages: list[str] = []
    try:
        with _open_source(source) as (stream, file_size, filename):
            if file_size == 0:
                return _failure("Image file is empty.")
            if max_file_size_bytes is not None and file_size > max_file_size_bytes:
                return _failure(
                    f"Image file size ({file_size} bytes) exceeds the configured "
                    f"limit ({max_file_size_bytes} bytes)."
                )

            stream.seek(0)
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                try:
                    with Image.open(stream) as probe:
                        source_format = str(probe.format or "").upper()
                        if source_format not in _SUPPORTED_FORMATS:
                            return _failure(
                                f"Unsupported image format {source_format or 'unknown'!r}; "
                                "supported formats are PNG and JPEG."
                            )
                        mismatch = _check_name_format(filename, source_format)
                        if mismatch:
                            return _failure(mismatch)
                        frame_count = int(getattr(probe, "n_frames", 1))
                        is_animated = bool(getattr(probe, "is_animated", False))
                        if frame_count != 1 or is_animated:
                            return _failure(
                                "Multi-frame or animated images are not supported; "
                                "the loader will not select a frame."
                            )
                        probe.verify()

                    stream.seek(0)
                    with Image.open(stream) as decoded:
                        if int(getattr(decoded, "n_frames", 1)) != 1 or bool(
                            getattr(decoded, "is_animated", False)
                        ):
                            return _failure(
                                "Multi-frame or animated images are not supported; "
                                "the loader will not select a frame."
                            )
                        decoded.load()
                        original_mode = decoded.mode
                        orientation = _exif_orientation(decoded)
                        image_metadata = _extract_info(decoded)
                        width, height = decoded.size
                        array, conversion = _decode_array(decoded)
                        decoded_mode = (
                            "I;16" if array.dtype == np.uint16 and decoded.mode == "I" else
                            decoded.mode if conversion is None else
                            {"P": "RGBA" if array.ndim == 3 and array.shape[2] == 4 else "RGB",
                             "CMYK": "RGB", "1": "L", "LA": "RGBA", "YCbCr": "RGB"}.get(
                                original_mode, decoded.mode
                            )
                        )
                except Image.DecompressionBombWarning as error:
                    return _failure(f"Image exceeds Pillow's decompression safety warning threshold: {error}")
                except Image.DecompressionBombError as error:
                    return _failure(f"Image exceeds Pillow's decompression safety limit: {error}")
                except UnidentifiedImageError:
                    return _failure("Could not identify image content; expected PNG or JPEG data.")
                except (OSError, SyntaxError, ValueError, TypeError) as error:
                    return _failure(f"Could not decode image: {error}")

            if conversion:
                warning_messages.append(f"Image mode conversion applied: {conversion}.")
            if orientation is not None and orientation != 1:
                warning_messages.append(
                    f"EXIF orientation {orientation} was preserved but not applied; "
                    "width, height, and pixels describe the encoded raster."
                )

            color_mode = _color_mode(decoded_mode, array)
            channels = 1 if array.ndim == 2 else int(array.shape[2])
            metadata = ImageMetadata(
                filename=filename,
                source_format=source_format,
                original_mode=original_mode,
                decoded_mode=decoded_mode,
                width=int(width),
                height=int(height),
                channels=channels,
                dtype=str(array.dtype),
                bit_depth=int(array.dtype.itemsize * 8),
                file_size_bytes=int(file_size),
                color_mode=color_mode,
                exif_orientation=orientation,
                exif_orientation_applied=False,
                conversion=conversion,
                image_metadata=image_metadata,
            )
            return ImageLoadResult(
                status="success",
                image=array,
                metadata=metadata,
                warnings=warning_messages,
            )
    except (FileNotFoundError, IsADirectoryError, PermissionError) as error:
        return _failure(f"Could not open image source: {error}")
    except (OSError, TypeError, ValueError) as error:
        return _failure(f"Invalid image source: {error}")
