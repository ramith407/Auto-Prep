"""Image upload identity, previews, and lossless PNG export helpers."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import hashlib
from typing import Optional

import numpy as np
from PIL import Image
import streamlit as st

from backend.data_loader.image_loader import ImageLoadResult


def image_file_identity(uploaded_file) -> tuple[str, str] | None:
    """Return a content-sensitive identity without changing the upload cursor."""
    if uploaded_file is None:
        return None
    content = uploaded_file.getvalue()
    return str(getattr(uploaded_file, "name", "uploaded image")), hashlib.sha256(content).hexdigest()


def _scaled_plane(values: np.ndarray, intensity_range: Optional[tuple[float, float]]) -> tuple[np.ndarray, tuple[float, float]]:
    plane = values.astype(np.float64, copy=False)
    if intensity_range is None:
        low, high = float(np.min(plane)), float(np.max(plane))
        basis = (low, high)
    else:
        low, high = float(intensity_range[0]), float(intensity_range[1])
        basis = (low, high)
    if not np.isfinite(low) or not np.isfinite(high) or low > high:
        raise ValueError("display intensity range must be finite and increasing")
    if low == high:
        return np.zeros(values.shape, dtype=np.uint8), basis
    scaled = np.clip((plane - low) / (high - low), 0.0, 1.0) * 255.0
    return np.rint(scaled).astype(np.uint8), basis


def display_only_image(
    array: np.ndarray,
    *,
    intensity_range: Optional[tuple[float, float]] = None,
    alpha_range: Optional[tuple[float, float]] = None,
) -> tuple[np.ndarray, Optional[str]]:
    """Return a Streamlit-safe visualization without changing the source array.

    uint8 L/RGB/RGBA data is shown directly. Other representations are scaled
    for display only; the caller retains the actual processed array for impact
    measurement and download. Multi-channel intensity scaling uses one shared
    min/max range to preserve relative RGB channel values.
    """
    if not isinstance(array, np.ndarray) or array.size == 0 or array.ndim not in (2, 3):
        raise ValueError("preview image must be a non-empty 2D or channel-last NumPy array")
    if array.dtype not in (np.dtype("uint8"), np.dtype("uint16"), np.dtype("float32")):
        raise ValueError("preview supports uint8, uint16, and float32 images")
    if array.ndim == 3 and array.shape[2] not in (2, 3, 4):
        raise ValueError("preview supports LA, RGB, or RGBA channel layouts")
    if array.dtype == np.dtype("float32") and not np.all(np.isfinite(array)):
        raise ValueError("float32 preview contains non-finite values")

    if array.dtype == np.dtype("uint8") and intensity_range is None:
        if array.ndim == 3 and array.shape[2] == 2:
            gray, alpha = array[..., 0], array[..., 1]
            return np.stack((gray, gray, gray, alpha), axis=2), "Display-only RGBA view of the original grayscale-plus-alpha channels; pixel values are unchanged."
        return array, None

    if array.ndim == 2:
        displayed, used_range = _scaled_plane(array, intensity_range)
        return displayed, f"Display-only linear scaling to 8-bit using intensity range [{used_range[0]:g}, {used_range[1]:g}]. Original pixel data is unchanged."

    channels = array.shape[2]
    has_alpha = channels in (2, 4)
    source_channels = array[..., :-1] if has_alpha else array
    if source_channels.ndim == 3 and source_channels.shape[2] == 1:
        source_channels = source_channels[..., 0]
    if intensity_range is None:
        low, high = float(np.min(source_channels)), float(np.max(source_channels))
        intensity_range = (low, high)
    displayed, used_range = _scaled_plane(source_channels, intensity_range)
    if displayed.ndim == 2:
        displayed_rgb = np.repeat(displayed[..., None], 3, axis=2)
    else:
        displayed_rgb = displayed
    if has_alpha:
        alpha = array[..., -1]
        if alpha_range is None:
            if np.issubdtype(array.dtype, np.integer):
                alpha_range = (0.0, float(np.iinfo(array.dtype).max))
            else:
                alpha_range = (float(np.min(alpha)), float(np.max(alpha)))
        displayed_alpha, _ = _scaled_plane(alpha, alpha_range)
        rendered = np.concatenate((displayed_rgb, displayed_alpha[..., None]), axis=2)
    else:
        rendered = displayed_rgb
    return rendered, f"Display-only linear scaling to 8-bit using shared intensity range [{used_range[0]:g}, {used_range[1]:g}]. Original pixel data is unchanged."


def display_loaded_image(load_result: ImageLoadResult) -> None:
    """Render source preview and loader metadata without exposing dataclasses."""
    if not load_result.success or load_result.metadata is None:
        st.error(load_result.error or "The image could not be loaded.")
        return
    metadata = load_result.metadata
    visual, scaling_note = display_only_image(load_result.image)
    st.image(visual, caption=metadata.filename or "Uploaded image", width="stretch")
    if scaling_note:
        st.caption(scaling_note)
    st.markdown(f"**{metadata.filename or 'Uploaded image'}**")
    columns = st.columns(4)
    columns[0].metric("Dimensions", f"{metadata.width} × {metadata.height}")
    columns[1].metric("Mode", metadata.decoded_mode)
    columns[2].metric("Channels", str(metadata.channels))
    columns[3].metric("Data type / bit depth", f"{metadata.dtype} / {metadata.bit_depth}-bit")
    st.caption(f"Encoded file size: {metadata.file_size_bytes:,} bytes")
    for warning in load_result.warnings:
        st.warning(warning)


def encode_processed_png(array: np.ndarray) -> bytes:
    """Encode a lossless PNG only when Pillow can preserve the array faithfully."""
    if not isinstance(array, np.ndarray) or array.size == 0 or array.ndim not in (2, 3):
        raise ValueError("PNG export requires a non-empty 2D or channel-last image array")
    channels = 1 if array.ndim == 2 else array.shape[2]
    if array.ndim == 3 and channels not in (2, 3, 4):
        raise ValueError("PNG export supports grayscale, LA, RGB, and RGBA images")
    if array.dtype == np.dtype("uint16"):
        if array.ndim != 2:
            raise ValueError("Lossless PNG export for uint16 is supported only for single-channel grayscale images")
        pil_image = Image.fromarray(np.ascontiguousarray(array))
    elif array.dtype == np.dtype("uint8"):
        if array.ndim == 2:
            pil_image = Image.fromarray(np.ascontiguousarray(array), mode="L")
        elif channels == 2:
            pil_image = Image.fromarray(np.ascontiguousarray(array), mode="LA")
        elif channels == 3:
            pil_image = Image.fromarray(np.ascontiguousarray(array), mode="RGB")
        else:
            pil_image = Image.fromarray(np.ascontiguousarray(array), mode="RGBA")
    else:
        raise ValueError("Lossless PNG cannot represent float32 pixel values; export rejected to avoid quantization")
    buffer = BytesIO()
    pil_image.save(buffer, format="PNG")
    return buffer.getvalue()


def processed_png_filename(source_filename: Optional[str]) -> str:
    stem = Path(source_filename or "image").stem or "image"
    return f"{stem}_processed.png"
