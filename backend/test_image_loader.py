"""Tests for the independent PNG/JPEG image loader."""

from io import BytesIO

import numpy as np
from PIL import Image

from backend.data_loader.image_loader import load_image


class NamedBytesIO(BytesIO):
    """Small UploadedFile-like binary stream for loader contract tests."""

    def __init__(self, value: bytes, name: str):
        super().__init__(value)
        self.name = name


def _encoded(array: np.ndarray, image_format: str, *, mode: str | None = None, **save_kwargs) -> bytes:
    image = Image.fromarray(array) if mode is None else Image.fromarray(array, mode=mode)
    stream = BytesIO()
    image.save(stream, format=image_format, **save_kwargs)
    return stream.getvalue()


def test_grayscale_png_preserves_two_dimensional_values_and_dtype():
    pixels = np.array([[0, 1, 127], [200, 254, 255]], dtype=np.uint8)
    result = load_image(_encoded(pixels, "PNG"))

    assert result.success
    np.testing.assert_array_equal(result.image, pixels)
    assert result.image.shape == (2, 3)
    assert result.image.dtype == np.uint8
    assert result.metadata.original_mode == result.metadata.decoded_mode == "L"
    assert result.metadata.color_mode == "grayscale"
    assert result.metadata.channels == 1
    assert result.metadata.bit_depth == 8


def test_rgb_png_preserves_rgb_channel_order_and_values():
    pixels = np.array([
        [[255, 0, 0], [0, 255, 0]],
        [[0, 0, 255], [17, 81, 203]],
    ], dtype=np.uint8)
    result = load_image(_encoded(pixels, "PNG"))

    assert result.success
    np.testing.assert_array_equal(result.image, pixels)
    assert result.image.shape == (2, 2, 3)
    assert result.metadata.color_mode == "rgb"
    assert result.metadata.channels == 3


def test_rgba_png_preserves_alpha_and_channel_count():
    pixels = np.array([[[10, 20, 30, 0], [40, 50, 60, 128], [70, 80, 90, 255]]], dtype=np.uint8)
    result = load_image(_encoded(pixels, "PNG"))

    assert result.success
    np.testing.assert_array_equal(result.image, pixels)
    assert result.image.shape == (1, 3, 4)
    assert result.metadata.color_mode == "rgba"
    assert result.metadata.channels == 4


def test_jpeg_is_detected_from_contents_and_dimensions_are_reported():
    pixels = np.full((7, 11, 3), 120, dtype=np.uint8)
    result = load_image(_encoded(pixels, "JPEG"))

    assert result.success
    assert result.metadata.source_format == "JPEG"
    assert result.metadata.width == 11
    assert result.metadata.height == 7
    assert result.image.shape == (7, 11, 3)
    assert result.metadata.color_mode == "rgb"


def test_16_bit_grayscale_png_preserves_unsigned_values_and_dtype():
    pixels = np.array([[0, 256, 4096, 65535], [17, 300, 1000, 50000]], dtype=np.uint16)
    result = load_image(_encoded(pixels, "PNG"))

    assert result.success
    np.testing.assert_array_equal(result.image, pixels)
    assert result.image.dtype == np.uint16
    assert result.image.shape == (2, 4)
    assert result.metadata.dtype == "uint16"
    assert result.metadata.bit_depth == 16
    assert result.metadata.channels == 1


def test_palette_png_expands_palette_colors_instead_of_returning_indices():
    image = Image.new("P", (2, 1))
    palette = [0, 0, 0, 255, 0, 0, 0, 255, 0] + [0] * (768 - 9)
    image.putpalette(palette)
    image.putdata([1, 2])
    stream = BytesIO()
    image.save(stream, format="PNG")

    result = load_image(stream.getvalue())

    assert result.success
    np.testing.assert_array_equal(result.image, np.array([[[255, 0, 0], [0, 255, 0]]], dtype=np.uint8))
    assert result.metadata.original_mode == "P"
    assert result.metadata.decoded_mode == "RGB"
    assert result.metadata.conversion == "palette expanded through its palette to RGB"
    assert any("palette" in warning for warning in result.warnings)


def test_palette_png_with_transparency_expands_to_rgba():
    image = Image.new("P", (1, 1))
    image.putpalette([20, 40, 60] + [0] * (768 - 3))
    image.putdata([0])
    image.info["transparency"] = bytes([73])
    stream = BytesIO()
    image.save(stream, format="PNG", transparency=bytes([73]))

    result = load_image(stream.getvalue())

    assert result.success
    assert result.image[0, 0].tolist() == [20, 40, 60, 73]
    assert result.metadata.decoded_mode == "RGBA"
    assert result.metadata.channels == 4


def test_cmyk_jpeg_is_explicitly_converted_to_rgb():
    pixels = np.array([[[0, 255, 255, 0], [255, 0, 255, 0]]], dtype=np.uint8)
    result = load_image(_encoded(pixels, "JPEG", mode="CMYK"))

    assert result.success
    assert result.metadata.original_mode == "CMYK"
    assert result.metadata.decoded_mode == "RGB"
    assert result.metadata.conversion == "CMYK converted to RGB using Pillow's standard conversion"
    assert result.image.shape == (1, 2, 3)
    assert any("CMYK" in warning for warning in result.warnings)


def test_local_path_input_reports_filename_and_file_size(tmp_path):
    pixels = np.arange(12, dtype=np.uint8).reshape(3, 4)
    path = tmp_path / "scan.png"
    path.write_bytes(_encoded(pixels, "PNG"))

    result = load_image(path)

    assert result.success
    assert result.metadata.filename == "scan.png"
    assert result.metadata.file_size_bytes == path.stat().st_size
    np.testing.assert_array_equal(result.image, pixels)


def test_uploaded_file_like_stream_is_not_closed_or_left_at_a_new_position():
    pixels = np.array([[[201, 10, 30], [4, 99, 15]]], dtype=np.uint8)
    payload = _encoded(pixels, "PNG")
    upload = NamedBytesIO(payload, "uploaded.png")
    upload.seek(4)

    result = load_image(upload)

    assert result.success
    assert not upload.closed
    assert upload.tell() == 4
    assert upload.getvalue() == payload
    assert result.metadata.filename == "uploaded.png"
    np.testing.assert_array_equal(result.image, pixels)


def test_exif_orientation_is_preserved_and_not_applied():
    pixels = np.zeros((2, 3, 3), dtype=np.uint8)
    pixels[0, 0] = [255, 0, 0]
    image = Image.fromarray(pixels)
    exif = image.getexif()
    exif[274] = 6
    stream = BytesIO()
    image.save(stream, format="JPEG", exif=exif)

    result = load_image(stream.getvalue())

    assert result.success
    assert result.metadata.exif_orientation == 6
    assert result.metadata.exif_orientation_applied is False
    assert (result.metadata.width, result.metadata.height) == (3, 2)
    assert result.image.shape[:2] == (2, 3)
    assert any("orientation 6" in warning for warning in result.warnings)


def test_corrupted_and_empty_files_return_useful_errors(tmp_path):
    corrupted = tmp_path / "corrupted.png"
    corrupted.write_bytes(b"not a png")
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")

    corrupted_result = load_image(corrupted)
    empty_result = load_image(empty)

    assert not corrupted_result.success
    assert "identify image content" in corrupted_result.error
    assert not empty_result.success
    assert empty_result.error == "Image file is empty."


def test_unsupported_format_and_extension_content_mismatch_are_rejected():
    bmp = BytesIO()
    Image.new("RGB", (2, 2), (20, 30, 40)).save(bmp, format="BMP")
    bmp_result = load_image(NamedBytesIO(bmp.getvalue(), "image.bmp"))
    unsupported_extension = load_image(
        NamedBytesIO(_encoded(np.zeros((2, 2), dtype=np.uint8), "PNG"), "image.bmp")
    )
    mismatch = load_image(NamedBytesIO(_encoded(np.zeros((2, 2), dtype=np.uint8), "PNG"), "image.jpg"))

    assert not bmp_result.success
    assert "Unsupported image format 'BMP'" in bmp_result.error
    assert not unsupported_extension.success
    assert "Unsupported image extension" in unsupported_extension.error
    assert not mismatch.success
    assert "does not match" in mismatch.error


def test_unsupported_content_is_rejected_even_with_a_supported_extension():
    bmp = BytesIO()
    Image.new("RGB", (2, 2)).save(bmp, format="BMP")
    result = load_image(NamedBytesIO(bmp.getvalue(), "image.png"))

    assert not result.success
    assert "Unsupported image format 'BMP'" in result.error


def test_multiframe_png_is_rejected_instead_of_loading_first_frame():
    first = Image.new("L", (2, 2), 10)
    second = Image.new("L", (2, 2), 200)
    stream = BytesIO()
    first.save(stream, format="PNG", save_all=True, append_images=[second], duration=100, loop=0)

    result = load_image(NamedBytesIO(stream.getvalue(), "animated.png"))

    assert not result.success
    assert "Multi-frame or animated" in result.error


def test_animated_gif_is_rejected_as_an_unsupported_format():
    stream = BytesIO()
    Image.new("RGB", (2, 2), "red").save(
        stream, format="GIF", save_all=True,
        append_images=[Image.new("RGB", (2, 2), "blue")], duration=100, loop=0,
    )

    result = load_image(NamedBytesIO(stream.getvalue(), "animated.gif"))

    assert not result.success
    assert "Unsupported image format 'GIF'" in result.error


def test_file_size_limit_and_invalid_input_type_are_reported():
    payload = _encoded(np.zeros((4, 4), dtype=np.uint8), "PNG")
    limited = load_image(payload, max_file_size_bytes=len(payload) - 1)
    invalid = load_image(object())

    assert not limited.success
    assert "exceeds the configured limit" in limited.error
    assert not invalid.success
    assert "file-like object" in invalid.error


def test_pillow_decompression_bomb_warning_becomes_a_safe_load_error(monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)
    payload = _encoded(np.zeros((3, 5), dtype=np.uint8), "PNG")

    result = load_image(payload)

    assert not result.success
    assert "decompression safety warning threshold" in result.error


def test_pillow_decompression_bomb_error_becomes_a_safe_load_error(monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)
    payload = _encoded(np.zeros((5, 5), dtype=np.uint8), "PNG")

    result = load_image(payload)

    assert not result.success
    assert "decompression safety limit" in result.error


def test_loader_returns_an_owned_array_and_does_not_change_source_bytes():
    pixels = np.array([[2, 4], [8, 16]], dtype=np.uint8)
    payload = _encoded(pixels, "PNG")
    source = NamedBytesIO(payload, "preserved.png")
    original_payload = source.getvalue()

    result = load_image(source)
    result.image[0, 0] = 100

    assert source.getvalue() == original_payload
    np.testing.assert_array_equal(pixels, np.array([[2, 4], [8, 16]], dtype=np.uint8))
