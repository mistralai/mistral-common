r"""Image helpers shared by tests."""

from io import BytesIO
from typing import Any

from PIL import ExifTags, Image


def asymmetric_rgb_image(size: tuple[int, int] = (6, 4)) -> Image.Image:
    r"""Build an RGB image with four distinct colored quadrants so every EXIF orientation is unique."""
    width, height = size
    image = Image.new("RGB", size, (30, 30, 30))
    image.paste((220, 40, 40), (0, 0, width // 2, height // 2))
    image.paste((40, 220, 40), (width // 2, 0, width, height // 2))
    image.paste((40, 40, 220), (0, height // 2, width // 2, height))
    return image


def encode_image_with_exif_orientation(
    image: Image.Image,
    *,
    orientation: int | None,
    image_format: str = "PNG",
    transparency: Any = None,
) -> bytes:
    r"""Encode an image to bytes with an optional EXIF Orientation tag.

    Args:
        image: PIL image to encode.
        orientation: EXIF Orientation tag value, or None to omit the tag.
        image_format: Pillow format name (for example `"PNG"`, `"JPEG"`, or `"TIFF"`).
        transparency: Optional Pillow `transparency` save option.

    Returns:
        The encoded image bytes.
    """
    buffer = BytesIO()
    save_kwargs: dict[str, Any] = {"format": image_format}
    if image_format == "JPEG":
        save_kwargs["quality"] = 95
    if orientation is not None:
        exif = Image.Exif()
        exif[ExifTags.Base.Orientation] = orientation
        save_kwargs["exif"] = exif.tobytes()
    if transparency is not None:
        save_kwargs["transparency"] = transparency
    image.save(buffer, **save_kwargs)
    return buffer.getvalue()
