import base64
import contextlib
import io
from typing import Annotated

import requests
from PIL import ExifTags, Image, ImageOps
from pydantic import BeforeValidator, PlainSerializer, SerializationInfo, WithJsonSchema

from mistral_common import __version__
from mistral_common.exceptions import ImageDecodeException
from mistral_common.types import TimeoutType
from mistral_common.utils.data_url import maybe_strip_base64_data_url_prefix
from mistral_common.utils.download import DOWNLOAD_TIMEOUT_ENV_KEY, resolve_download_timeout


def maybe_apply_exif_orientation(image: Image.Image) -> Image.Image:
    r"""Normalize EXIF orientation so pixel data matches visual display.

    Returns the input image unchanged without copying when no EXIF orientation
    tag 2–8 applies (including untagged, orientation 1, or malformed EXIF).

    Args:
        image: The PIL image to orient.

    Returns:
        The upright PIL image with `format` preserved, or the original image
        unchanged when no transposition is needed or EXIF transposition fails.
    """
    original_format = image.format
    upright: Image.Image | None = None
    # Match vLLM's normalize_image (`ImageOps.exif_transpose` with suppressed exceptions),
    # skipping the copy when no EXIF orientation tag 2–8 applies.
    with contextlib.suppress(Exception):
        if image.getexif().get(ExifTags.Base.Orientation) in {2, 3, 4, 5, 6, 7, 8}:
            upright = ImageOps.exif_transpose(image)
    if upright is None:
        return image
    if upright.format is None and original_format is not None:
        # Pillow's exif_transpose clears `format` on the returned copy, and types `Image.format` as a class attribute.
        setattr(upright, "format", original_format)
    return upright


def download_image(url: str, timeout: TimeoutType | None) -> Image.Image:
    r"""Download an image from a URL and return it as an upright PIL Image.

    Args:
        url: The URL of the image to download.
        timeout: Seconds to wait for the server response, converted to float.
            If None, uses the `MISTRAL_COMMON_DOWNLOAD_TIMEOUT` environment
            variable.

    Returns:
        The downloaded image as a PIL Image object with EXIF orientation applied.

    Raises:
        ValueError: If `timeout` is not a positive finite number.
        requests.exceptions.Timeout: If the download times out.
        ImageDecodeException: If downloading or decoding the image fails.
    """
    timeout = resolve_download_timeout(timeout)

    headers = {"User-Agent": f"mistral-common/{__version__}"}
    try:
        # Make a request to download the image
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()  # Raise an error for bad responses (4xx, 5xx)

        # Convert the image content to a PIL Image
        img = Image.open(io.BytesIO(response.content))
        return maybe_apply_exif_orientation(image=img)

    except requests.exceptions.Timeout:
        raise requests.exceptions.Timeout(
            f"Error downloading the image: timed out after {timeout} seconds. "
            f"Pass a larger `timeout` or set the environment variable `{DOWNLOAD_TIMEOUT_ENV_KEY}` "
            "to increase the timeout."
        ) from None
    except requests.exceptions.HTTPError as e:
        error_msg = (
            f"Error downloading the image: HTTP {e.response.status_code}."
            if e.response is not None
            else "Error downloading the image."
        )
        raise ImageDecodeException(error_msg) from None
    except requests.exceptions.RequestException:
        raise ImageDecodeException("Error downloading the image.") from None
    except Exception as e:
        raise ImageDecodeException("Error decoding downloaded image.") from e


def maybe_load_image_from_str_or_bytes(x: Image.Image | str | bytes) -> Image.Image:
    r"""Load an image from a PIL Image, base64 string, or raw bytes, applying EXIF orientation.

    Args:
        x: The input to load the image from. Can be a PIL Image, a string, or
            bytes. If it's a string, it's assumed to be a base64 encoded string
            of bytes, optionally with a `data:<mime>;base64,` prefix; if it's
            bytes, raw encoded image data (e.g., PNG).

    Returns:
        The loaded image as a PIL Image object with EXIF orientation applied.

    Raises:
        ValueError: If the input is a malformed data URL, cannot be decoded
            into an image, or is not a PIL Image, a string or bytes.
    """
    if isinstance(x, Image.Image):
        return maybe_apply_exif_orientation(image=x)
    if isinstance(x, bytes):
        try:
            image = Image.open(io.BytesIO(x))
            return maybe_apply_exif_orientation(image=image)
        except Exception as e:
            raise ValueError("Encountered an error when loading image from bytes.") from e
    if not isinstance(x, str):
        raise ValueError(
            f"Expected either a PIL.Image.Image, bytes or a base64 encoded string of bytes, got {type(x).__name__}."
        )

    x = maybe_strip_base64_data_url_prefix(x)
    try:
        image = Image.open(io.BytesIO(base64.b64decode(x.encode("ascii"))))
        return maybe_apply_exif_orientation(image=image)
    except Exception as e:
        raise ValueError(
            "Encountered an error when decoding base64 image payload. "
            "Expected a PIL.Image.Image, bytes, or a valid base64-encoded image string."
        ) from e


def serialize_image_to_byte_str(im: Image.Image, info: SerializationInfo) -> str:
    r"""Serialize an image to a base64 encoded string of bytes.

    The output honors two context keys from info, when present:
    `max_image_b64_len` truncates the base64 string for display, and
    `add_format_prefix` prepends a data:...;base64, prefix.

    Args:
        im: The image to serialize. Its format is used, defaulting to PNG
            when unset.
        info: The pydantic serialization info carrying optional context.

    Returns:
        The serialized image as a base64 encoded string of bytes.
    """
    if hasattr(info, "context"):
        context = info.context or {}
    else:
        context = {}

    stream = io.BytesIO()
    im_format = im.format or "PNG"
    im.save(stream, format=im_format)
    im_b64 = base64.b64encode(stream.getvalue()).decode("ascii")
    if context and (max_image_b64_len := context.get("max_image_b64_len")):
        return im_b64[:max_image_b64_len] + "..."
    if context and context.get("add_format_prefix"):
        im_b64 = f"data:image/{im_format.lower()};base64," + im_b64
    return im_b64


SerializableImage = Annotated[
    Image.Image,
    BeforeValidator(maybe_load_image_from_str_or_bytes),
    PlainSerializer(serialize_image_to_byte_str),
    # Pydantic has no JSON schema for a PIL image and leaves out the content chunks that hold one.
    WithJsonSchema(
        {"type": "string", "description": "Base64-encoded image, optionally as a data URL."}, mode="validation"
    ),
    "A normal PIL image that supports serialization to b64 bytes string.",
]
