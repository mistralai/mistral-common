import base64
import errno
import logging
import os
from dataclasses import dataclass
from enum import StrEnum, auto
from io import BytesIO
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np
from PIL import Image, UnidentifiedImageError

from mistral_common.image import (
    SerializableImage,
    download_image,
)
from mistral_common.imports import assert_opencv_installed, is_opencv_installed
from mistral_common.protocol.instruct.chunk import ImageChunk, ImageURLChunk
from mistral_common.utils.data_url import maybe_strip_base64_data_url_prefix

logger = logging.getLogger(__name__)


if is_opencv_installed():
    import cv2


@dataclass
class ImageEncoding:
    r"""A tokenized image.

    Attributes:
        tokens: The token IDs representing the image (img/break/end markers).
        image: The processed image as a numpy array of shape (C, H, W),
            normalized and resized for the model.

    Examples:
        >>> import numpy as np
        >>> image_encoding = ImageEncoding(tokens=[1, 2, 3], image=np.array([[0., 0.5, 1.]]))
    """

    tokens: list[int]
    image: np.ndarray


@dataclass
class SpecialImageIDs:
    r"""Special image token IDs used to mark image regions in the token stream.

    Attributes:
        img: The token ID marking a single image patch.
        img_break: The token ID marking the end of an image row.
        img_end: The token ID marking the end of the whole image.

    Examples:
        >>> special_image_ids = SpecialImageIDs(img=1, img_break=2, img_end=3)
    """

    img: int
    img_break: int
    img_end: int


def _open_data_url_image(url: str) -> Image.Image:
    data = maybe_strip_base64_data_url_prefix(url)
    try:
        image_data = base64.b64decode(data)
    except ValueError as e:
        raise ValueError("Invalid image data URL: payload is not valid base64.") from e
    try:
        return Image.open(BytesIO(image_data))
    except Exception as e:
        raise ValueError("Invalid image data URL: payload is not a decodable image.") from e


def _open_file_uri_image(url: str, *, load_pixels: bool) -> Image.Image:
    parsed = urlparse(url)
    if parsed.netloc not in ("", "localhost"):
        raise ValueError("Unsupported file URI host: only local files are supported.")
    try:
        with open(url2pathname(parsed.path), "rb") as file:
            image = Image.open(file)
            if load_pixels:
                image.load()
            else:
                # Read dimensions from header before closing the file handle.
                _ = image.size
    except UnidentifiedImageError:
        raise ValueError("Invalid image file URI: file is not a decodable image.") from None
    except OSError as e:
        if isinstance(e.errno, int) and e.errno in errno.errorcode:
            raise ValueError(f"Invalid image file URI: cannot load file: {os.strerror(e.errno)}.") from None
        raise ValueError("Invalid image file URI: cannot load file.") from None
    return image


def _resolve_image_from_chunk(chunk: ImageURLChunk | ImageChunk, *, load_file_pixels: bool) -> SerializableImage:
    if isinstance(chunk, ImageChunk):
        return chunk.image
    url = chunk.get_url()
    if url.startswith("data:"):
        return _open_data_url_image(url=url)
    if url.startswith("file://"):
        return _open_file_uri_image(url=url, load_pixels=load_file_pixels)
    if url.startswith("http"):
        return download_image(url=url, timeout=None)

    raise ValueError("Unsupported image URL scheme: expected data:, file://, http://, or https://.")


def _image_size_from_chunk(chunk: ImageURLChunk | ImageChunk) -> tuple[int, int]:
    r"""Read (width, height) dimensions of an image chunk without decoding pixels."""
    if isinstance(chunk, ImageChunk):
        return chunk.image.size
    image = _resolve_image_from_chunk(chunk=chunk, load_file_pixels=False)
    try:
        return image.size
    finally:
        image.close()


def image_from_chunk(chunk: ImageURLChunk | ImageChunk) -> SerializableImage:
    r"""Load a serializable image from a chunk.

    Resolves the image from the chunk's data, accepting base64 data URLs,
    file URIs, and http(s) URLs.

    Args:
        chunk: The chunk to get the image from.

    Returns:
        The image as a PIL Image object.

    Raises:
        ValueError: If the URL scheme is unsupported, a file URI points to a non-local host or to a file
            that cannot be read or is not a decodable image, or a data URL is malformed, its payload is not
            valid base64, or its payload is not a decodable image.
        ImageDecodeException: If downloading or decoding the image from an HTTP(S) URL fails.
    """
    return _resolve_image_from_chunk(chunk=chunk, load_file_pixels=True)


DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)  # RGB
DATASET_STD = (0.26862954, 0.26130258, 0.27577711)  # RGB


# only relevant for spm
class MultiModalVersion(StrEnum):
    r"""Version of the image tokenizer.

    Attributes:
        m1: The first multimodal version, patch size 16 and max image size 1024.
    """

    m1 = auto()

    @property
    def config(self) -> "ImageConfig":
        r"""The image config associated with this version.

        Returns:
            The ImageConfig for this multimodal version.

        Raises:
            NotImplementedError: If the version has no config.
        """
        if self.name == "m1":
            return ImageConfig(16, 1024)

        raise NotImplementedError(f"{self.name}")


@dataclass
class ImageConfig:
    r"""Configuration for image tokenization.

    Attributes:
        image_patch_size: Size of a single image patch in pixels. The image
            grid is made of patches of this size; must be > 0.
        max_image_size: Maximum image dimension (width or height) in pixels
            before downsampling; must be > 0.
        spatial_merge_size: Number of adjacent patches merged into one image
            token along each dimension; must be > 0.
    """

    image_patch_size: int
    max_image_size: int
    spatial_merge_size: int = 1

    def __post_init__(self) -> None:
        assert self.image_patch_size > 0, f"image_patch_size must be > 0, got {self.image_patch_size}"
        assert self.max_image_size > 0, f"max_image_size must be > 0, got {self.max_image_size}"
        assert self.spatial_merge_size > 0, f"spatial_merge_size must be > 0, got {self.spatial_merge_size}"


def _convert_to_rgb(image: Image.Image) -> Image.Image:
    r"""Convert a PIL image to RGB.

    Transparent areas become white: RGBA images are composited over a white
    background before the final RGB conversion.

    Returns:
        The image in RGB mode, or the input unchanged if already RGB.
    """
    if image.mode == "RGB":
        return image
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    white_bg: Image.Image = Image.new("RGBA", image.size, "WHITE")
    white_bg.paste(image, (0, 0), image)
    return white_bg.convert("RGB")


def normalize(
    np_image: np.ndarray,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> np.ndarray:
    r"""Normalize an image array with per-channel mean and standard deviation.

    Args:
        np_image: Image to normalize, with shape (H, W, C) and values in [0, 255].
        mean: Mean for each channel, values in [0, 1].
        std: Standard deviation for each channel, values in [0, 1].

    Returns:
        Normalized image with shape (C, H, W), scaled to unit variance. Float
        inputs keep their dtype; integer inputs give float32.

    Raises:
        AssertionError: If `np_image` is not (H, W, C) or the channel count does
            not match mean and std.
    """
    dtype = np_image.dtype if np.issubdtype(np_image.dtype, np.floating) else np.float32
    np_image = np.divide(np_image, np.float32(255.0), dtype=dtype)

    assert len(np_image.shape) == 3, f"{np_image.shape=}"
    assert np_image.shape[2] == len(mean) == len(std), f"{np_image.shape=}, {mean=}, {std=}"

    mean_array = np.asarray(mean, dtype=np_image.dtype)
    std_array = np.asarray(std, dtype=np_image.dtype)

    np_image -= mean_array
    np_image /= std_array

    return np_image.transpose(2, 0, 1)


def transform_image(image: Image.Image, new_size: tuple[int, int]) -> np.ndarray:
    r"""Resize and normalize an image for the model.

    Converts to RGB (transparent backgrounds become white), resizes with cubic
    interpolation, then normalizes with the dataset statistics.

    Args:
        image: PIL image to transform.
        new_size: Target (width, height) in pixels.

    Returns:
        Transformed image with shape (C, H, W), normalized.

    Raises:
        ImportError: If opencv is not installed or fails to import.
    """
    assert_opencv_installed()

    np_image = cv2.resize(np.array(_convert_to_rgb(image), dtype=np.float32), new_size, interpolation=cv2.INTER_CUBIC)
    return normalize(np_image, DATASET_MEAN, DATASET_STD)


class ImageEncoder:
    r"""Encodes images into tokens and processed arrays.

    An image is turned into a grid of patch tokens: each row is `width_tokens`
    img tokens terminated by an `img_break` token, and the last row ends with an
    `img_end` token. The image array is resized so its dimensions are multiples
    of the patch and merge sizes.
    """

    def __init__(self, image_config: ImageConfig, special_ids: SpecialImageIDs) -> None:
        r"""Initialize the image encoder.

        Args:
            image_config: Configuration controlling patch size, max image size,
                and spatial merging.
            special_ids: Token IDs used to mark image patches, row breaks, and
                the image end.
        """
        self.image_config = image_config
        self.special_ids = special_ids

    @property
    def mm_config(self) -> ImageConfig:
        r"""Deprecated alias for `image_config`.

        Returns:
            The image config.
        """
        # this property is deprecated, use image_config instead
        # TODO(Patrick) - throw deprecation warning once
        # changes implemented into vLLM and transformers
        return self.image_config

    def _size_to_num_tokens(self, size: tuple[int, int]) -> tuple[int, int]:
        w: int | float
        h: int | float

        w, h = size
        ratio = max(h / self.image_config.max_image_size, w / self.image_config.max_image_size)
        if ratio > 1:
            # an extreme aspect ratio would otherwise round the shorter side to 0 pixels
            w = max(round(w / ratio), 1)
            h = max(round(h / ratio), 1)

        width_tokens = (w - 1) // (self.image_config.image_patch_size * self.image_config.spatial_merge_size) + 1
        height_tokens = (h - 1) // (self.image_config.image_patch_size * self.image_config.spatial_merge_size) + 1

        return width_tokens, height_tokens

    def _image_to_num_tokens(self, img: Image.Image) -> tuple[int, int]:
        return self._size_to_num_tokens(size=img.size)

    def _num_tokens_to_marker_tokens(self, width_tokens: int, height_tokens: int) -> list[int]:
        assert width_tokens > 0
        assert height_tokens > 0
        image_tokens = ([self.special_ids.img] * width_tokens + [self.special_ids.img_break]) * height_tokens
        image_tokens[-1] = self.special_ids.img_end
        return image_tokens

    def encode_tokens(self, content: ImageChunk | ImageURLChunk) -> list[int]:
        r"""Encode an image chunk into marker tokens without preprocessing pixels.

        Reads only the image dimensions from the chunk (avoiding pixel decoding,
        resizing, and normalization) and builds the corresponding
        img/`img_break`/`img_end` token sequence.

        Args:
            content: Image chunk to be converted.

        Returns:
            The marker token IDs representing the image.
        """
        size = _image_size_from_chunk(chunk=content)
        w, h = self._size_to_num_tokens(size=size)
        return self._num_tokens_to_marker_tokens(width_tokens=w, height_tokens=h)

    def __call__(self, content: ImageChunk | ImageURLChunk) -> ImageEncoding:
        r"""Convert an image chunk into an image encoding.

        The image is loaded, resized so its token grid covers the image, and
        encoded as img/`img_break`/`img_end` marker tokens plus the processed
        pixel array.

        Args:
            content: Image chunk to be converted.

        Returns:
            An ImageEncoding with the marker tokens and the processed image
            of shape (C, H, W).
        """
        image = image_from_chunk(chunk=content)
        w, h = self._image_to_num_tokens(img=image)
        image_tokens = self._num_tokens_to_marker_tokens(width_tokens=w, height_tokens=h)
        new_image_size = (
            w * self.image_config.image_patch_size * self.image_config.spatial_merge_size,
            h * self.image_config.image_patch_size * self.image_config.spatial_merge_size,
        )
        processed_image = transform_image(image, new_image_size)
        return ImageEncoding(tokens=image_tokens, image=processed_image)

    @property
    def image_token(self) -> int:
        r"""The token ID marking a single image patch.

        Returns:
            The img special token ID.
        """
        return self.special_ids.img
