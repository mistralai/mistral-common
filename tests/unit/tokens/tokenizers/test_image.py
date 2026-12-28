import base64
import traceback
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
import requests
from PIL import Image, ImageOps

from mistral_common.protocol.instruct.chunk import ImageChunk, ImageURLChunk
from mistral_common.tokens.tokenizers.image import (
    DATASET_MEAN,
    DATASET_STD,
    ImageConfig,
    ImageEncoder,
    SpecialImageIDs,
    image_from_chunk,
    normalize,
    transform_image,
)
from tests.utils.image import asymmetric_rgb_image, encode_image_with_exif_orientation

_SPECIAL_IDS = SpecialImageIDs(img=0, img_break=1, img_end=2)


def _save_image(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), (128, 128, 128)).save(path)
    return path


def _create_test_image(size: tuple[int, int], color: tuple[int, int, int] = (128, 128, 128)) -> Image.Image:
    return Image.new("RGB", size, color)


def _png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _encoder(spatial_merge_size: int, max_image_size: int = 128) -> ImageEncoder:
    image_config = ImageConfig(
        image_patch_size=16 // spatial_merge_size,
        max_image_size=max_image_size,
        spatial_merge_size=spatial_merge_size,
    )
    return ImageEncoder(image_config, _SPECIAL_IDS)


def _expected_marker_tokens(width_tokens: int, height_tokens: int) -> list[int]:
    tokens = ([_SPECIAL_IDS.img] * width_tokens + [_SPECIAL_IDS.img_break]) * height_tokens
    tokens[-1] = _SPECIAL_IDS.img_end
    return tokens


@pytest.mark.parametrize("relative_path", ["image.png", "my images/café.png", "100% #1/image.png"])
def test_image_from_chunk_file_uri_is_decoded(tmp_path: Path, relative_path: str) -> None:
    image_path = _save_image(tmp_path / relative_path)

    image = image_from_chunk(chunk=ImageURLChunk(image_url=image_path.as_uri()))

    assert image.size == (8, 8)


def test_image_from_chunk_file_uri_with_unencoded_path(tmp_path: Path) -> None:
    image_path = _save_image(tmp_path / "image.png")

    image = image_from_chunk(chunk=ImageURLChunk(image_url=f"file://{image_path}"))

    assert image.size == (8, 8)


def test_image_from_chunk_file_uri_with_localhost(tmp_path: Path) -> None:
    image_path = _save_image(tmp_path / "my images" / "image.png")
    url = image_path.as_uri().replace("file://", "file://localhost", 1)

    image = image_from_chunk(chunk=ImageURLChunk(image_url=url))

    assert image.size == (8, 8)


def test_image_from_chunk_file_uri_with_remote_host_is_unsupported() -> None:
    with pytest.raises(ValueError, match=r"Unsupported file URI host: only local files are supported\."):
        image_from_chunk(chunk=ImageURLChunk(image_url="file://remote-host/image.png"))


def _assert_anonymized_file_uri_error(exc: BaseException, *, url: str, path: Path) -> None:
    assert exc.__cause__ is None
    assert exc.__suppress_context__ is True
    rendered = f"{exc}\n{''.join(traceback.format_exception(exc))}"
    for secret in (url, str(path), path.name):
        assert secret not in rendered


def test_image_from_chunk_file_uri_missing_file_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "missing.png"
    url = path.as_uri()

    with pytest.raises(
        ValueError, match=r"^Invalid image file URI: cannot load file: No such file or directory\.$"
    ) as e:
        image_from_chunk(chunk=ImageURLChunk(image_url=url))

    _assert_anonymized_file_uri_error(e.value, url=url, path=path)


def test_image_from_chunk_file_uri_directory_raises_value_error(tmp_path: Path) -> None:
    directory = tmp_path / "secret_dir"
    directory.mkdir()
    url = directory.as_uri()

    with pytest.raises(ValueError, match=r"^Invalid image file URI: cannot load file: Is a directory\.$") as e:
        image_from_chunk(chunk=ImageURLChunk(image_url=url))

    _assert_anonymized_file_uri_error(e.value, url=url, path=directory)


def test_image_from_chunk_file_uri_not_an_image_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "not_an_image.png"
    path.write_text("hello")
    url = path.as_uri()

    with pytest.raises(ValueError, match=r"^Invalid image file URI: file is not a decodable image\.$") as e:
        image_from_chunk(chunk=ImageURLChunk(image_url=url))

    _assert_anonymized_file_uri_error(e.value, url=url, path=path)


def test_image_from_chunk_file_uri_truncated_image_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "truncated.png"
    Image.new("RGB", (64, 64), color="red").save(path)
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    url = path.as_uri()

    with pytest.raises(ValueError, match=r"^Invalid image file URI: cannot load file\.$") as e:
        image_from_chunk(chunk=ImageURLChunk(image_url=url))

    _assert_anonymized_file_uri_error(e.value, url=url, path=path)


def test_image_from_chunk_file_uri_os_error_without_errno_does_not_leak_path(tmp_path: Path) -> None:
    path = _save_image(tmp_path / "secret_image.png")
    url = path.as_uri()

    with (
        patch("mistral_common.tokens.tokenizers.image.Image.open", side_effect=OSError(f"failed to decode {path}")),
        pytest.raises(ValueError, match=r"^Invalid image file URI: cannot load file\.$") as e,
    ):
        image_from_chunk(chunk=ImageURLChunk(image_url=url))

    _assert_anonymized_file_uri_error(e.value, url=url, path=path)


@pytest.mark.parametrize(
    "url",
    [
        pytest.param("httpfoo://example.com/image.png", id="http-prefix-scheme"),
        pytest.param("http:/example.com/image.png", id="http-single-slash"),
        pytest.param("https:example.com/image.png", id="https-no-slashes"),
        pytest.param("http_image.png", id="http-prefixed-filename"),
        pytest.param("ftp://example.com/image.png", id="ftp-scheme"),
    ],
)
def test_image_from_chunk_unsupported_scheme_raises_value_error(url: str) -> None:
    with (
        patch("mistral_common.tokens.tokenizers.image.download_image") as mock_download,
        pytest.raises(
            ValueError,
            match=r"^Unsupported image URL scheme: expected data:, file://, http://, or https://\.$",
        ),
    ):
        image_from_chunk(chunk=ImageURLChunk(image_url=url))

    mock_download.assert_not_called()


@pytest.mark.parametrize(
    "url",
    [
        pytest.param("http://example.com/image.png", id="http"),
        pytest.param("https://example.com/image.png", id="https"),
    ],
)
def test_image_from_chunk_http_and_https_download_image(url: str) -> None:
    expected = _create_test_image(size=(8, 8))

    with patch("mistral_common.tokens.tokenizers.image.download_image", return_value=expected) as mock_download:
        image = image_from_chunk(chunk=ImageURLChunk(image_url=url))

    assert image is expected
    mock_download.assert_called_once_with(url=url, timeout=None)


@pytest.mark.parametrize(
    "encode",
    [
        pytest.param(base64.b64encode, id="single-line"),
        pytest.param(base64.encodebytes, id="wrapped-lines"),
    ],
)
def test_image_from_chunk_base64_without_prefix(encode: Callable[[bytes], bytes]) -> None:
    expected = asymmetric_rgb_image()
    payload = encode(_png_bytes(image=expected)).decode("ascii")

    image = image_from_chunk(chunk=ImageURLChunk(image_url=payload))

    np.testing.assert_array_equal(np.asarray(image), np.asarray(expected))


def test_image_from_chunk_base64_without_prefix_not_an_image_raises_value_error() -> None:
    payload = base64.b64encode(b"not an image").decode("ascii")

    with pytest.raises(ValueError, match=r"^Encountered an error when loading image from bytes\.$"):
        image_from_chunk(chunk=ImageURLChunk(image_url=payload))


@pytest.mark.parametrize("spatial_merge_size", [1, 2])
@pytest.mark.parametrize(
    ("size", "expected"),
    [
        pytest.param((4, 4), (1, 1), id="4x4"),
        pytest.param((16, 16), (1, 1), id="16x16"),
        pytest.param((128, 128), (8, 8), id="128x128"),
        pytest.param((512, 512), (8, 8), id="512x512-capped"),
        pytest.param((2048, 2048), (8, 8), id="2048x2048-capped"),
        pytest.param((4, 2), (1, 1), id="4x2"),
        pytest.param((8, 16), (1, 1), id="8x16"),
        pytest.param((128, 64), (8, 4), id="128x64"),
        pytest.param((512, 1024), (4, 8), id="512x1024-capped"),
    ],
)
def test_image_to_num_tokens(spatial_merge_size: int, size: tuple[int, int], expected: tuple[int, int]) -> None:
    image_encoder = _encoder(spatial_merge_size)

    img = Image.new("RGB", size, "red")

    assert image_encoder._image_to_num_tokens(img) == expected


@pytest.mark.parametrize("spatial_merge_size", [1, 2])
@pytest.mark.parametrize(
    "size",
    [
        pytest.param((1, 512), id="1x512"),
        pytest.param((4, 10000), id="4x10000"),
        pytest.param((10000, 4), id="10000x4"),
        pytest.param((2, 4096), id="2x4096"),
    ],
)
def test_image_to_num_tokens_extreme_aspect_ratio(spatial_merge_size: int, size: tuple[int, int]) -> None:
    image_encoder = _encoder(spatial_merge_size)

    img = Image.new("RGB", size, "red")
    w_tokens, h_tokens = image_encoder._image_to_num_tokens(img)
    assert w_tokens >= 1 and h_tokens >= 1
    encoding = image_encoder(ImageChunk(image=img))
    assert len(encoding.tokens) == (w_tokens + 1) * h_tokens
    assert encoding.tokens == _expected_marker_tokens(w_tokens, h_tokens)


@pytest.mark.parametrize("spatial_merge_size", [1, 2])
@pytest.mark.parametrize(
    ("size", "expected_size"),
    [
        pytest.param((386, 386), (3, 128, 128), id="386x386"),
        pytest.param((111, 111), (3, 112, 112), id="111x111"),
    ],
)
def test_image_encoder(spatial_merge_size: int, size: tuple[int, int], expected_size: tuple[int, int, int]) -> None:
    image_encoder = _encoder(spatial_merge_size)

    img = Image.new("RGB", size, "red")
    output = image_encoder(ImageChunk(image=img))

    w, h = image_encoder._image_to_num_tokens(img)
    assert output.image.shape == expected_size
    assert output.image.dtype == np.float32
    assert (
        w * image_encoder.image_config.image_patch_size * spatial_merge_size,
        h * image_encoder.image_config.image_patch_size * spatial_merge_size,
    ) == (expected_size[2], expected_size[1])
    assert output.tokens == _expected_marker_tokens(w, h)
    assert len(output.tokens) == (w + 1) * h


# Expected processed sizes (width, height) after resize, per input size.
_EXPECTED_PROCESSED_SIZES = {
    (200, 311): (208, 320),
    (300, 212): (304, 224),
    (251, 1374): (192, 1024),
    (1475, 477): (1024, 336),
    (1344, 1544): (896, 1024),
    (2133, 3422): (640, 1024),
}


@pytest.mark.parametrize("spatial_merge_size", [1, 2])
@pytest.mark.parametrize(
    "size",
    [
        pytest.param((200, 311), id="200x311"),
        pytest.param((300, 212), id="300x212"),
        pytest.param((251, 1374), id="251x1374"),
        pytest.param((1475, 477), id="1475x477"),
        pytest.param((1344, 1544), id="1344x1544"),
        pytest.param((2133, 3422), id="2133x3422"),
    ],
)
def test_image_processing(spatial_merge_size: int, size: tuple[int, int]) -> None:
    image_encoder = _encoder(spatial_merge_size, max_image_size=1024)

    # Images with w,h >= 1024 are resized to 1024, else rounded to the nearest
    # multiple of 16, keeping the aspect ratio. The spatial merge size does not
    # affect the processed image, only the token grid.
    expected_w, expected_h = _EXPECTED_PROCESSED_SIZES[size]
    test_image = _create_test_image(size, color=(128, 128, 128))

    image = image_encoder(ImageChunk(image=test_image)).image

    assert image.shape == (3, expected_h, expected_w)
    # Two-sided check against the analytic expectation for a uniform gray image:
    # each pixel contributes sum((128/255 - mean) / std) over the three channels.
    per_pixel_sum = sum((128 / 255 - mean) / std for mean, std in zip(DATASET_MEAN, DATASET_STD))
    expected_sum = expected_w * expected_h * per_pixel_sum
    actual_sum = np.abs(image).sum(dtype=np.float64)
    assert abs(actual_sum - expected_sum) < 1e-4 * abs(expected_sum), actual_sum


@pytest.mark.parametrize("spatial_merge_size", [1, 2])
def test_image_encoder_formats(spatial_merge_size: int) -> None:
    image_encoder = _encoder(spatial_merge_size, max_image_size=1024)

    pil = _create_test_image((200, 300))
    img_data = _png_bytes(pil)
    # Correctly labeled PNG bytes; the payload is sniffed by PIL, not the label.
    data_url = f"data:image/png;base64,{base64.b64encode(img_data).decode('utf-8')}"

    img_pil = ImageChunk(image=pil)
    img_data_url = ImageURLChunk(image_url=data_url)
    img_url = ImageURLChunk(image_url="https://url.com")

    outputs = [image_encoder(img_pil), image_encoder(img_data_url)]

    def mock_get(url: str, headers: Any = None, timeout: Any = None) -> Any:
        if url != "https://url.com":
            raise requests.exceptions.RequestException("Download failed")
        mock_response = Mock()
        mock_response.content = img_data
        mock_response.raise_for_status = Mock()
        return mock_response

    with patch("mistral_common.image.requests.get", side_effect=mock_get):
        outputs.append(image_encoder(img_url))

    for output in outputs[1:]:
        np.testing.assert_array_equal(output.image, outputs[0].image)
        assert output.tokens == outputs[0].tokens


@pytest.mark.parametrize(
    ("dtype", "expected_dtype"),
    [
        pytest.param(np.float32, np.float32, id="float32"),
        pytest.param(np.float64, np.float64, id="float64"),
        pytest.param(np.uint8, np.float32, id="uint8"),
        pytest.param(np.int64, np.float32, id="int64"),
    ],
)
def test_normalize_dtype(dtype: type, expected_dtype: type) -> None:
    image: np.ndarray = np.full((64, 64, 3), 255, dtype=dtype)
    normalized = normalize(image, DATASET_MEAN, DATASET_STD)
    assert normalized.dtype == expected_dtype, f"Expected {expected_dtype} but got {normalized.dtype}"
    expected = (1 - np.array(DATASET_MEAN)) / np.array(DATASET_STD)
    np.testing.assert_allclose(normalized[:, 0, 0], expected, rtol=1e-6)


def test_transform_image_returns_float32() -> None:
    pil_img = _create_test_image((128, 128))
    transformed = transform_image(pil_img, (64, 64))
    assert transformed.dtype == np.float32, f"Expected float32 but got {transformed.dtype}"


def test_transform_image_uses_inter_area_interpolation() -> None:
    rng = np.random.default_rng(0)
    raw = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    pil_img = Image.fromarray(raw)
    target_size = (32, 32)

    transformed = transform_image(image=pil_img, new_size=target_size)
    expected_area = normalize(
        np_image=cv2.resize(raw.astype(np.float32), target_size, interpolation=cv2.INTER_AREA),
        mean=DATASET_MEAN,
        std=DATASET_STD,
    )
    cubic = normalize(
        np_image=cv2.resize(raw.astype(np.float32), target_size, interpolation=cv2.INTER_CUBIC),
        mean=DATASET_MEAN,
        std=DATASET_STD,
    )

    np.testing.assert_array_equal(transformed, expected_area)
    assert not np.allclose(transformed, cubic)


def _png_with_color_key(key: Any) -> Image.Image:
    image = Image.new("RGB", (2, 2), (255, 0, 0))
    image.putpixel((1, 1), (0, 0, 255))
    buffer = BytesIO()
    image.save(buffer, format="PNG", transparency=key)
    return Image.open(BytesIO(buffer.getvalue()))


def test_transform_image_composites_rgb_color_key_over_white() -> None:
    loaded = _png_with_color_key((255, 0, 0))
    assert loaded.mode == "RGB"
    keyed = transform_image(loaded, (2, 2))
    assert np.array_equal(keyed, transform_image(loaded.convert("RGBA"), (2, 2)))
    assert not np.array_equal(keyed, transform_image(Image.new("RGB", (2, 2), (255, 0, 0)), (2, 2)))


@pytest.mark.parametrize("key", ["text chunk", (65535, 0, 0)])  # a PNG text chunk, a 16-bit color key
def test_transform_image_ignores_non_color_key_transparency(key: Any) -> None:
    loaded = _png_with_color_key((255, 0, 0))
    loaded.info["transparency"] = key
    assert np.array_equal(transform_image(loaded, (2, 2)), transform_image(loaded.convert("RGB"), (2, 2)))


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
@pytest.mark.parametrize("source", ["model_construct_chunk", "file_uri"])
def test_image_from_chunk_applies_exif_orientation(tmp_path: Path, orientation: int, source: str) -> None:
    raw = encode_image_with_exif_orientation(image=asymmetric_rgb_image(size=(12, 8)), orientation=orientation)
    expected = ImageOps.exif_transpose(Image.open(BytesIO(raw)))

    if source == "model_construct_chunk":
        chunk: ImageChunk | ImageURLChunk = ImageChunk.model_construct(image=Image.open(BytesIO(raw)))
    else:
        image_path = tmp_path / f"oriented_{orientation}.png"
        image_path.write_bytes(raw)
        chunk = ImageURLChunk(image_url=image_path.as_uri())

    loaded = image_from_chunk(chunk=chunk)

    assert loaded.size == expected.size
    assert np.array_equal(np.asarray(loaded), np.asarray(expected))


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_image_encoder_applies_exif_orientation_consistently(orientation: int) -> None:
    # 48x32 -> 3x2 patches unrotated vs 2x3 patches after 90/270 degree rotation.
    raw = encode_image_with_exif_orientation(image=asymmetric_rgb_image(size=(48, 32)), orientation=orientation)
    upright = ImageOps.exif_transpose(Image.open(BytesIO(raw)))
    encoder = _encoder(spatial_merge_size=1)
    expected = encoder(ImageChunk(image=upright))

    # Swapped dimensions (6 and 8) must produce 2x3 token grid (9 tokens) vs 3x2 (8 tokens).
    expected_token_count = 9 if orientation in (6, 8) else 8
    assert len(expected.tokens) == expected_token_count

    encoded = base64.b64encode(raw).decode("ascii")
    chunks: list[ImageChunk | ImageURLChunk] = [
        ImageChunk(image=Image.open(BytesIO(raw))),
        ImageURLChunk(image_url=f"data:image/png;base64,{encoded}"),
    ]
    for chunk in chunks:
        result = encoder(chunk)
        assert result.tokens == expected.tokens
        np.testing.assert_array_equal(result.image, expected.image)


@pytest.mark.parametrize("mode", ["RGBA", "RGB_color_key", "P_transparency"])
def test_image_encoder_exif_orientation_preserves_transparency(mode: str) -> None:
    size = (32, 16)
    half_box = (0, 0, size[0] // 2, size[1] // 2)
    if mode == "RGBA":
        image = Image.new("RGBA", size, (20, 40, 200, 0))
        image.paste((220, 30, 30, 255), half_box)
        raw = encode_image_with_exif_orientation(image=image, orientation=6)
    elif mode == "RGB_color_key":
        image = Image.new("RGB", size, (255, 0, 0))
        image.paste((0, 0, 255), half_box)
        raw = encode_image_with_exif_orientation(image=image, orientation=6, transparency=(255, 0, 0))
    else:
        image = Image.new("P", size, 0)
        image.putpalette([255, 0, 0, 0, 0, 255] + [0] * (254 * 3))
        image.paste(1, half_box)
        raw = encode_image_with_exif_orientation(image=image, orientation=6, transparency=0)

    upright = ImageOps.exif_transpose(Image.open(BytesIO(raw)))
    encoder = _encoder(spatial_merge_size=1)
    expected = encoder(ImageChunk(image=upright))

    encoded = base64.b64encode(raw).decode("ascii")
    result = encoder(ImageURLChunk(image_url=f"data:image/png;base64,{encoded}"))

    assert result.tokens == expected.tokens
    np.testing.assert_array_equal(result.image, expected.image)


@pytest.mark.parametrize("size", [(0, 40), (40, 0), (0, 0), (0, 5000)])
def test_image_encoder_rejects_zero_width_or_height(size: tuple[int, int]) -> None:
    encoder = ImageEncoder(
        ImageConfig(image_patch_size=16, max_image_size=1024), SpecialImageIDs(img=1, img_break=2, img_end=3)
    )

    with pytest.raises(ValueError, match=rf"Unsupported image dimensions \(width: {size[0]}, height: {size[1]}\)"):
        encoder(ImageChunk(image=Image.new("RGB", size)))
