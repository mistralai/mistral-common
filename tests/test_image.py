import base64
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pytest
import requests
from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError

from mistral_common.exceptions import ImageDecodeException
from mistral_common.image import download_image, maybe_apply_exif_orientation, maybe_load_image_from_str_or_bytes
from mistral_common.protocol.instruct.chunk import (
    ImageChunk,
    ImageURLChunk,
    TextChunk,
)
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
from mistral_common.utils.download import (
    DOWNLOAD_TIMEOUT_ENV_KEY,
    DownloadTimeout,
    resolve_env_download_timeout,
)


def _create_test_image(size: tuple[int, int], color: tuple[int, int, int] = (128, 128, 128)) -> Image.Image:
    return Image.new("RGB", size, color)


@pytest.fixture
def special_token_ids() -> SpecialImageIDs:
    return SpecialImageIDs(img=0, img_break=1, img_end=2)


@pytest.mark.parametrize("spatial_merge_size", [1, 2])
def test_image_to_num_tokens(spatial_merge_size: int, special_token_ids: SpecialImageIDs) -> None:
    image_config = ImageConfig(
        image_patch_size=16 // spatial_merge_size,
        max_image_size=128,
        spatial_merge_size=spatial_merge_size,
    )
    image_encoder = ImageEncoder(image_config, special_token_ids)

    for size, exp in [(4, 1), (16, 1), (128, 8), (512, 8), (2048, 8)]:
        img = Image.new("RGB", (size, size), "red")
        assert image_encoder._image_to_num_tokens(img) == (exp, exp)

    for size1, size2, exp1, exp2 in [
        (4, 2, 1, 1),
        (8, 16, 1, 1),
        (128, 64, 8, 4),
        (512, 1024, 4, 8),
    ]:
        img = Image.new("RGB", (size1, size2), "red")
        assert image_encoder._image_to_num_tokens(img) == (exp1, exp2)


@pytest.mark.parametrize("spatial_merge_size", [1, 2])
@pytest.mark.parametrize("size", [(1, 512), (4, 10000), (10000, 4), (2, 4096)])
def test_image_to_num_tokens_extreme_aspect_ratio(
    special_token_ids: SpecialImageIDs, size: tuple[int, int], spatial_merge_size: int
) -> None:
    image_config = ImageConfig(
        image_patch_size=16 // spatial_merge_size,
        max_image_size=128,
        spatial_merge_size=spatial_merge_size,
    )
    image_encoder = ImageEncoder(image_config, special_token_ids)

    img = Image.new("RGB", size, "red")
    w_tokens, h_tokens = image_encoder._image_to_num_tokens(img)
    assert w_tokens >= 1 and h_tokens >= 1
    encoding = image_encoder(ImageChunk(image=img))
    assert len(encoding.tokens) == (w_tokens + 1) * h_tokens


@pytest.mark.parametrize("spatial_merge_size", [1, 2])
def test_download_image(spatial_merge_size: int, special_token_ids: SpecialImageIDs) -> None:
    image_config = ImageConfig(
        image_patch_size=16 // spatial_merge_size,
        max_image_size=128,
        spatial_merge_size=spatial_merge_size,
    )
    image_encoder = ImageEncoder(image_config, special_token_ids)

    test_image1 = _create_test_image((500, 300), color=(128, 128, 128))
    test_image2 = _create_test_image((400, 600), color=(100, 150, 200))

    def mock_get(url: str, headers: Any = None, timeout: Any = None) -> Any:
        mock_response = Mock()

        if url == url1:
            img_byte_arr = BytesIO()
            test_image1.save(img_byte_arr, format="PNG")
            mock_response.content = img_byte_arr.getvalue()
        elif url == url2:
            img_byte_arr = BytesIO()
            test_image2.save(img_byte_arr, format="PNG")
            mock_response.content = img_byte_arr.getvalue()
        else:
            raise requests.exceptions.RequestException("Download failed")

        mock_response.raise_for_status = Mock()
        return mock_response

    url1 = "https://upload.wikimedia.org/wikipedia/commons/d/da/2015_Kaczka_krzy%C5%BCowka_w_wodzie_%28samiec%29.jpg"
    url2 = "https://upload.wikimedia.org/wikipedia/commons/7/77/002_The_lion_king_Snyggve_in_the_Serengeti_National_Park_Photo_by_Giles_Laurent.jpg"

    with patch("mistral_common.image.requests.get", side_effect=mock_get):
        for url, expected_image in [(url1, test_image1), (url2, test_image2)]:
            content = ImageURLChunk(image_url=url)
            result = image_encoder(content)

            assert result.image is not None, "Image should be processed successfully"

    # Test request error.
    invalid_url = "https://invalid.url/image.jpg"
    response = requests.Response()
    response.status_code = 404
    response._content = b"Not found"

    with patch("mistral_common.image.requests.get", return_value=response):
        with pytest.raises(requests.exceptions.HTTPError, match="404 Client Error"):
            content = ImageURLChunk(image_url=invalid_url)
            image_encoder(content)


@pytest.mark.parametrize("url", ["data:image/png;base64", "data:image/png;base64,"])
def test_image_from_chunk_data_url_without_payload(url: str) -> None:
    with pytest.raises(ValueError, match="Invalid base64 data URL"):
        image_from_chunk(chunk=ImageURLChunk(image_url=url))


def test_image_from_chunk_bare_file_name_is_unsupported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _create_test_image((8, 8)).save(tmp_path / "file.png")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="Unsupported image url scheme"):
        image_from_chunk(chunk=ImageURLChunk(image_url="file.png"))


def test_image_from_chunk_file_uri(tmp_path: Path) -> None:
    image_path = tmp_path / "image.png"
    _create_test_image((8, 8)).save(image_path)

    image = image_from_chunk(chunk=ImageURLChunk(image_url=f"file://{image_path}"))
    assert image.size == (8, 8)


def _mock_png_response() -> Mock:
    img_byte_arr = BytesIO()
    _create_test_image((8, 8)).save(img_byte_arr, format="PNG")
    mock_response = Mock()
    mock_response.content = img_byte_arr.getvalue()
    mock_response.raise_for_status = Mock()
    return mock_response


def test_image_download_timeout_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DOWNLOAD_TIMEOUT_ENV_KEY, raising=False)
    assert resolve_env_download_timeout() == 10.0


@pytest.mark.parametrize("value", ["invalid", "0", "-1", "inf", "-inf", "nan"])
def test_image_download_timeout_rejects_invalid_env(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(DOWNLOAD_TIMEOUT_ENV_KEY, value)

    with pytest.raises(ValueError, match="expected a positive finite number of seconds"):
        resolve_env_download_timeout()


def test_download_image_passes_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DOWNLOAD_TIMEOUT_ENV_KEY, raising=False)
    mock_response = _mock_png_response()

    with patch("mistral_common.image.requests.get", return_value=mock_response) as mock_get:
        download_image(url="https://example.com/image.png", timeout=10.0)
    assert mock_get.call_args.kwargs.get("timeout") == 10.0

    timeout_error = requests.exceptions.ReadTimeout("timed out")
    with (
        patch("mistral_common.image.requests.get", side_effect=timeout_error),
        pytest.raises(
            requests.exceptions.Timeout,
            match=r"timed out after 10\.0 seconds\. Pass a larger `timeout` or set the environment variable "
            rf"`{DOWNLOAD_TIMEOUT_ENV_KEY}` to increase the timeout\.",
        ) as exc_info,
    ):
        download_image(url="https://example.com/image.png", timeout=10.0)
    assert exc_info.value.__cause__ is timeout_error


def test_download_image_preserves_request_error() -> None:
    request_error = requests.exceptions.ConnectionError("connection failed")

    with (
        patch("mistral_common.image.requests.get", side_effect=request_error),
        pytest.raises(requests.exceptions.ConnectionError) as exc_info,
    ):
        download_image(url="https://example.com/image.png", timeout=10.0)

    assert exc_info.value is request_error


def test_download_image_preserves_image_error() -> None:
    image_error = UnidentifiedImageError("invalid image")

    with (
        patch("mistral_common.image.requests.get", return_value=_mock_png_response()),
        patch("mistral_common.image.Image.open", side_effect=image_error),
        pytest.raises(ImageDecodeException) as exc_info,
    ):
        download_image(url="https://example.com/image.png", timeout=10.0)

    assert exc_info.value.__cause__ is image_error


def test_download_image_uses_env_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DOWNLOAD_TIMEOUT_ENV_KEY, "30")

    with patch("mistral_common.image.requests.get", return_value=_mock_png_response()) as mock_get:
        download_image(url="https://example.com/image.png", timeout=None)
    assert mock_get.call_args.kwargs.get("timeout") == 30.0


def test_download_image_explicit_timeout_overrides_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(DOWNLOAD_TIMEOUT_ENV_KEY, "30")

    with patch("mistral_common.image.requests.get", return_value=_mock_png_response()) as mock_get:
        download_image(url="https://example.com/image.png", timeout=5.0)
    assert mock_get.call_args.kwargs.get("timeout") == 5.0


@pytest.mark.parametrize("timeout", [5, "2.5", 7.0])
def test_download_image_accepts_numbers_as_timeout(timeout: DownloadTimeout) -> None:
    with patch("mistral_common.image.requests.get", return_value=_mock_png_response()) as mock_get:
        download_image(url="https://example.com/image.png", timeout=timeout)
    assert mock_get.call_args.kwargs.get("timeout") == float(timeout)


@pytest.mark.parametrize("timeout", [0, 0.0, -1.0, float("inf"), float("-inf"), float("nan"), "abc", None.__class__])
def test_download_image_rejects_invalid_timeout(timeout: object) -> None:
    with (
        patch("mistral_common.image.requests.get") as mock_get,
        pytest.raises(ValueError, match="timeout must be a positive finite number, got timeout="),
    ):
        download_image(url="https://example.com/image.png", timeout=timeout)  # type: ignore[arg-type]
    mock_get.assert_not_called()


@pytest.mark.parametrize("spatial_merge_size", [1, 2])
def test_image_encoder(spatial_merge_size: int, special_token_ids: SpecialImageIDs) -> None:
    image_config = ImageConfig(
        image_patch_size=16 // spatial_merge_size,
        max_image_size=128,
        spatial_merge_size=spatial_merge_size,
    )
    image_encoder = ImageEncoder(image_config, special_token_ids)

    size = 386
    img = Image.new("RGB", (size, size), "red")
    img_chunk = ImageChunk(image=img)
    text_chunk = TextChunk(text="")

    with pytest.raises(AttributeError):
        image_encoder(text_chunk)  # type: ignore[arg-type]

    output = image_encoder(img_chunk)
    tokens, image = output.tokens, output.image

    w, h = image_encoder._image_to_num_tokens(img)
    # max image size 128
    assert image.shape == (3, 128, 128)
    assert (
        w * image_config.image_patch_size * spatial_merge_size,
        h * image_config.image_patch_size * spatial_merge_size,
    ) == (128, 128)
    assert len(tokens) == (w + 1) * h

    size = 111  # nearest multiple of sixteen lower than 128 is 112
    img = Image.new("RGB", (size, size), "red")
    img_chunk = ImageChunk(image=img)
    text_chunk = TextChunk(text="")

    with pytest.raises(AttributeError):
        image_encoder(text_chunk)  # type: ignore[arg-type]

    output = image_encoder(img_chunk)
    tokens, image = output.tokens, output.image
    assert image.shape == (3, 112, 112)
    w, h = image_encoder._image_to_num_tokens(img)
    assert (
        w * image_config.image_patch_size * spatial_merge_size,
        h * image_config.image_patch_size * spatial_merge_size,
    ) == (112, 112)
    assert len(tokens) == (w + 1) * h


@pytest.mark.parametrize(
    "size, spatial_merge_size",
    [
        ((200, 311), 1),
        ((300, 212), 1),
        ((251, 1374), 1),
        ((1475, 477), 1),
        ((1344, 1544), 1),
        ((2133, 3422), 1),
        ((200, 311), 2),
        ((300, 212), 2),
        ((251, 1374), 2),
        ((1475, 477), 2),
        ((1344, 1544), 2),
        ((2133, 3422), 2),
    ],
)
def test_image_processing(special_token_ids: SpecialImageIDs, size: tuple[int, int], spatial_merge_size: int) -> None:
    image_config = ImageConfig(
        image_patch_size=16 // spatial_merge_size,
        max_image_size=1024,
        spatial_merge_size=spatial_merge_size,
    )
    image_encoder = ImageEncoder(image_config, special_token_ids)

    # all images with w,h >= 1024 should be resized to 1024
    # else round to nearest multiple of 16
    # all while keeping the aspect ratio
    EXP_IMG_SIZES = {
        (200, 311): (208, 320),
        (300, 212): (304, 224),
        (251, 1374): (192, 1024),
        (1475, 477): (1024, 336),
        (1344, 1544): (896, 1024),
        (2133, 3422): (640, 1024),
    }
    # Expected sums for gray test images (RGB: 128, 128, 128)
    # These are manually calculated based on the normalization process and image size
    # The spatial_merge_size doesn't affect image sums, only token generation
    EXP_IMG_SUM = {
        (200, 311): 38949.706477,
        (300, 212): 39848.559487,
        (251, 1374): 115051.500823,
        (1475, 477): 201339.957814,
        (1344, 1544): 536907.040239,
        (2133, 3422): 383504.917753,
    }

    test_image = _create_test_image(size, color=(128, 128, 128))
    content = ImageChunk(image=test_image)

    image = image_encoder(content).image

    expected_sum = EXP_IMG_SUM[size]

    assert image.transpose().shape[:2] == EXP_IMG_SIZES[size], image.transpose().shape[:2]
    assert np.abs(image).sum(dtype=np.float64) - expected_sum < 1e-1, np.abs(image).sum(dtype=np.float64)


@pytest.mark.parametrize("spatial_merge_size", [1, 2])
def test_image_encoder_formats(spatial_merge_size: int, special_token_ids: SpecialImageIDs) -> None:
    image_config = ImageConfig(
        image_patch_size=16 // spatial_merge_size,
        max_image_size=1024,
        spatial_merge_size=spatial_merge_size,
    )
    image_encoder = ImageEncoder(image_config, special_token_ids)

    pil = _create_test_image((200, 300))
    buffer = BytesIO()
    pil.save(buffer, "PNG")
    img_data = buffer.getvalue()
    data_url = f"data:image/jpeg;base64,{base64.b64encode(img_data).decode('utf-8')}"

    img_pil = ImageChunk(image=pil)
    img_url = ImageURLChunk(image_url="https://url.com")
    img_data_url = ImageURLChunk(image_url=data_url)

    outputs = []
    for content in [img_pil, img_data_url]:
        assert isinstance(content, (ImageChunk, ImageURLChunk))
        outputs.append(image_encoder(content))

    def mock_get(url: str, headers: Any = None, timeout: Any = None) -> Any:
        mock_response = Mock()

        if url == "https://url.com":
            mock_response.content = img_data
        else:
            raise requests.exceptions.RequestException("Download failed")
        mock_response.raise_fort_status = Mock()
        return mock_response

    with patch("mistral_common.image.requests.get", side_effect=mock_get):
        outputs.append(image_encoder(img_url))

    for output in outputs[1:]:
        assert (output.image == outputs[0].image).all()
        assert output.tokens == outputs[0].tokens


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_normalize_dtype_preservation(dtype: type) -> None:
    image: np.ndarray = np.zeros((64, 64, 3), dtype=dtype)
    normalized = normalize(image, DATASET_MEAN, DATASET_STD)
    assert normalized.dtype == dtype, f"Expected {dtype} but got {normalized.dtype}"


def test_transform_image_returns_float32() -> None:
    pil_img = _create_test_image((128, 128))
    transformed = transform_image(pil_img, (64, 64))
    assert transformed.dtype == np.float32, f"Expected float32 but got {transformed.dtype}"


def _asymmetric_rgb_image(size: tuple[int, int] = (6, 4)) -> Image.Image:
    width, height = size
    image = Image.new("RGB", size, (30, 30, 30))
    image.paste((220, 40, 40), (0, 0, width // 2, height // 2))
    image.paste((40, 220, 40), (width // 2, 0, width, height // 2))
    image.paste((40, 40, 220), (0, height // 2, width // 2, height))
    return image


def _encode_image_with_exif_orientation(
    image: Image.Image,
    *,
    orientation: int | None,
    image_format: str = "PNG",
    transparency: Any = None,
) -> bytes:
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


@pytest.mark.parametrize("orientation", [1, 2, 3, 4, 5, 6, 7, 8])
def test_maybe_apply_exif_orientation_transforms_orientations(orientation: int) -> None:
    raw = _encode_image_with_exif_orientation(image=_asymmetric_rgb_image(size=(6, 4)), orientation=orientation)
    loaded = Image.open(BytesIO(raw))
    expected = ImageOps.exif_transpose(Image.open(BytesIO(raw)))

    upright = maybe_apply_exif_orientation(image=loaded)

    expected_size = (4, 6) if orientation >= 5 else (6, 4)
    assert upright.size == expected_size
    assert upright.format == "PNG"
    assert np.array_equal(np.asarray(upright), np.asarray(expected))
    reapplied = maybe_apply_exif_orientation(image=upright)
    assert reapplied is upright
    if orientation > 1:
        assert ExifTags.Base.Orientation not in upright.getexif()
        # Caller's image metadata must remain intact.
        assert loaded.getexif().get(ExifTags.Base.Orientation) == orientation
    else:
        assert upright is loaded


def _webp_bytes_with_raw_exif(exif_bytes: bytes) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (6, 4), "red").save(buffer, format="WEBP", exif=exif_bytes)
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("image_bytes", "expected_size"),
    [
        pytest.param(
            _encode_image_with_exif_orientation(image=_asymmetric_rgb_image(size=(6, 4)), orientation=None),
            (6, 4),
            id="untagged",
        ),
        pytest.param(
            _encode_image_with_exif_orientation(image=_asymmetric_rgb_image(size=(6, 4)), orientation=0),
            (6, 4),
            id="orientation-0",
        ),
        pytest.param(
            _encode_image_with_exif_orientation(image=_asymmetric_rgb_image(size=(6, 4)), orientation=9),
            (6, 4),
            id="orientation-9",
        ),
        pytest.param(
            _webp_bytes_with_raw_exif(b"Exif\x00\x00not-a-tiff-header!"),
            (6, 4),
            id="malformed-webp-header",
        ),
        pytest.param(
            _webp_bytes_with_raw_exif(b"Exif\x00\x00II*\x00"),
            (6, 4),
            id="truncated-webp-header",
        ),
    ],
)
def test_maybe_apply_exif_orientation_passthrough_when_untagged_or_invalid(
    image_bytes: bytes,
    expected_size: tuple[int, int],
) -> None:
    loaded = Image.open(BytesIO(image_bytes))
    expected_pixels = np.asarray(Image.open(BytesIO(image_bytes)))
    expected_format = loaded.format

    result = maybe_apply_exif_orientation(image=loaded)

    assert result is loaded
    assert result.size == expected_size
    assert result.format == expected_format
    assert np.array_equal(np.asarray(result), expected_pixels)


def test_maybe_apply_exif_orientation_tiff_does_not_double_rotate() -> None:
    raw = _encode_image_with_exif_orientation(
        image=_asymmetric_rgb_image(size=(6, 4)), orientation=6, image_format="TIFF"
    )
    loaded = Image.open(BytesIO(raw))
    expected = ImageOps.exif_transpose(Image.open(BytesIO(raw)))

    upright = maybe_apply_exif_orientation(image=loaded)

    assert upright.size == (4, 6)
    assert upright.format == "TIFF"
    assert np.array_equal(np.asarray(upright), np.asarray(expected))
    reapplied = maybe_apply_exif_orientation(image=upright)
    assert reapplied is upright


def test_load_image_preserves_identity_when_no_exif_orientation() -> None:
    image = _asymmetric_rgb_image(size=(6, 4))

    assert maybe_load_image_from_str_or_bytes(x=image) is image
    chunk = ImageChunk(image=image)
    assert chunk.image is image
    assert image_from_chunk(chunk=chunk) is image


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
@pytest.mark.parametrize("loader", ["pil", "bytes", "base64", "data_url", "download_image"])
def test_load_image_applies_exif_orientation_across_inputs(orientation: int, loader: str) -> None:
    raw = _encode_image_with_exif_orientation(image=_asymmetric_rgb_image(size=(6, 4)), orientation=orientation)
    expected = ImageOps.exif_transpose(Image.open(BytesIO(raw)))
    encoded = base64.b64encode(raw).decode("ascii")

    if loader == "pil":
        loaded = maybe_load_image_from_str_or_bytes(x=Image.open(BytesIO(raw)))
    elif loader == "bytes":
        loaded = maybe_load_image_from_str_or_bytes(x=raw)
    elif loader == "base64":
        loaded = maybe_load_image_from_str_or_bytes(x=encoded)
    elif loader == "data_url":
        loaded = maybe_load_image_from_str_or_bytes(x=f"data:image/png;base64,{encoded}")
    else:
        mock_response = Mock()
        mock_response.content = raw
        mock_response.raise_for_status = Mock()
        with patch("mistral_common.image.requests.get", return_value=mock_response):
            loaded = download_image(url="https://example.com/photo.png", timeout=10.0)

    assert loaded.size == expected.size
    assert loaded.format == "PNG"
    assert np.array_equal(np.asarray(loaded), np.asarray(expected))


def test_image_chunk_preserves_format_and_upright_pixels_on_round_trip() -> None:
    raw = _encode_image_with_exif_orientation(
        image=_asymmetric_rgb_image(size=(6, 4)), orientation=6, image_format="JPEG"
    )
    chunk = ImageChunk.model_validate({"image": raw})

    assert chunk.image.size == (4, 6)
    assert chunk.image.format == "JPEG"

    dumped = chunk.model_dump(mode="json", context={"add_format_prefix": True})
    assert dumped["image"].startswith("data:image/jpeg;base64,")

    reloaded = ImageChunk.model_validate(dumped)
    assert reloaded.image.size == (4, 6)
    assert reloaded.image.format == "JPEG"
    assert ExifTags.Base.Orientation not in reloaded.image.getexif()


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
@pytest.mark.parametrize("source", ["model_construct_chunk", "file_uri"])
def test_image_from_chunk_applies_exif_orientation(tmp_path: Path, orientation: int, source: str) -> None:
    raw = _encode_image_with_exif_orientation(image=_asymmetric_rgb_image(size=(12, 8)), orientation=orientation)
    expected = ImageOps.exif_transpose(Image.open(BytesIO(raw)))

    if source == "model_construct_chunk":
        chunk: ImageChunk | ImageURLChunk = ImageChunk.model_construct(image=Image.open(BytesIO(raw)))
    else:
        image_path = tmp_path / f"oriented_{orientation}.png"
        image_path.write_bytes(raw)
        chunk = ImageURLChunk(image_url=f"file://{image_path}")

    loaded = image_from_chunk(chunk=chunk)

    assert loaded.size == expected.size
    assert np.array_equal(np.asarray(loaded), np.asarray(expected))


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_image_encoder_applies_exif_orientation_consistently(
    orientation: int, special_token_ids: SpecialImageIDs
) -> None:
    # 48x32 -> 3x2 patches unrotated vs 2x3 patches after 90/270 degree rotation.
    raw = _encode_image_with_exif_orientation(image=_asymmetric_rgb_image(size=(48, 32)), orientation=orientation)
    upright = ImageOps.exif_transpose(Image.open(BytesIO(raw)))
    encoder = ImageEncoder(
        ImageConfig(image_patch_size=16, max_image_size=128, spatial_merge_size=1), special_token_ids
    )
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
def test_image_encoder_exif_orientation_preserves_transparency(mode: str, special_token_ids: SpecialImageIDs) -> None:
    size = (32, 16)
    half_box = (0, 0, size[0] // 2, size[1] // 2)
    if mode == "RGBA":
        image = Image.new("RGBA", size, (20, 40, 200, 0))
        image.paste((220, 30, 30, 255), half_box)
        raw = _encode_image_with_exif_orientation(image=image, orientation=6)
    elif mode == "RGB_color_key":
        image = Image.new("RGB", size, (255, 0, 0))
        image.paste((0, 0, 255), half_box)
        raw = _encode_image_with_exif_orientation(image=image, orientation=6, transparency=(255, 0, 0))
    else:
        image = Image.new("P", size, 0)
        image.putpalette([255, 0, 0, 0, 0, 255] + [0] * (254 * 3))
        image.paste(1, half_box)
        raw = _encode_image_with_exif_orientation(image=image, orientation=6, transparency=0)

    upright = ImageOps.exif_transpose(Image.open(BytesIO(raw)))
    encoder = ImageEncoder(
        ImageConfig(image_patch_size=16, max_image_size=128, spatial_merge_size=1), special_token_ids
    )
    expected = encoder(ImageChunk(image=upright))

    encoded = base64.b64encode(raw).decode("ascii")
    result = encoder(ImageURLChunk(image_url=f"data:image/png;base64,{encoded}"))

    assert result.tokens == expected.tokens
    np.testing.assert_array_equal(result.image, expected.image)
