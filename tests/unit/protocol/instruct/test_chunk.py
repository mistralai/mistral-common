import base64
import io
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from openai.types.chat.chat_completion_content_part_image_param import (
    ChatCompletionContentPartImageParam as OpenAIImageChunk,
)
from PIL import Image
from pydantic import BaseModel, ValidationError

from mistral_common.exceptions import InvalidContentChunkException, InvalidRequestException
from mistral_common.protocol.instruct.chunk import (
    AudioChunk,
    AudioURL,
    AudioURLChunk,
    AudioURLType,
    ImageChunk,
    ImageURL,
    ImageURLChunk,
    TextChunk,
    ThinkChunk,
    _convert_openai_content_chunks,
)
from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest


@pytest.mark.parametrize(
    ("chunk", "openai_chunk", "canonical_chunk"),
    [
        pytest.param(
            TextChunk(text="Hello"),
            {"type": "text", "text": "Hello"},
            TextChunk(text="Hello"),
            id="text",
        ),
        pytest.param(
            ThinkChunk(thinking="Finished"),
            {"type": "thinking", "thinking": "Finished"},
            ThinkChunk(thinking="Finished"),
            id="thinking",
        ),
    ],
)
def test_text_and_thinking_chunks_convert_with_explicit_canonical_values(
    chunk: TextChunk | ThinkChunk,
    openai_chunk: dict[str, Any],
    canonical_chunk: TextChunk | ThinkChunk,
) -> None:
    assert chunk.to_openai() == openai_chunk
    assert type(chunk).from_openai(openai_chunk) == canonical_chunk


@pytest.mark.parametrize("closed", [True, False])
def test_thinking_chunk_from_openai_ignores_closed(closed: bool) -> None:
    openai_chunk = {"type": "thinking", "thinking": "Finished", "closed": closed}

    imported = ThinkChunk.from_openai(openai_chunk)

    assert imported == ThinkChunk(thinking="Finished")
    assert imported.to_openai() == {"type": "thinking", "thinking": "Finished"}


@pytest.mark.parametrize(
    ("constructor", "field"),
    [
        pytest.param(
            lambda: TextChunk(text="Hello", extra="bad"),  # type: ignore[call-arg]
            "extra",
            id="text-chunk-extra",
        ),
        pytest.param(
            lambda: ThinkChunk(thinking="Hello", closed=True),  # type: ignore[call-arg]
            "closed",
            id="think-chunk-closed",
        ),
    ],
)
def test_chunk_direct_construction_rejects_extra_fields(constructor: Callable[[], BaseModel], field: str) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted") as error:
        constructor()

    assert error.value.errors()[0]["type"] == "extra_forbidden"
    assert error.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize(
    ("openai_chunk", "expected"),
    [
        pytest.param(
            {"type": "text", "text": "Hello", "annotations": []},
            TextChunk(text="Hello"),
            id="text-annotations",
        ),
        pytest.param(
            {"type": "thinking", "thinking": "hmm", "extra": 1},
            ThinkChunk(thinking="hmm"),
            id="thinking-extra-field",
        ),
        pytest.param(
            {
                "type": "audio_url",
                "audio_url": {"url": "https://example.com/audio.wav"},
                "extra": True,
            },
            AudioURLChunk(audio_url=AudioURL(url="https://example.com/audio.wav")),
            id="audio-url-extra-field",
        ),
        pytest.param(
            {
                "type": "input_audio",
                "input_audio": {"data": "audio-data", "format": "wav"},
                "extra": True,
            },
            AudioChunk(input_audio="audio-data"),
            id="input-audio-data-and-extra-field",
        ),
        pytest.param(
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/image.png", "detail": "low", "format": "image/png"},
                "extra": True,
            },
            ImageURLChunk(image_url=ImageURL(url="https://example.com/image.png", detail="low")),
            id="image-url-extra-fields",
        ),
    ],
)
def test_from_openai_drops_unknown_fields_and_converts_known_data(
    openai_chunk: dict[str, Any], expected: TextChunk | ThinkChunk | AudioURLChunk | AudioChunk | ImageURLChunk
) -> None:
    chunk_type = expected.__class__

    assert chunk_type.from_openai(openai_chunk) == expected


@pytest.mark.parametrize(
    ("format", "representation"),
    [
        pytest.param("wav", "base64", id="wav-base64"),
        pytest.param("wav", "bytes", id="wav-raw-bytes"),
        pytest.param("wav", "data-url", id="wav-data-url"),
        pytest.param("flac", "base64", id="flac-base64"),
        pytest.param("flac", "bytes", id="flac-raw-bytes"),
        pytest.param("flac", "data-url", id="flac-data-url"),
    ],
)
def test_audio_chunk_conversion_preserves_data_and_detected_format(format: str, representation: str) -> None:
    audio_buffer = io.BytesIO()
    audio_samples = np.array([0.0, 0.25, -0.25, 0.5], dtype=np.float32)
    sf.write(file=audio_buffer, data=audio_samples, samplerate=16000, format=format)
    audio_bytes = audio_buffer.getvalue()
    expected_data = base64.b64encode(audio_bytes).decode("ascii")

    if representation == "bytes":
        input_audio: str | bytes = audio_bytes
    elif representation == "data-url":
        input_audio = f"data:audio/{format};base64,{expected_data}"
    else:
        input_audio = expected_data

    chunk = AudioChunk(input_audio=input_audio)
    expected_openai_chunk = {
        "type": "input_audio",
        "input_audio": {"data": expected_data, "format": format},
    }
    openai_chunk = chunk.to_openai()

    assert openai_chunk == expected_openai_chunk
    assert AudioChunk.from_openai(openai_chunk) == AudioChunk(input_audio=expected_data)


@pytest.mark.parametrize("raw_audio", [b"RIFF\xff\xfb\xef", b"text"], ids=["invalid-utf8", "valid-utf8"])
def test_audio_chunk_json_serializes_bytes_as_base64(raw_audio: bytes) -> None:
    request = ChatCompletionRequest(messages=[UserMessage(content=[AudioChunk(input_audio=raw_audio)])])
    expected_chunk = AudioChunk(input_audio=base64.b64encode(raw_audio).decode("ascii"))
    expected = ChatCompletionRequest(messages=[UserMessage(content=[expected_chunk])])

    assert ChatCompletionRequest.model_validate_json(request.model_dump_json()) == expected
    assert ChatCompletionRequest.model_validate(request.model_dump(mode="json")) == expected


def test_audio_chunk_serialization_keeps_python_bytes_and_json_strings() -> None:
    data_url = "data:audio/wav;base64,YXVkaW8="

    assert AudioChunk(input_audio=b"\xff").model_dump()["input_audio"] == b"\xff"
    assert AudioChunk(input_audio=data_url).model_dump(mode="json")["input_audio"] == data_url


@pytest.mark.parametrize(
    ("url", "representation"),
    [
        pytest.param("https://example.com/audio.wav", "nested", id="https-url-object"),
        pytest.param("YXVkaW8=", "nested", id="base64-url-object"),
        pytest.param("YXVkaW8=", "string", id="base64-plain-string"),
        pytest.param("data:audio/wav;base64,YXVkaW8=", "nested", id="prefixed-data-url-object"),
    ],
)
def test_audio_url_chunk_conversion_preserves_url(url: str, representation: str) -> None:
    audio_url = url if representation == "string" else AudioURL(url=url)
    chunk = AudioURLChunk(audio_url=audio_url)
    expected_openai_chunk = {"type": "audio_url", "audio_url": {"url": url}}
    canonical_chunk = AudioURLChunk(audio_url=AudioURL(url=url))
    openai_chunk = chunk.to_openai()

    assert openai_chunk == expected_openai_chunk
    assert AudioURLChunk.from_openai(openai_chunk) == canonical_chunk


@pytest.mark.parametrize(
    ("url", "redacted_tokens"),
    [
        pytest.param(
            "htps://user:secret@example.com/audio.wav?token=xyz",
            ("htps", "secret", "example.com", "token=xyz"),
            id="mistyped-scheme",
        ),
        pytest.param(
            "s3://private-bucket/audio.wav",
            ("s3", "private-bucket", "audio.wav"),
            id="s3-scheme",
        ),
        pytest.param(
            "ftp://user:pass@files.example.com/audio.wav",
            ("ftp", "pass", "files.example.com", "audio.wav"),
            id="ftp-scheme",
        ),
        pytest.param(
            r"C:\private\audio.wav",
            ("C:", "private", "audio.wav"),
            id="windows-drive-path",
        ),
    ],
)
def test_audio_url_chunk_url_type_rejects_unsupported_schemes(url: str, redacted_tokens: tuple[str, ...]) -> None:
    with pytest.raises(InvalidRequestException) as exc_info:
        AudioURLChunk(audio_url=url).get_url_type()

    message = str(exc_info.value)
    assert message == "Unsupported audio URL scheme: expected http, https, file, or data."
    assert url not in message
    for token in redacted_tokens:
        assert token not in message


@pytest.mark.parametrize(
    "url",
    [
        pytest.param("UklGRiQAAABXQVZF", id="wav"),
        pytest.param("//uQxAAAAAAA", id="mp3-starts-with-slashes"),
        pytest.param("-_8=", id="urlsafe"),
    ],
)
def test_audio_url_chunk_url_type_keeps_base64(url: str) -> None:
    assert AudioURLChunk(audio_url=url).get_url_type() == AudioURLType.base64


def test_audio_url_chunk_from_openai_rejects_invalid_known_url() -> None:
    openai_chunk = {"type": "audio_url", "audio_url": {"url": 42}}

    with pytest.raises(ValidationError, match="url"):
        AudioURLChunk.from_openai(openai_chunk)


def test_audio_url_chunk_bare_file_path_is_not_resolved_as_file(tmp_path: Path) -> None:
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"")

    assert list(AudioURLType) == [AudioURLType.url, AudioURLType.base64, AudioURLType.file_uri]
    assert AudioURLChunk(audio_url=audio_path.as_uri()).get_url_type() == AudioURLType.file_uri
    assert AudioURLChunk(audio_url=str(audio_path)).get_url_type() == AudioURLType.base64


@pytest.mark.parametrize(
    ("url", "url_type"),
    [
        pytest.param("https://example.com/audio.wav", AudioURLType.url, id="https"),
        pytest.param("http://example.com/audio.wav", AudioURLType.url, id="http"),
        pytest.param("file:///path/to/audio.wav", AudioURLType.file_uri, id="file-uri"),
        pytest.param("data:audio/wav;base64,UklGRg==", AudioURLType.base64, id="data-url"),
        pytest.param("UklGRg==", AudioURLType.base64, id="base64"),
    ],
)
def test_audio_url_chunk_url_type_classification(url: str, url_type: AudioURLType) -> None:
    assert AudioURLChunk(audio_url=url).get_url_type() == url_type


@pytest.mark.parametrize(
    ("openai_chunk", "field"),
    [
        pytest.param({"type": "text", "text": 42}, "text", id="text-is-not-a-string"),
        pytest.param(
            {"type": "input_audio", "input_audio": {"data": []}},
            "input_audio",
            id="audio-data-is-not-a-string",
        ),
    ],
)
def test_from_openai_rejects_invalid_recognized_data(openai_chunk: dict[str, Any], field: str) -> None:
    chunk_type = TextChunk if field == "text" else AudioChunk

    with pytest.raises(ValidationError, match=field):
        chunk_type.from_openai(openai_chunk)


@pytest.mark.parametrize(
    ("openai_chunk", "field"),
    [
        pytest.param({"type": "thinking", "thinking": 42}, "thinking", id="thinking-is-not-a-string"),
    ],
)
def test_think_chunk_from_openai_rejects_invalid_recognized_fields(openai_chunk: dict[str, Any], field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        ThinkChunk.from_openai(openai_chunk)


def test_image_chunk_export_and_import_preserve_image_values() -> None:
    image = Image.new("RGB", (2, 1))
    image.putpixel((0, 0), (255, 0, 0))
    image.putpixel((1, 0), (0, 0, 255))
    chunk = ImageChunk(image=image)
    expected_openai_chunk = {
        "type": "image_url",
        "image_url": {
            "url": (
                "data:image/png;base64,"
                "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAAD0lEQVR4nGP4z8DAwPAfAAcAAf9+CLHQAAAAAElFTkSuQmCC"
            )
        },
    }

    assert chunk.to_openai() == expected_openai_chunk

    canonical_chunk = ImageChunk.from_openai(expected_openai_chunk)
    assert canonical_chunk.image.mode == "RGB"
    assert canonical_chunk.image.size == (2, 1)
    assert list(canonical_chunk.image.getdata()) == [(255, 0, 0), (0, 0, 255)]


def test_image_chunk_from_openai_does_not_mutate_input() -> None:
    openai_chunk = {
        "type": "image_url",
        "image_url": {
            "url": (
                "data:image/png;base64,"
                "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAAD0lEQVR4nGP4z8DAwPAfAAcAAf9+CLHQAAAAAElFTkSuQmCC"
            )
        },
    }
    original_openai_chunk = deepcopy(openai_chunk)

    ImageChunk.from_openai(openai_chunk)

    assert openai_chunk == original_openai_chunk


@pytest.mark.parametrize(
    ("openai_chunk", "match", "secret"),
    [
        pytest.param(
            {"type": "text", "text": "secret-payload"},
            "Expected chunk type 'image_url'.",
            "secret-payload",
            id="wrong-type",
        ),
        pytest.param(
            {"type": "image_url", "image_url": {"detail": "secret-detail"}},
            "image_url must be a mapping containing a 'url' key.",
            "secret-detail",
            id="missing-nested-url",
        ),
        pytest.param(
            {"type": "image_url"},
            "image_url must be a mapping containing a 'url' key.",
            "secret",
            id="missing-image-url",
        ),
        pytest.param(
            {"type": "image_url", "image_url": "https://secret.example/img.png"},
            "image_url must be a mapping containing a 'url' key.",
            "secret.example",
            id="non-mapping-image-url",
        ),
        pytest.param(
            "https://secret.example/img.png",
            r"^Content chunk must be a mapping, got str\.$",
            "secret.example",
            id="non-mapping-chunk",
        ),
        pytest.param(
            None,
            r"^Content chunk must be a mapping, got NoneType\.$",
            "secret",
            id="none-chunk",
        ),
        pytest.param(
            {"type": "image_url", "image_url": {"url": None}},
            r"^image_url 'url' must be a string, got NoneType\.$",
            "secret",
            id="none-url",
        ),
        pytest.param(
            {"type": "image_url", "image_url": {"url": 123}},
            r"^image_url 'url' must be a string, got int\.$",
            "123",
            id="int-url",
        ),
        pytest.param(
            {"type": "image_url", "image_url": {"url": ["data:", "secret"]}},
            r"^image_url 'url' must be a string, got list\.$",
            "secret",
            id="list-url",
        ),
        pytest.param(
            {"type": "image_url", "image_url": {"url": b"data:image/png;base64,secret"}},
            r"^image_url 'url' must be a string, got bytes\.$",
            "secret",
            id="bytes-url",
        ),
    ],
)
def test_image_chunk_from_openai_rejects_malformed_chunks(openai_chunk: Any, match: str, secret: str) -> None:
    with pytest.raises(InvalidContentChunkException, match=match) as exc_info:
        ImageChunk.from_openai(openai_chunk)

    assert not isinstance(exc_info.value, InvalidRequestException)
    assert secret not in str(exc_info.value)


@pytest.mark.parametrize(
    ("openai_chunk", "image_url_chunk", "canonical_chunk"),
    [
        pytest.param(
            {
                "type": "image_url",
                "image_url": {
                    "url": "https://upload.wikimedia.org/wikipedia/commons/d/da/2015_Kaczka_krzy%C5%BCowka_w_wodzie_%28samiec%29.jpg",
                    "detail": "auto",
                },
            },
            ImageURLChunk(
                image_url=ImageURL(
                    url="https://upload.wikimedia.org/wikipedia/commons/d/da/2015_Kaczka_krzy%C5%BCowka_w_wodzie_%28samiec%29.jpg",
                    detail="auto",
                )
            ),
            ImageURLChunk(
                image_url=ImageURL(
                    url="https://upload.wikimedia.org/wikipedia/commons/d/da/2015_Kaczka_krzy%C5%BCowka_w_wodzie_%28samiec%29.jpg",
                    detail="auto",
                )
            ),
            id="https-url-with-detail",
        ),
        pytest.param(
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0"}},
            ImageURLChunk(image_url="data:image/png;base64,iVBORw0"),
            ImageURLChunk(image_url=ImageURL(url="data:image/png;base64,iVBORw0", detail=None)),
            id="data-url-without-detail",
        ),
    ],
)
def test_image_url_chunk_conversion(
    openai_chunk: dict[str, Any],
    image_url_chunk: ImageURLChunk,
    canonical_chunk: ImageURLChunk,
) -> None:
    assert image_url_chunk.to_openai() == openai_chunk
    assert ImageURLChunk.from_openai(openai_chunk) == canonical_chunk
    assert ImageURLChunk.from_openai(OpenAIImageChunk(**openai_chunk)) == canonical_chunk  # type: ignore[typeddict-item]


@pytest.mark.parametrize(
    ("openai_chunk", "match", "secret"),
    [
        pytest.param(
            {"type": "image_url", "secret": "secret-payload"},
            r"^image_url must be provided for image_url chunks\.$",
            "secret-payload",
            id="missing-image-url",
        ),
        pytest.param(
            "image_url",
            r"^Content chunk must be a mapping, got str\.$",
            "image_url-secret",
            id="str-chunk",
        ),
        pytest.param(
            None,
            r"^Content chunk must be a mapping, got NoneType\.$",
            "secret",
            id="none-chunk",
        ),
        pytest.param(
            123,
            r"^Content chunk must be a mapping, got int\.$",
            "123",
            id="int-chunk",
        ),
    ],
)
def test_image_url_chunk_from_openai_rejects_malformed_chunks(openai_chunk: Any, match: str, secret: str) -> None:
    with pytest.raises(InvalidContentChunkException, match=match) as exc:
        ImageURLChunk.from_openai(openai_chunk)

    assert not isinstance(exc.value, InvalidRequestException)
    assert secret not in str(exc.value)


@pytest.mark.parametrize(
    ("chunk", "match", "secret"),
    [
        pytest.param("secret-text", r"^Content chunk must be a mapping, got str\.$", "secret-text", id="non-mapping"),
        pytest.param(
            {"text": "secret-text"}, "Content chunk must have a type field.", "secret-text", id="missing-type"
        ),
        pytest.param(
            {"type": "secret_chunk_type"},
            r"^Unknown content chunk type\. Expected one of: ",
            "secret_chunk_type",
            id="unknown-type",
        ),
    ],
)
def test_convert_openai_content_chunks_rejects_invalid_chunks(chunk: Any, match: str, secret: str) -> None:
    with pytest.raises(InvalidContentChunkException, match=match) as exc_info:
        _convert_openai_content_chunks(chunk)

    assert not isinstance(exc_info.value, InvalidRequestException)
    assert exc_info.value.__cause__ is None
    assert secret not in str(exc_info.value)


def _png_b64() -> str:
    r"""Encode a 1x1 PNG as base64."""
    buffer = io.BytesIO()
    Image.new("RGB", (1, 1)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _wav_b64() -> str:
    r"""Encode 100 ms of silence as base64 WAV."""
    buffer = io.BytesIO()
    sf.write(file=buffer, data=np.zeros(1600, dtype=np.float32), samplerate=16000, format="wav")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def test_image_chunk_accepts_data_url_string() -> None:
    r"""Accept a base64 data URL string where a PIL image is expected."""
    chunk = ImageChunk(image=f"data:image/png;base64,{_png_b64()}")  # type: ignore[arg-type]
    assert chunk.image.size == (1, 1)


def test_image_chunk_rejects_malformed_data_url() -> None:
    r"""Fail fast at validation, not later at decode time, on a malformed data URL."""
    with pytest.raises(ValidationError, match="Invalid base64 data URL"):
        ImageChunk(image="data:text/plain,hello")  # type: ignore[arg-type]


def test_image_chunk_model_dump_add_format_prefix_round_trips() -> None:
    r"""Serialize with the `data:image/png;base64,` prefix and validate it back."""
    chunk = ImageChunk(image=Image.new("RGB", (4, 4), "red"))
    dumped = chunk.model_dump(context={"add_format_prefix": True})
    assert dumped["image"].startswith("data:image/png;base64,")
    assert ImageChunk.model_validate(dumped).image.size == (4, 4)


@pytest.mark.parametrize(
    "subtype",
    [
        pytest.param("image/x-icon", id="x-icon"),
        pytest.param("image/svg+xml", id="svg-xml"),
        pytest.param("image/vnd.microsoft.icon", id="vnd-microsoft-icon"),
    ],
)
def test_image_chunk_from_openai_strips_data_url_with_non_word_subtype(subtype: str) -> None:
    r"""Strip the data URL prefix for RFC 6838 subtypes containing `-`, `+` or `.`."""
    chunk = ImageChunk.from_openai({"type": "image_url", "image_url": {"url": f"data:{subtype};base64,{_png_b64()}"}})
    assert chunk.image.size == (1, 1)


def test_image_chunk_from_openai_rejects_malformed_data_url() -> None:
    r"""Reject a malformed data URL in an OpenAI image chunk."""
    openai_chunk = {"type": "image_url", "image_url": {"url": "data:text/plain,hello"}}
    with pytest.raises(ValueError, match="Invalid base64 data URL"):
        ImageChunk.from_openai(openai_chunk)


def test_audio_chunk_to_openai_strips_data_url_with_non_word_subtype() -> None:
    r"""Strip the data URL prefix for an audio subtype containing `-`."""
    b64 = _wav_b64()
    chunk = AudioChunk(input_audio=f"data:audio/x-wav;base64,{b64}")

    result = chunk.to_openai()

    assert result["input_audio"] == {"format": "wav", "data": b64}


def test_audio_chunk_to_openai_strips_data_url_with_media_type_parameter() -> None:
    r"""Treat media-type parameters as part of the data URL header."""
    b64 = _wav_b64()
    chunk = AudioChunk(input_audio=f"data:audio/wav;charset=utf-8;base64,{b64}")

    result = chunk.to_openai()

    assert result["input_audio"] == {"format": "wav", "data": b64}


@pytest.mark.parametrize("representation", ["base64", "bytes"])
def test_audio_chunk_to_openai_reports_extensible_wav_as_wav(representation: str) -> None:
    buffer = io.BytesIO()
    sf.write(file=buffer, data=np.zeros(160, dtype=np.float32), samplerate=16_000, format="WAVEX", subtype="PCM_24")
    raw_audio = buffer.getvalue()
    b64 = base64.b64encode(raw_audio).decode("ascii")
    chunk = AudioChunk(input_audio=b64 if representation == "base64" else raw_audio)

    assert chunk.to_openai()["input_audio"] == {"data": b64, "format": "wav"}


def test_audio_chunk_to_openai_rejects_malformed_data_url() -> None:
    r"""Reject a malformed data URL when serializing to OpenAI."""
    chunk = AudioChunk(input_audio="data:text/plain,hello")
    with pytest.raises(ValueError, match="Invalid base64 data URL"):
        chunk.to_openai()


def test_audio_chunk_to_openai_rejects_invalid_base64() -> None:
    r"""Reject a payload that is not valid base64 when serializing to OpenAI."""
    chunk = AudioChunk(input_audio="aGVsbG8")  # bad padding
    with pytest.raises(ValueError, match="base64 decoding failed"):
        chunk.to_openai()
