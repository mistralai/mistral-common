import base64
import io
from collections.abc import Mapping
from enum import StrEnum, auto
from typing import TYPE_CHECKING, Annotated, Any, Literal
from urllib.parse import urlparse

from pydantic import ConfigDict, Field, PlainSerializer, field_validator, model_validator

from mistral_common.base import MistralBase
from mistral_common.exceptions import InvalidContentChunkException, InvalidRequestException
from mistral_common.image import SerializableImage
from mistral_common.imports import assert_soundfile_installed, is_soundfile_installed
from mistral_common.utils.data_url import maybe_strip_base64_data_url_prefix

if is_soundfile_installed():
    import soundfile as sf
if TYPE_CHECKING:
    from mistral_common.tokens.tokenizers.audio import Audio


def _normalize_audio_format(format: str) -> str:
    r"""Convert a soundfile format name to the name used outside of soundfile.

    Args:
        format: The major format name reported by soundfile (e.g. "WAV", "MP3").

    Returns:
        The lowercase format name, with "WAVEX" reported as "wav".
    """
    # libsndfile reports WAV files with a WAVE_FORMAT_EXTENSIBLE header as a separate "WAVEX" format,
    # which is neither a file extension nor a format name that OpenAI accepts.
    return "wav" if format == "WAVEX" else format.lower()


def _detect_audio_format(data: str | bytes) -> str:
    r"""Detect audio format from base64-encoded string or raw bytes.

    Uses soundfile to read only the file header, avoiding full audio decoding.

    Args:
        data: Base64-encoded audio string or raw audio bytes.

    Returns:
        The detected audio format as a lowercase string (e.g. "wav", "mp3").

    Raises:
        ValueError: If the input is a malformed data URL, is not valid base64,
            or the audio format cannot be detected.
    """
    assert_soundfile_installed()

    if isinstance(data, str):
        payload = maybe_strip_base64_data_url_prefix(data)
        try:
            audio_bytes = base64.b64decode(payload)
        except ValueError as e:
            raise ValueError("base64 decoding failed. Please check the input string is a valid base64.") from e
    else:
        audio_bytes = data

    try:
        info = sf.info(io.BytesIO(audio_bytes))
    except RuntimeError as e:
        raise ValueError("Failed to detect audio format. Verify that the given file is valid wav or mp3.") from e
    return _normalize_audio_format(format=info.format)


def _serialize_audio_to_base64(audio: str | bytes) -> str:
    r"""Serialize audio data to a base64-encoded string.

    Args:
        audio: The audio data as a base64-encoded string or raw bytes.

    Returns:
        The base64-encoded bytes, or the input unchanged if it is already a string.
    """
    return base64.b64encode(audio).decode("ascii") if isinstance(audio, bytes) else audio


# Pydantic's `ser_json_bytes="base64"` uses the URL-safe alphabet, which our base64 decoding does not support.
SerializableAudio = Annotated[
    str | bytes,
    PlainSerializer(func=_serialize_audio_to_base64, when_used="json"),
    "Base64 string or raw bytes audio that supports JSON serialization to a base64 string.",
]


class ChunkTypes(StrEnum):
    r"""Enum of the types of content chunks that can be sent to the model.

    Attributes:
        text: A plain text chunk.
        image: An image provided as raw data (PIL image, base64, URL or path).
        image_url: An image referenced by URL or base64 data URL.
        input_audio: Audio provided inline as base64 or raw bytes.
        audio_url: Audio referenced by URL, file URI or base64.
        thinking: A reasoning/thinking chunk from the assistant.

    Examples:
        >>> from mistral_common.protocol.instruct.chunk import ChunkTypes
        >>> chunk_type = ChunkTypes.text
    """

    text = auto()
    image = auto()
    image_url = auto()
    input_audio = auto()
    audio_url = auto()
    thinking = auto()


class BaseContentChunk(MistralBase):
    r"""Base class for all content chunks.

    Content chunks represent a piece of multimodal content (text, image, audio,
    thinking) inside a message. A message's content can be a string or a list
    of these chunks.

    Attributes:
        type: The chunk type, used as the pydantic discriminator.
    """

    type: Literal[
        ChunkTypes.text,
        ChunkTypes.image,
        ChunkTypes.image_url,
        ChunkTypes.input_audio,
        ChunkTypes.audio_url,
        ChunkTypes.thinking,
    ]

    def to_openai(self) -> dict[str, Any]:
        r"""Convert this chunk to the OpenAI format.

        Must be implemented by concrete subclasses.

        Returns:
            Dictionary matching OpenAI's content chunk schema.

        Raises:
            NotImplementedError: Always, as this is an abstract method.
        """
        raise NotImplementedError(f"to_openai method not implemented for {type(self).__name__}")

    @classmethod
    def from_openai(cls, openai_chunk: dict[str, Any]) -> "BaseContentChunk":
        r"""Create a chunk instance from OpenAI format.

        Must be implemented by concrete subclasses.

        Args:
            openai_chunk: Dictionary matching OpenAI's content chunk schema.

        Returns:
            Chunk instance of the appropriate subclass.

        Raises:
            NotImplementedError: Always, as this is an abstract method.
        """
        raise NotImplementedError(f"from_openai method not implemented for {cls.__name__}")


class ImageChunk(BaseContentChunk):
    r"""Image content provided as raw data.

    The image is processed (resized, serialized) at tokenization time by the
    image encoder.

    Attributes:
        image: The image to send to the model. Accepts a PIL image, raw
            encoded image bytes, or a base64-encoded string (optionally with a
            data:...;base64, prefix). Use `ImageURLChunk` for http(s) and file
            URLs.

    Examples:
        >>> from PIL import Image
        >>> image_chunk = ImageChunk(image=Image.new('RGB', (200, 200), color='blue'))
    """

    type: Literal[ChunkTypes.image] = ChunkTypes.image
    image: SerializableImage
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def to_openai(self) -> dict[str, Any]:
        r"""Convert this chunk to the OpenAI `image_url` format.

        Returns:
            Dictionary with "type" set to `image_url` and the image as a
            base64 data URL under `image_url` -> "url".
        """
        base64_image = self.model_dump(include={"image"}, context={"add_format_prefix": True})["image"]
        return {"type": "image_url", "image_url": {"url": base64_image}}

    @classmethod
    def from_openai(cls, openai_chunk: dict[str, Any]) -> "ImageChunk":
        r"""Create an ImageChunk from an OpenAI `image_url` chunk.

        Args:
            openai_chunk: Dictionary with "type" set to `image_url` and an
                `image_url` -> "url" entry holding a base64 data URL. Use
                `ImageURLChunk.from_openai` for http(s) and file URLs.

        Returns:
            An ImageChunk with the base64 prefix stripped if present.

        Raises:
            InvalidContentChunkException: If the chunk is not a mapping, the chunk
                type is not `image_url`, the `image_url` entry is malformed, or the
                nested URL is not a string.
            ValueError: If the URL is a malformed data URL.
        """
        chunk = _ensure_chunk_mapping(openai_chunk=openai_chunk)
        if chunk.get("type") != "image_url":
            raise InvalidContentChunkException("Expected chunk type 'image_url'.")

        image_url_dict = chunk.get("image_url")
        if not isinstance(image_url_dict, Mapping) or "url" not in image_url_dict:
            raise InvalidContentChunkException("image_url must be a mapping containing a 'url' key.")

        raw_url = image_url_dict["url"]
        if not isinstance(raw_url, str):
            raise InvalidContentChunkException(f"image_url 'url' must be a string, got {type(raw_url).__name__}.")

        url = maybe_strip_base64_data_url_prefix(s=raw_url)

        return cls.model_validate({"image": url})


class ImageURL(MistralBase):
    r"""Image URL with optional detail level.

    Attributes:
        url: The URL of the image, or a base64-encoded image (optionally with
            a data:...;base64, prefix).
        detail: Optional detail level hint for image processing (e.g., "high",
            "low", "auto"). If `None`, the default is used.

    Examples:
       >>> image_url = ImageURL(url="https://example.com/image.png")
    """

    url: str
    detail: str | None = None


class ImageURLChunk(BaseContentChunk):
    r"""Image content referenced by URL or base64 data URL.

    Unlike ImageChunk, the image is not loaded at request construction time;
    the URL is resolved at tokenization time.

    Attributes:
        image_url: The image reference. Either an ImageURL instance (allowing a
            detail hint) or a plain URL/base64 string.

    Examples:
        >>> image_url_chunk = ImageURLChunk(image_url="data:image/png;base64,iVBORw0")
    """

    type: Literal[ChunkTypes.image_url] = ChunkTypes.image_url
    image_url: ImageURL | str

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def get_url(self) -> str:
        r"""Return the underlying image URL string.

        Returns:
            The URL regardless of whether `image_url` is an ImageURL or a plain string.
        """
        if isinstance(self.image_url, ImageURL):
            return self.image_url.url
        return self.image_url

    def to_openai(self) -> dict[str, Any]:
        r"""Convert this chunk to the OpenAI format.

        Returns:
            Dictionary with "type" set to `image_url` and the URL (plus
            optional "detail") under `image_url`.
        """
        image_url_dict = {"url": self.get_url()}
        if isinstance(self.image_url, ImageURL) and self.image_url.detail is not None:
            image_url_dict["detail"] = self.image_url.detail

        out_dict: dict[str, Any] = {
            "type": "image_url",
            "image_url": image_url_dict,
        }
        return out_dict

    @classmethod
    def from_openai(cls, openai_chunk: dict[str, Any]) -> "ImageURLChunk":
        r"""Create an ImageURLChunk from an OpenAI chunk.

        Args:
            openai_chunk: Dictionary with an `image_url` entry (dict or string).

        Returns:
            An ImageURLChunk with the `image_url` parsed from the OpenAI format.

        Raises:
            InvalidContentChunkException: If the chunk is not a mapping or the `image_url` key is missing.
        """
        chunk = _ensure_chunk_mapping(openai_chunk=openai_chunk)
        if "image_url" not in chunk:
            raise InvalidContentChunkException("image_url must be provided for image_url chunks.")
        return cls.model_validate({"image_url": chunk["image_url"]}, extra="ignore")


class AudioURL(MistralBase):
    r"""Audio URL reference.

    Attributes:
        url: The URL of the audio file.
    """

    url: str


class AudioURLType(StrEnum):
    r"""Enum for the kinds of audio URL references.

    Attributes:
        url: An http(s) URL.
        base64: A base64-encoded audio string. May be prefixed with
            `data:audio/<format>;base64,`.
        file_uri: A file URI (e.g., `file:///path/to/file`).
    """

    url = auto()
    base64 = auto()
    file_uri = auto()


class AudioURLChunk(BaseContentChunk):
    r"""Audio content referenced by URL, file URI or base64.

    The URL kind is resolved lazily by `get_url_type`; the audio itself is
    loaded at tokenization time.

    Attributes:
        audio_url: The audio reference. Either an AudioURL instance or a
            plain string (URL, file URI, or base64).

    Examples:
        >>> audio_url_chunk = AudioURLChunk(audio_url="https://example.com/audio.mp3")
    """

    type: Literal[ChunkTypes.audio_url] = ChunkTypes.audio_url
    audio_url: str | AudioURL

    @property
    def url(self) -> str:
        r"""The audio URL string.

        Returns:
            The URL regardless of whether `audio_url` is an `AudioURL` or a plain string.
        """
        if isinstance(self.audio_url, AudioURL):
            return self.audio_url.url
        return self.audio_url

    def get_url_type(self) -> AudioURLType:
        r"""Detect the kind of the referenced audio URL.

        Note:
            URLs should be either:
            - a valid URL (http:// or https://)
            - a valid file URI (e.g. file:///path/to/file)
            - a base64 encoded audio. It is assumed to be base64 encoded if it is not a valid URL or file URI.

        Returns:
            The detected AudioURLType for this chunk's URL.

        Raises:
            InvalidRequestException: If the URL uses an unsupported scheme.
        """
        url_scheme = urlparse(self.url).scheme
        if url_scheme in {"http", "https"}:
            return AudioURLType.url
        elif url_scheme == "data":
            return AudioURLType.base64
        elif url_scheme == "file":
            return AudioURLType.file_uri

        if url_scheme:
            raise InvalidRequestException("Unsupported audio URL scheme: expected http, https, file, or data.")

        return AudioURLType.base64

    def to_openai(self) -> dict[str, Any]:
        r"""Converts the chunk to the OpenAI format."""
        if isinstance(self.audio_url, AudioURL):
            return self.model_dump()
        else:
            return {"type": self.type, "audio_url": {"url": self.audio_url}}

    @classmethod
    def from_openai(cls, openai_chunk: dict[str, Any]) -> "AudioURLChunk":
        r"""Converts the OpenAI chunk to the Mistral format."""
        return cls.model_validate(openai_chunk, extra="ignore")


class AudioChunk(BaseContentChunk):
    r"""Audio content provided inline as base64 or raw bytes.

    Attributes:
        input_audio: The audio data as a base64-encoded string (optionally
            with a data:audio/<format>;base64, prefix) or raw bytes. The format
            is detected at serialization time.

    Examples:
        >>> audio_chunk = AudioChunk(input_audio="base64_encoded_audio_data")
    """

    type: Literal[ChunkTypes.input_audio] = ChunkTypes.input_audio
    input_audio: SerializableAudio

    @model_validator(mode="before")
    @classmethod
    def _flatten_audio_dict(cls, values: dict[str, Any]) -> dict[str, Any]:
        r"""Extract audio data from a nested dict.

        Handles the OpenAI format where `input_audio` is a dict with a
        `data` key (e.g. `{"data": "...", "format": "wav"}`), flattening it
        to a plain `str | bytes` value.

        Returns:
            The values with a flattened `input_audio` key, or the input unchanged
            if there is nothing to flatten.
        """
        if not isinstance(values, dict):
            return values
        raw = values.get("input_audio")
        if isinstance(raw, dict) and "data" in raw:
            return {**values, "input_audio": raw["data"]}
        return values

    @field_validator("input_audio")
    @classmethod
    def should_not_be_empty(cls, v: str | bytes) -> str | bytes:
        r"""Validate that the audio data is not empty."""
        if isinstance(v, str) and not v.strip():
            raise ValueError("`input_audio` should not be empty.")
        if isinstance(v, bytes) and not v:
            raise ValueError("`input_audio` should not be empty.")
        return v

    @classmethod
    def from_audio(cls, audio: "Audio") -> "AudioChunk":
        r"""Create an AudioChunk instance from an Audio object.

        Args:
            audio: An Audio object containing audio data.

        Returns:
            An AudioChunk instance initialized with the audio data.
        """
        return cls(input_audio=audio.to_base64(audio.format, False))

    def to_openai(self) -> dict[str, Any]:
        r"""Convert the chunk to the OpenAI format.

        Returns:
            A dictionary representing the audio chunk in the OpenAI format.
        """
        if isinstance(self.input_audio, bytes):
            content = base64.b64encode(self.input_audio).decode("utf-8")
        else:
            content = maybe_strip_base64_data_url_prefix(self.input_audio)
        fmt = _detect_audio_format(self.input_audio)
        return {
            "type": self.type,
            "input_audio": {
                "data": content,
                "format": fmt,
            },
        }

    @classmethod
    def from_openai(cls, openai_chunk: dict[str, Any]) -> "AudioChunk":
        r"""Convert the OpenAI chunk to the Mistral format.

        Args:
            openai_chunk: A dictionary representing the audio chunk in the OpenAI format.

        Returns:
            An AudioChunk instance initialized with the data from the OpenAI chunk.
        """
        return cls.model_validate(openai_chunk, extra="ignore")


class TextChunk(BaseContentChunk):
    r"""Text chunk.

    Attributes:
      text: The text to be sent to the model.

    Examples:
        >>> text_chunk = TextChunk(text="Hello, how can I help you?")
    """

    type: Literal[ChunkTypes.text] = ChunkTypes.text
    text: str

    def to_openai(self) -> dict[str, Any]:
        r"""Converts the chunk to the OpenAI format."""
        return self.model_dump()

    @classmethod
    def from_openai(cls, openai_chunk: dict[str, Any]) -> "TextChunk":
        r"""Converts the OpenAI chunk to the Mistral format."""
        return cls.model_validate(openai_chunk, extra="ignore")


class ThinkChunk(BaseContentChunk):
    r"""Reasoning/thinking content from the assistant.

    ThinkChunks represent chain-of-thought text the model produces before the
    final answer. In AssistantMessage content they must appear before any
    other chunk.

    Attributes:
        thinking: The thinking text content.
    """

    type: Literal[ChunkTypes.thinking] = ChunkTypes.thinking
    thinking: str

    def to_openai(self) -> dict[str, Any]:
        r"""Converts the chunk to the OpenAI format."""
        return self.model_dump()

    @classmethod
    def from_openai(cls, openai_chunk: dict[str, Any]) -> "ThinkChunk":
        r"""Converts the OpenAI chunk to the Mistral format."""
        return cls.model_validate(openai_chunk, extra="ignore")


ContentChunk = Annotated[
    TextChunk | ImageChunk | ImageURLChunk | AudioChunk | AudioURLChunk | ThinkChunk, Field(discriminator="type")
]


def _ensure_chunk_mapping(openai_chunk: object) -> Mapping[str, Any]:
    r"""Verify that an OpenAI chunk payload is a mapping.

    Args:
        openai_chunk: Raw input passed to a chunk parser.

    Returns:
        The input verified to be a mapping.

    Raises:
        InvalidContentChunkException: If `openai_chunk` is not a `Mapping`.
    """
    if not isinstance(openai_chunk, Mapping):
        raise InvalidContentChunkException(f"Content chunk must be a mapping, got {type(openai_chunk).__name__}.")
    return openai_chunk


def _convert_openai_content_chunks(openai_content_chunks: dict[str, Any]) -> ContentChunk:
    r"""Convert an OpenAI content chunk dict to the matching ContentChunk subclass.

    Args:
        openai_content_chunks: Dictionary with a "type" key matching a
            ChunkTypes value.

    Returns:
        The ContentChunk instance corresponding to the OpenAI chunk type.

    Raises:
        InvalidContentChunkException: If the chunk is not a mapping, has no
            "type" field, or has an unknown type.
    """
    chunk = _ensure_chunk_mapping(openai_chunk=openai_content_chunks)
    content_type_str = chunk.get("type")

    if content_type_str is None:
        raise InvalidContentChunkException("Content chunk must have a type field.")

    try:
        content_type = ChunkTypes(content_type_str)
    except ValueError:
        raise InvalidContentChunkException(
            f"Unknown content chunk type. Expected one of: {', '.join(ChunkTypes)}."
        ) from None

    if content_type == ChunkTypes.text:
        return TextChunk.from_openai(openai_content_chunks)
    elif content_type == ChunkTypes.image_url:
        return ImageURLChunk.from_openai(openai_content_chunks)
    elif content_type == ChunkTypes.image:
        # {"type": "image"} is not an OpenAI content part. It is accepted only so that
        # mistral-common's own `ImageChunk.model_dump()` output can be loaded back.
        return ImageChunk.model_validate(openai_content_chunks, extra="ignore")
    elif content_type == ChunkTypes.input_audio:
        return AudioChunk.from_openai(openai_content_chunks)
    elif content_type == ChunkTypes.audio_url:
        return AudioURLChunk.from_openai(openai_content_chunks)
    elif content_type == ChunkTypes.thinking:
        return ThinkChunk.from_openai(openai_content_chunks)
    else:
        raise InvalidContentChunkException(f"Unknown content chunk type. Expected one of: {', '.join(ChunkTypes)}.")
