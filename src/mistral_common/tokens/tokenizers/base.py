from abc import ABC, abstractmethod
from enum import StrEnum, auto
from pathlib import Path
from typing import Generic, NoReturn, TypeVar

import numpy as np
from pydantic import ConfigDict, Field

from mistral_common.base import MistralBase
from mistral_common.deprecation import warn_once
from mistral_common.protocol.fim.request import FIMRequest
from mistral_common.protocol.instruct.chunk import ContentChunk
from mistral_common.protocol.instruct.messages import SystemMessage, UserMessage
from mistral_common.protocol.instruct.request import InstructRequest, ModelSettings
from mistral_common.protocol.instruct.tool_calls import Tool
from mistral_common.protocol.speech.request import SpeechRequest
from mistral_common.protocol.transcription.request import TranscriptionRequest
from mistral_common.tokens.tokenizers.audio import Audio, AudioEncoder
from mistral_common.tokens.tokenizers.image import ImageEncoder
from mistral_common.tokens.tokenizers.model_settings_builder import ModelSettingsBuilder


class UserMessagePosition(StrEnum):
    r"""Where to encode available tools in the token stream.

    Attributes:
        first: Encode the available tools section before the message.
        last: Encode the available tools section after the message.
    """

    first = auto()
    last = auto()


class SpecialTokens(StrEnum):
    r"""Enum of special tokens used in the tokenizer.

    Attributes:
        unk: The unknown token.
        bos: The beginning of string token.
        eos: The end of string token.
        begin_inst: The beginning of instruction token.
        end_inst: The end of instruction token.
        begin_tools: The beginning of tools token.
        end_tools: The end of tools token.
        begin_tool_results: The beginning of tool results token.
        end_tool_results: The end of tool results token.
        tool_calls: The tool calls token.
        img: The image token.
        pad: The pad token.
        img_break: The image break token.
        img_end: The image end token.
        prefix: The prefix token for FIM.
        middle: The middle token for FIM.
        suffix: The suffix token for FIM.
        begin_system: The beginning of system prompt token.
        end_system: The end of system prompt token.
        begin_tool_content: The beginning of tool content token.
        args: The args token.
        call_id: The call id token.
        audio: The audio token.
        begin_audio: The beginning of audio token.
        transcribe: The transcribe token.
        begin_think: The beginning of think token.
        end_think: The end of think token.
        streaming_pad: The streaming pad token.
        streaming_word: The streaming word token.
        text_to_audio: The text to audio token.
        audio_to_text: The audio to text token.
        begin_model_settings: The beginning of model settings token.
        end_model_settings: The end of model settings token.

    Examples:
        >>> unk = SpecialTokens.unk
    """

    unk = "<unk>"
    bos = "<s>"
    eos = "</s>"
    begin_inst = "[INST]"
    end_inst = "[/INST]"
    begin_tools = "[AVAILABLE_TOOLS]"
    end_tools = "[/AVAILABLE_TOOLS]"
    begin_tool_results = "[TOOL_RESULTS]"
    end_tool_results = "[/TOOL_RESULTS]"
    tool_calls = "[TOOL_CALLS]"
    img = "[IMG]"
    pad = "<pad>"
    img_break = "[IMG_BREAK]"
    img_end = "[IMG_END]"
    prefix = "[PREFIX]"
    middle = "[MIDDLE]"
    suffix = "[SUFFIX]"
    begin_system = "[SYSTEM_PROMPT]"
    end_system = "[/SYSTEM_PROMPT]"
    begin_tool_content = "[TOOL_CONTENT]"
    args = "[ARGS]"
    call_id = "[CALL_ID]"
    audio = "[AUDIO]"
    begin_audio = "[BEGIN_AUDIO]"
    transcribe = "[TRANSCRIBE]"
    begin_think = "[THINK]"
    end_think = "[/THINK]"
    streaming_pad = "[STREAMING_PAD]"
    streaming_word = "[STREAMING_WORD]"
    text_to_audio = "[NEXT_AUDIO_TEXT]"
    audio_to_text = "[REPEAT_AUDIO_TEXT]"
    begin_model_settings = "[MODEL_SETTINGS]"
    end_model_settings = "[/MODEL_SETTINGS]"


# Plain-text thinking tags used by v11 reasoning models. They are NOT special
# tokens (no token id); they exist only so every consumer shares one definition.
PLAIN_BEGIN_THINK = "<think>"
PLAIN_END_THINK = "</think>"


class SpecialTokenPolicy(StrEnum):
    r"""What to do with special tokens when encoding/decoding.

    Attributes:
        IGNORE: Drop special tokens from the output.
        KEEP: Include special token strings in the output.
        RAISE: Raise an error if special tokens are found.
    """

    IGNORE = auto()
    KEEP = auto()
    RAISE = auto()

    @classmethod
    def validate(cls, policy: "SpecialTokenPolicy | str") -> "SpecialTokenPolicy":
        r"""Validate and coerce a special token policy to a `SpecialTokenPolicy`.

        Args:
            policy: The policy to validate, either a `SpecialTokenPolicy` or one
                of its string values ("ignore", "keep", "raise").

        Returns:
            The validated `SpecialTokenPolicy`.

        Raises:
            ValueError: If `policy` is not a valid special token policy.
        """
        try:
            return cls(policy)
        except ValueError as e:
            valid = ", ".join(repr(p.value) for p in cls)
            raise ValueError(f"Invalid `special_token_policy` {policy!r}. Expected one of: {valid}.") from e


class MediaEncodingPolicy(StrEnum):
    r"""How to encode multimodal (image and audio) content chunks.

    Attributes:
        TOKENIZED: Load, decode, and encode media into expanded multimodal tokens
            and populate `images`/`audios` on the returned `Tokenized` object.
        PLACEHOLDER: Skip all media I/O and decoding, emit a single `[IMG]` or
            `[AUDIO]` placeholder token per media chunk, and return empty
            `images` and `audios` lists. Each single placeholder replaces the
            full expanded media block produced under `TOKENIZED`: one `[IMG]`
            replaces the full `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` grid, and one
            `[AUDIO]` replaces `[BEGIN_AUDIO]` followed by `[AUDIO]` * N.
    """

    TOKENIZED = auto()
    PLACEHOLDER = auto()

    @classmethod
    def _missing_(cls, value: object) -> NoReturn:
        valid = ", ".join(repr(p.value) for p in cls)
        raise ValueError(f"Invalid {cls.__name__}. Expected one of: {valid}.")


class TokenizerVersion(StrEnum):
    r"""Enum of tokenizer versions, ordered and comparable.

    Allows distinguishing between tokenizer generations and maintaining
    backward compatibility. Instances compare by numeric version
    (e.g., `TokenizerVersion.v13 > TokenizerVersion.v7`).

    Attributes:
        v1: First version of the tokenizer.
        v2: Adds special control tokens [INST], [/INST].
        v3: Adds improved function calling.
        v7: Adds improved system prompt and function calling.
        v11: Adds improved function calling.
        v13: Removes call id tokenization and improves prompt caching.
        v15: Adds model settings support (e.g., reasoning effort).

    Examples:
        >>> version = TokenizerVersion.v1
        >>> TokenizerVersion.v15.supports_model_settings
        True
    """

    @property
    def version_num(self) -> int:
        r"""Numeric part of the version string.

        Returns:
            The integer version, e.g. 13 for `TokenizerVersion.v13`.
        """
        return int(self.value[1:])

    @property
    def has_tools(self) -> bool:
        r"""Whether tool calls are supported at all.

        Returns:
            True for v2 and later, False for v1.

        Examples:
            >>> TokenizerVersion.v1.has_tools
            False
            >>> TokenizerVersion.v2.has_tools
            True
        """
        return self >= TokenizerVersion.v2

    @property
    def uses_pre_v11_tool_format(self) -> bool:
        r"""Whether tool calls use the pre-v11 JSON-array format ([TOOL_CALLS][{...}]).

        Returns:
            True for v2 through v7 (tools supported, before v11's name[ARGS] format),
            False for v1 (no tools) and v11+.

        Examples:
            >>> TokenizerVersion.v1.uses_pre_v11_tool_format
            False
            >>> TokenizerVersion.v7.uses_pre_v11_tool_format
            True
            >>> TokenizerVersion.v11.uses_pre_v11_tool_format
            False
        """
        return self.has_tools and self < TokenizerVersion.v11

    @property
    def supports_model_settings(self) -> bool:
        r"""Whether this version supports model settings.

        Returns:
            True for v15 and later, False for earlier versions.
        """
        return self >= TokenizerVersion.v15

    @staticmethod
    def _other_version_num(other: "str | TokenizerVersion") -> int:
        if isinstance(other, str):
            other = TokenizerVersion(other)
        return other.version_num

    def __lt__(self, other: "str | TokenizerVersion") -> bool:
        return self.version_num < self._other_version_num(other)

    def __le__(self, other: "str | TokenizerVersion") -> bool:
        return self.version_num <= self._other_version_num(other)

    def __gt__(self, other: "str | TokenizerVersion") -> bool:
        return self.version_num > self._other_version_num(other)

    def __ge__(self, other: "str | TokenizerVersion") -> bool:
        return self.version_num >= self._other_version_num(other)

    v1 = auto()  # vocab_size = 32000
    v2 = auto()  # vocab_size = 32768 with special control tokens [INST], [\INST]
    v3 = auto()  # vocab_size = 32768 (spm) OR 131072 (tekken) with improved function calling
    v7 = auto()  # vocab_size = 32768 (spm) or 131072 (tekken) with improved system prompt and function calling
    v11 = auto()  # 131072 (tekken) with improved function calling
    v13 = auto()  # 131072 (tekken) with no call id and better prompt caching
    v15 = auto()  # 131072 (tekken) with model settings


class Tokenized(MistralBase):
    r"""A tokenized [`InstructRequest`][mistral_common.protocol.instruct.request.InstructRequest].

    Attributes:
        tokens: The token IDs of the encoded request.
        prefix_ids: The token IDs of the prefix section, set for FIM requests.
            `None` for non-FIM requests.
        images: Loaded images referenced by the tokens, as arrays ready for
            the model. Empty if the request has no images or was encoded with
            `MediaEncodingPolicy.PLACEHOLDER`.
        audios: Loaded audio referenced by the tokens, as processed Audio
            objects. Empty if the request has no audio or was encoded with
            `MediaEncodingPolicy.PLACEHOLDER`.
        media_encoding_policy: The [`MediaEncodingPolicy`][mistral_common.tokens.tokenizers.base.MediaEncodingPolicy]
            used when encoding the request. Under `MediaEncodingPolicy.PLACEHOLDER`,
            `images` and `audios` are intentionally empty; inspect this field
            (or count `[IMG]` / `[AUDIO]` markers in `tokens`) to distinguish
            placeholder outputs from text-only requests.

    Examples:
        >>> tokenized = Tokenized(
        ...     tokens=[1, 2, 3],
        ...     prefix_ids=[1],
        ...     images=[],
        ...     audios=[],
        ...     media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
        ... )
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    tokens: list[int]
    prefix_ids: list[int] | None = None
    images: list[np.ndarray] = Field(default_factory=list)
    audios: list[Audio] = Field(default_factory=list)
    media_encoding_policy: MediaEncodingPolicy


class Tokenizer(ABC):
    r"""Abstract text tokenizer interface.

    Defines the encode/decode and vocabulary introspection API shared by the
    tekken and sentencepiece implementations.
    """

    @property
    @abstractmethod
    def n_words(self) -> int:
        r"""Vocabulary size of the tokenizer."""

    @property
    @abstractmethod
    def special_ids(self) -> set[int]:
        r"""Ids of the special tokens."""

    @property
    @abstractmethod
    def num_special_tokens(self) -> int:
        r"""The number of special tokens of the tokenizer."""

    @property
    @abstractmethod
    def model_settings_builder(self) -> ModelSettingsBuilder | None:
        r"""The model settings builder, or `None` if unsupported by this version."""

    @abstractmethod
    def vocab(self) -> list[str]:
        r"""All tokens in the vocabulary as strings."""

    @abstractmethod
    def id_to_piece(self, token_id: int) -> str:
        r"""Convert a token id to the token str."""

    @property
    @abstractmethod
    def bos_id(self) -> int:
        r"""id of the Beginning of String token."""

    @property
    @abstractmethod
    def eos_id(self) -> int:
        r"""id of the End of String token."""

    @property
    @abstractmethod
    def pad_id(self) -> int:
        r"""id of the Pad token."""

    @property
    @abstractmethod
    def unk_id(self) -> int:
        r"""id of the Unk token."""

    @abstractmethod
    def encode(self, s: str, bos: bool, eos: bool) -> list[int]:
        r"""Convert a string to a list of token IDs.

        Args:
            s: The string to encode.
            bos: If `True`, prepend the beginning-of-sentence token ID.
            eos: If `True`, append the end-of-sentence token ID.

        Returns:
            The encoded token IDs.
        """

    @abstractmethod
    def decode(self, tokens: list[int], special_token_policy: SpecialTokenPolicy = SpecialTokenPolicy.IGNORE) -> str:
        r"""Decode the token ids to a string.

        Args:
            tokens: The token ids to decode.
            special_token_policy: The policy to use for special tokens.

        Returns:
            The decoded string.
        """

    @abstractmethod
    def get_special_token(self, s: str) -> int:
        r"""Get the id of a control token."""

    def get_control_token(self, s: str) -> int:
        r"""Get the token ID of a control token. Deprecated: use `get_special_token()` instead.

        Args:
            s: The string representation of the control token.

        Returns:
            The integer token ID for the control token.
        """
        warn_once(
            key="get_control_token",
            message="`get_control_token` is deprecated. Use `get_special_token` instead.",
            category=FutureWarning,
            stacklevel=3,
        )
        return self.get_special_token(s)

    @abstractmethod
    def is_special(self, token: int | np.integer | str) -> bool:
        r"""Check if token id or token str is a special token."""

    @property
    @abstractmethod
    def version(self) -> TokenizerVersion:
        r"""Get the version of the tokenizer."""

    def _to_string(self, tokens: list[int]) -> str:
        return self.decode(tokens, special_token_policy=SpecialTokenPolicy.KEEP)

    @property
    @abstractmethod
    def file_path(self) -> Path:
        r"""The file path of the tokenizer."""
        ...


InstructRequestType = TypeVar("InstructRequestType", bound=InstructRequest)
FIMRequestType = TypeVar("FIMRequestType", bound=FIMRequest)
TokenizedType = TypeVar("TokenizedType", bound=Tokenized)


class InstructTokenizer(Generic[InstructRequestType, FIMRequestType, TokenizedType]):
    r"""Base class for instruct tokenizers.

    Combines a text tokenizer with optional image and audio encoders, and
    defines the encode/decode API for instruct, transcription, speech, and
    FIM requests.

    Attributes:
        tokenizer: The text tokenizer to use.
        image_encoder: The image encoder to use, or `None` if image support is
            not configured.
        audio_encoder: The audio encoder to use, or `None` if audio support is
            not configured.
    """

    tokenizer: Tokenizer
    image_encoder: ImageEncoder | None
    audio_encoder: AudioEncoder | None

    @property
    def version(self) -> TokenizerVersion:
        r"""The version of the tokenizer.

        Returns:
            The TokenizerVersion of the underlying text tokenizer.
        """
        return self.tokenizer.version

    def __init__(
        self, tokenizer: Tokenizer, image_encoder: ImageEncoder | None, audio_encoder: AudioEncoder | None
    ) -> None:
        r"""Initialize the instruct tokenizer.

        Args:
            tokenizer: The text tokenizer to use.
            image_encoder: The image encoder to use, or `None` if image support
                is not configured for this tokenizer.
            audio_encoder: The audio encoder to use, or `None` if audio support
                is not configured for this tokenizer.
        """

    @abstractmethod
    def encode_instruct(
        self,
        request: InstructRequestType,
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> TokenizedType:
        r"""Encode an instruct request into a Tokenized object.

        Args:
            request: The instruct request to encode.
            media_encoding_policy: Policy controlling whether media chunks are
                decoded and expanded (`TOKENIZED`) or replaced by a single
                placeholder token without media I/O (`PLACEHOLDER`).

        Returns:
            The tokenized instruct request.
        """

    @abstractmethod
    def encode_transcription(self, request: TranscriptionRequest) -> TokenizedType:
        r"""
        Encodes an audio transcription request into a tokenized format.

        This method processes a transcription request containing audio data,
        encodes the user message, and returns the tokenized output.

        Args:
            request: The transcription request object containing
                the audio data to be encoded.

        Returns:
            Tokenized: The tokenized representation of the audio data, including processed audio and tokens
        """

    @abstractmethod
    def encode_speech_request(self, request: SpeechRequest) -> TokenizedType:
        r"""Encodes a speech synthesis request into a tokenized format.

        This method processes a speech request containing text input and
        optional reference audio or voice preset, and returns the tokenized output.

        Args:
            request: The speech request object containing the text and voice/audio data.

        Returns:
            Tokenized: The tokenized representation of the speech request.
        """

    @abstractmethod
    def decode(self, tokens: list[int], special_token_policy: SpecialTokenPolicy) -> str:
        r"""Decode the token IDs to a string.

        Args:
            tokens: The token IDs to decode.
            special_token_policy: The policy to use for special tokens
                (IGNORE, KEEP, or RAISE).

        Returns:
            The decoded string.
        """

    @abstractmethod
    def encode_fim(self, request: FIMRequestType) -> TokenizedType:
        r"""Encode a FIM request into a Tokenized object.

        Wraps the prompt and suffix with FIM markers ([PREFIX], [SUFFIX],
        [MIDDLE]) so the model completes the middle section.

        Args:
            request: The FIM request to encode.

        Returns:
            The tokenized FIM request.
        """

    @abstractmethod
    def encode_user_message(
        self,
        message: UserMessage,
        available_tools: list[Tool] | None,
        is_last: bool,
        is_first: bool,
        system_prompt: str | None = None,
        force_img_first: bool = False,
        settings: ModelSettings = ModelSettings.none(),
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> tuple[list[int], list[np.ndarray], list[Audio]]:
        r"""Encode a user message.

        Args:
            message: The user message to encode.
            available_tools: The tools available to the assistant, or `None`.
                Depending on the tokenizer version, wrapped in an
                [AVAILABLE_TOOLS] section.
            is_last: `True` if this is the last message of the conversation.
            is_first: `True` if this is the first message of the conversation.
            system_prompt: The system prompt, or `None`. Its placement depends on
                the tokenizer version.
            force_img_first: If `True`, image tokens are placed before text
                tokens within the message.
            settings: The model settings to encode into the token stream.
            media_encoding_policy: Policy controlling whether media chunks are
                decoded and expanded (`TOKENIZED`) or replaced by a single
                placeholder token without media I/O (`PLACEHOLDER`).

        Returns:
            A tuple of (tokens, images, audios): the encoded token IDs, the
            loaded images, and the loaded audio for this message.
        """
        ...

    @abstractmethod
    def encode_system_message(
        self,
        message: SystemMessage,
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> tuple[list[int], list[Audio]]:
        r"""Encode a system message.

        Args:
            message: The system message to encode.
            media_encoding_policy: Policy controlling whether media chunks are
                decoded and expanded (`TOKENIZED`) or replaced by a single
                placeholder token without media I/O (`PLACEHOLDER`).

        Returns:
            A tuple of (tokens, audios): the encoded token IDs and the loaded
            audio for this message.
        """
        ...

    @abstractmethod
    def encode_user_content(
        self,
        content: str | list[ContentChunk],
        is_last: bool,
        system_prompt: str | None = None,
        force_img_first: bool = False,
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> tuple[list[int], list[np.ndarray], list[Audio]]:
        r"""Encode user content.

        Args:
            content: The user content to encode. A plain string or a list of
                content chunks (text, image, audio).
            is_last: `True` if this is the last content of the conversation.
            system_prompt: The system prompt, or `None`. Its placement depends
                on the tokenizer version.
            force_img_first: If `True`, image tokens are placed before text
                tokens.
            media_encoding_policy: Policy controlling whether media chunks are
                decoded and expanded (`TOKENIZED`) or replaced by a single
                placeholder token without media I/O (`PLACEHOLDER`).

        Returns:
            A tuple of (tokens, images, audios): the encoded token IDs, the
            loaded images, and the loaded audio for this content.
        """
        ...

    @abstractmethod
    def _to_string(self, tokens: list[int]) -> str: ...
