import json
from abc import abstractmethod
from typing import Any, Generic, Sequence, assert_never, overload

import numpy as np

from mistral_common.exceptions import (
    InvalidMessageStructureException,
    InvalidRequestException,
    TokenizerException,
    UnsupportedTokenizerFeatureException,
)
from mistral_common.protocol.fim.request import FIMRequest
from mistral_common.protocol.instruct.chunk import (
    AudioChunk,
    AudioURLChunk,
    ContentChunk,
    ImageChunk,
    ImageURLChunk,
    TextChunk,
    ThinkChunk,
)
from mistral_common.protocol.instruct.messages import (
    UATS,
    AssistantMessage,
    ChatMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.request import InstructRequest, ModelSettings
from mistral_common.protocol.instruct.tool_calls import Tool, ToolCall
from mistral_common.protocol.speech.request import SpeechRequest
from mistral_common.protocol.transcription.request import StreamingMode, TranscriptionRequest
from mistral_common.tokens.tokenizers.audio import Audio, AudioEncoder, TranscriptionFormat
from mistral_common.tokens.tokenizers.base import (
    FIMRequestType,
    InstructRequestType,
    InstructTokenizer,
    MediaEncodingPolicy,
    SpecialTokenPolicy,
    SpecialTokens,
    Tokenized,
    TokenizedType,
    Tokenizer,
    UserMessagePosition,
)
from mistral_common.tokens.tokenizers.image import ImageEncoder
from mistral_common.tokens.tokenizers.tekken import Tekkenizer


class InstructTokenizerBase(InstructTokenizer, Generic[InstructRequestType, FIMRequestType, TokenizedType]):
    r"""Base instruct tokenizer implementing version-independent encoding.

    Concrete versioned tokenizers (V1, V2, ...) inherit from this class and
    implement the version-specific message encodings.
    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        image_encoder: ImageEncoder | None = None,
        audio_encoder: AudioEncoder | None = None,
    ):
        r"""Initialize the instruct tokenizer.

        Args:
            tokenizer: The text tokenizer to use.
            image_encoder: The image encoder to use, or `None` if image support is
                not configured.
            audio_encoder: The audio encoder to use, or `None` if audio support is
                not configured.
        """
        self.tokenizer = tokenizer
        self.image_encoder = image_encoder
        self.audio_encoder = audio_encoder
        super().__init__(tokenizer, image_encoder, audio_encoder)

    @property
    def mm_encoder(self) -> ImageEncoder | None:
        r"""Deprecated alias for `image_encoder`.

        Returns:
            The image encoder, or `None` if image support is not configured.
        """
        # this function is deprecated, use image_encoder instead
        # TODO(Patrick) - throw a deprecation warning once
        # changes applied to vllm and transformers
        return self.image_encoder

    def start(self) -> list[int]:
        r"""Return the start tokens of every encoded request.

        Returns:
            The token IDs prepended to every encoded conversation (the BOS token).
        """
        return [self.tokenizer.bos_id]

    @staticmethod
    def find_first_last_user(request: InstructRequest) -> tuple[int, int]:
        r"""Find the first and last user message in the request.

        Args:
            request: The request to search for user messages.

        Returns:
            A tuple of (`first_user_idx`, `last_user_idx`), the message indexes of
            the first and last UserMessage. Both are -1 if the request has no
            user messages.
        """
        last_user_idx = -1
        first_user_idx = -1
        for i, msg in list(enumerate(request.messages)):
            if isinstance(msg, UserMessage):
                if first_user_idx == -1:
                    first_user_idx = i
                last_user_idx = i
        return first_user_idx, last_user_idx

    @abstractmethod
    def encode_tool_message(
        self,
        message: ToolMessage,
        is_before_last_user_message: bool,
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> tuple[list[int], list[np.ndarray], list[Audio]]:
        r"""Encode a tool message.

        Args:
            message: The tool message to encode.
            is_before_last_user_message: `True` if this message comes before the
                last user message of the conversation.
            media_encoding_policy: Policy controlling whether media chunks are
                decoded and expanded (`TOKENIZED`) or replaced by a single
                placeholder token without media I/O (`PLACEHOLDER`).

        Returns:
            A tuple of (tokens, images, audios): the encoded token IDs, images,
            and audio for this message.

        Raises:
            NotImplementedError: The tool message is not implemented for the base tokenizer.
        """
        raise NotImplementedError("Tool message not implemented")

    @abstractmethod
    def encode_assistant_message(self, message: AssistantMessage, is_before_last_user_message: bool) -> list[int]:
        r"""Encode an assistant message.

        Args:
            message: The assistant message to encode.
            is_before_last_user_message: `True` if this message comes before the
                last user message of the conversation.

        Returns:
            The encoded token IDs for this message.

        Raises:
            NotImplementedError: The assistant message is not implemented for the base tokenizer.
        """
        raise NotImplementedError("Assistant message not implemented")

    @abstractmethod
    def encode_think(self, chunk: ThinkChunk) -> list[int]:
        r"""Encode a think chunk.

        Args:
            chunk: The think chunk to encode.

        Returns:
            The encoded token IDs for this chunk.

        Raises:
            NotImplementedError: The think chunk is not implemented for the base tokenizer.
        """
        raise NotImplementedError("Think chunk not implemented")

    def _truncate_for_max_tokens(
        self,
        tokenized: list[list[int] | None],
        messages: list[ChatMessage],
        max_tokens: int,
        last_user_message_index: int,
    ) -> None:
        # Tokenizer ⩽ V3 does not support truncation
        return

    @classmethod
    def validate_messages(cls, messages: list[UATS]) -> None:
        r"""Validate messages before tokenization.

        No-op for this tokenizer version; message validation starts at v7.

        Args:
            messages: The messages that were validated.
        """
        # We start validating messages for v7
        return

    def encode_instruct(
        self,
        request: InstructRequest[ChatMessage, Tool],
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> Tokenized:
        r"""Encode an instruct request.

        Walks the message list, encoding each message with its version-specific
        encoder, and aggregates the resulting tokens, images, and audio into a
        single Tokenized object. Applies truncation when the deprecated
        `request.truncate_at_max_tokens` is set.

        Args:
            request: The request to encode.
            media_encoding_policy: Policy controlling whether media chunks are
                decoded and expanded (`TOKENIZED`) or replaced by a single
                placeholder token without media I/O (`PLACEHOLDER`).

        Returns:
            The tokenized request, with all images and audio collected across
            the messages.

        Raises:
            ValueError: If `media_encoding_policy` is not a valid
                [`MediaEncodingPolicy`][mistral_common.tokens.tokenizers.base.MediaEncodingPolicy].
            TokenizerException: If a message has an unknown type.
        """
        media_encoding_policy = MediaEncodingPolicy(media_encoding_policy)

        # init at bos
        images: list[np.ndarray] = []
        audios: list[Audio] = []
        prefix_ids: list[int] | None = None
        tokens_list: list[list[int] | None] = []

        # validate messages
        self.validate_messages(request.messages)

        # find last user message
        first_user_idx, last_user_idx = self.find_first_last_user(request)
        for msg_idx, msg in enumerate(request.messages):
            if isinstance(msg, UserMessage):
                new_tokens, new_images, new_audios = self.encode_user_message(
                    message=msg,
                    available_tools=request.available_tools,
                    is_last=msg_idx == last_user_idx,
                    is_first=msg_idx == first_user_idx,
                    system_prompt=request.system_prompt,
                    force_img_first=True,  # img is always first when providing text/img chunk pair
                    settings=request.settings,
                    media_encoding_policy=media_encoding_policy,
                )
                images.extend(new_images)
                audios.extend(new_audios)
            elif isinstance(msg, ToolMessage):
                new_tokens, new_images, new_audios = self.encode_tool_message(
                    message=msg,
                    is_before_last_user_message=msg_idx < last_user_idx,
                    media_encoding_policy=media_encoding_policy,
                )
                images.extend(new_images)
                audios.extend(new_audios)
            elif isinstance(msg, AssistantMessage):
                new_tokens = self.encode_assistant_message(
                    message=msg, is_before_last_user_message=msg_idx < last_user_idx
                )
                if msg.prefix:
                    assert msg_idx == len(request.messages) - 1
                    prefix_ids = new_tokens
            elif isinstance(msg, SystemMessage):
                new_tokens, new_audios = self.encode_system_message(
                    message=msg,
                    media_encoding_policy=media_encoding_policy,
                )
                audios.extend(new_audios)
            else:
                raise TokenizerException(f"Unknown message type {type(msg)}")

            tokens_list.append(new_tokens)

        if request.truncate_at_max_tokens is not None:
            self._truncate_for_max_tokens(
                tokens_list,
                request.messages,
                request.truncate_at_max_tokens,
                last_user_idx,
            )
        tokens = self.start()

        for tok in tokens_list:
            if tok is not None:
                tokens.extend(tok)

        tokenized = Tokenized(
            tokens=tokens,
            prefix_ids=prefix_ids,
            images=images,
            audios=audios,
            media_encoding_policy=media_encoding_policy,
        )
        return tokenized

    def decode(self, tokens: list[int], special_token_policy: SpecialTokenPolicy = SpecialTokenPolicy.IGNORE) -> str:
        r"""Decode tokens to a string.

        Args:
            tokens: The token IDs to decode.
            special_token_policy: The policy to use for special tokens
                (IGNORE, KEEP, or RAISE).

        Returns:
            The decoded string.
        """
        return self.tokenizer.decode(tokens, special_token_policy=special_token_policy)

    def _to_string(self, tokens: list[int]) -> str:
        return self.tokenizer._to_string(tokens)


class InstructTokenizerV1(InstructTokenizerBase, Generic[InstructRequestType, FIMRequestType, TokenizedType]):
    r"""Instruct tokenizer V1.

    Basic message encoding wrapping content in [INST]/[/INST] markers. Does not
    support tools, images, audio, FIM, or system messages as separate messages
    (the system prompt is merged into the first user message).
    """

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
            message: The message to encode.
            available_tools: Not used.
            is_last: Not used.
            is_first: Whether the message is the first one.
            system_prompt: The system prompt.
            force_img_first: Not used.
            settings: Not used.
            media_encoding_policy: Policy controlling whether media chunks are
                decoded and expanded (`TOKENIZED`) or replaced by a single
                placeholder token without media I/O (`PLACEHOLDER`).

        Returns:
            The encoded tokens and empty list.
        """
        assert isinstance(message.content, str), "Message content must be normalized"
        assert self.image_encoder is None, "InstructTokenizerV1 cannot encode images"

        content = ""
        if is_first and system_prompt:
            content = system_prompt + "\n\n" + message.content
        else:
            content = message.content

        message_txt = f"[INST] {content} [/INST]"
        curr_tokens, image, audio = self.encode_user_content(
            content=message_txt,
            is_last=False,
            system_prompt=None,
            media_encoding_policy=media_encoding_policy,
        )
        return curr_tokens, image, audio

    def encode_system_message(
        self,
        message: SystemMessage,
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> tuple[list[int], list[Audio]]:
        r"""Encode a system message.

        Raises:
            NotImplementedError: Always; system messages are not supported by this version.
        """
        raise NotImplementedError(f"System message encoding not implemented for {self.__class__.__name__}")

    def encode_user_content(
        self,
        content: str | list[ContentChunk],
        is_last: bool,
        system_prompt: str | None = None,
        force_img_first: bool = False,
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> tuple[list[int], list[np.ndarray], list[Audio]]:
        r"""Encode a user content.

        Args:
            content: The content to encode.
            is_last: Whether the message is the last one.
            system_prompt: The system prompt.
            force_img_first: Not used.
            media_encoding_policy: Not used; V1 only encodes plain text.

        Returns:
            The encoded tokens and empty list.
        """
        assert isinstance(content, str)

        if is_last and system_prompt:
            content = system_prompt + "\n\n" + content

        tokens = self.tokenizer.encode(content, bos=False, eos=False)
        return tokens, [], []

    def encode_tool_message(
        self,
        message: ToolMessage,
        is_before_last_user_message: bool,
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> tuple[list[int], list[np.ndarray], list[Audio]]:
        r"""Encode a tool message.

        Raises:
            TokenizerException: The tool message is not implemented for this version.
        """
        raise TokenizerException("Tools not implemented for tokenizer V1")

    def encode_assistant_message(self, message: AssistantMessage, is_before_last_user_message: bool) -> list[int]:
        r"""Encode an assistant message.

        Args:
            message: The message to encode.
            is_before_last_user_message: Not used.
        Returns:
            The encoded tokens.
        """
        assert isinstance(message, AssistantMessage), f"Expected AssistantMessage, got {type(message).__name__}."
        if message.tool_calls is not None and len(message.tool_calls) > 0:
            raise TokenizerException("Tools not implemented for tokenizer V1")
        elif message.content:
            assert isinstance(message.content, str), "Message content must be a string for tokenizer < V13"
            curr_tokens = self.tokenizer.encode(message.content, bos=False, eos=False)
        else:
            raise TokenizerException("Invalid assistant message: must have non-empty content.")
        if not message.prefix:
            curr_tokens.append(self.tokenizer.eos_id)
        return curr_tokens

    def encode_think(self, chunk: ThinkChunk) -> list[int]:
        r"""Encode a think chunk.

        Raises:
            TokenizerException: The think chunk is not implemented for this version.
        """
        raise TokenizerException("Think not implemented for tokenizer < V13.")

    def encode_fim(self, request: FIMRequest) -> Tokenized:
        r"""Encode a FIM request.

        Raises:
           TokenizerException: The FIM request is not implemented for this version.
        """
        raise TokenizerException(f"FIM not available for {self.tokenizer.version}")

    def encode_transcription(self, request: TranscriptionRequest) -> Tokenized:
        r"""Encode a transcription request.

        Raises:
            TokenizerException: Always; transcription is not supported by this version.
        """
        raise TokenizerException(f"Transcription not available for {self.tokenizer.version}")

    def encode_speech_request(self, request: SpeechRequest) -> Tokenized:
        r"""Encode a speech synthesis request.

        Raises:
            TokenizerException: Always; speech requests are not supported by this version.
        """
        raise TokenizerException(f"Speech request not available for tokenizer {self.tokenizer.version.value}")


class InstructTokenizerV2(InstructTokenizerV1, Generic[InstructRequestType, FIMRequestType, TokenizedType]):
    r"""Instruct tokenizer V2.

    Adds support for images, tools, and FIM requests on top of V1. Tool
    definitions are encoded in the last user message.
    """

    _message_position_to_encode_tools_settings = UserMessagePosition.last

    def encode_instruct(
        self,
        request: InstructRequest[ChatMessage, Tool],
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> Tokenized:
        r"""Encode a request after validating tool-result limitations.

        Args:
            request: The instruct request to encode.
            media_encoding_policy: Policy controlling whether media chunks are
                decoded and expanded (`TOKENIZED`) or replaced by a single
                placeholder token without media I/O (`PLACEHOLDER`).

        Returns:
            The tokenized request.

        Raises:
            UnsupportedTokenizerFeatureException: If an assistant turn has
                multiple tool results.
        """
        self._validate_tool_results(request=request)
        return super().encode_instruct(request=request, media_encoding_policy=media_encoding_policy)

    def _validate_tool_results(self, request: InstructRequest[ChatMessage, Tool]) -> None:
        r"""Reject multiple tool results for a single encoded v2 assistant turn.

        Args:
            request: The normalized request to encode.

        Raises:
            UnsupportedTokenizerFeatureException: If a v2 assistant turn in the
                encoded suffix has more than one tool result.
        """
        _, last_user_idx = self.find_first_last_user(request=request)
        has_tool_call_turn = False
        result_count = 0
        for message_idx, message in enumerate(request.messages):
            if message_idx < last_user_idx:
                continue
            if isinstance(message, AssistantMessage):
                has_tool_call_turn = bool(message.tool_calls)
                result_count = 0
            elif isinstance(message, ToolMessage):
                if has_tool_call_turn:
                    result_count += 1
                    if result_count > 1:
                        raise UnsupportedTokenizerFeatureException(
                            "Tokenizer v2 does not support multiple tool results for one assistant turn."
                        )
            else:
                has_tool_call_turn = False
                result_count = 0

    def __init__(
        self,
        tokenizer: Tokenizer,
        image_encoder: ImageEncoder | None = None,
        audio_encoder: AudioEncoder | None = None,
    ):
        r"""Initialize the tokenizer.

        Args:
            tokenizer: The tokenizer to use.
            image_encoder: The image encoder to use.
            audio_encoder: The audio encoder to use.
        """
        super().__init__(tokenizer, image_encoder, audio_encoder)
        self.BEGIN_INST = self.tokenizer.get_special_token(SpecialTokens.begin_inst.value)
        self.END_INST = self.tokenizer.get_special_token(SpecialTokens.end_inst.value)
        self.BEGIN_AVAILABLE_TOOLS = self.tokenizer.get_special_token(SpecialTokens.begin_tools.value)
        self.END_AVAILABLE_TOOLS = self.tokenizer.get_special_token(SpecialTokens.end_tools.value)
        self.BEGIN_TOOL_RESULTS = self.tokenizer.get_special_token(SpecialTokens.begin_tool_results.value)
        self.END_TOOL_RESULTS = self.tokenizer.get_special_token(SpecialTokens.end_tool_results.value)
        self.TOOL_CALLS = self.tokenizer.get_special_token(SpecialTokens.tool_calls.value)
        self.BOS = self.tokenizer.get_special_token(SpecialTokens.bos.value)
        self.PREFIX = self.tokenizer.get_special_token(SpecialTokens.prefix.value)
        self.SUFFIX = self.tokenizer.get_special_token(SpecialTokens.suffix.value)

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
            message: The message to encode.
            available_tools: The list of available tools if any.
            is_last: Whether the message is the last one.
            is_first: Not used.
            system_prompt: The system prompt.
            force_img_first: Whether to force the image to be first.
            settings: Not used.
            media_encoding_policy: Policy controlling whether media chunks are
                decoded and expanded (`TOKENIZED`) or replaced by a single
                placeholder token without media I/O (`PLACEHOLDER`).

        Returns:
            The encoded tokens and the list of images.
        """
        do_encode_tools_settings = False
        do_encode_tools_settings |= is_first and (
            self._message_position_to_encode_tools_settings == UserMessagePosition.first
        )
        do_encode_tools_settings |= is_last and (
            self._message_position_to_encode_tools_settings == UserMessagePosition.last
        )
        tools_settings_tokens: list[int] = []

        if do_encode_tools_settings and available_tools:
            tools = [tool.model_dump(exclude={"function": {"strict": True}}) for tool in available_tools]
            tools_json_tokens = self.tokenizer.encode(json.dumps(tools, ensure_ascii=False), bos=False, eos=False)
            tools_settings_tokens.extend(
                [
                    self.BEGIN_AVAILABLE_TOOLS,
                    *tools_json_tokens,
                    self.END_AVAILABLE_TOOLS,
                ]
            )

        if do_encode_tools_settings:
            tools_settings_tokens.extend(self._encode_settings(settings=settings))

        tokens, image, audio = self.encode_user_content(
            content=message.content,
            is_last=is_last,
            system_prompt=system_prompt,
            force_img_first=force_img_first,
            media_encoding_policy=media_encoding_policy,
        )

        prefix_tokens = [*tools_settings_tokens, self.BEGIN_INST]
        suffix_tokens = [self.END_INST]

        curr_tokens = prefix_tokens + tokens + suffix_tokens

        return curr_tokens, image, audio

    def _parse_json_content(self, content: str) -> Any:
        try:
            return json.loads(content)
        except (ValueError, RecursionError):  # JSONDecodeError, an integer over the int digit limit, or deep nesting
            return content

    def _parse_tool_content(self, content: str | list[ContentChunk]) -> Any:
        if isinstance(content, list):
            text_parts: list[str] = []
            for chunk in content:
                assert isinstance(chunk, TextChunk), (
                    f"Tool content only supports text chunks, got {type(chunk).__name__}."
                )
                text_parts.append(chunk.text)
            content = "".join(text_parts)
        return self._parse_json_content(content)

    def _prepare_tool_result(self, tool_message: ToolMessage) -> dict[str, Any]:
        r"""Bit of a hack due to the way tool results are tokenized."""
        return {
            "name": tool_message.name,
            "content": self._parse_tool_content(tool_message.content),
        }

    def encode_tool_message(
        self,
        message: ToolMessage,
        is_before_last_user_message: bool,
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> tuple[list[int], list[np.ndarray], list[Audio]]:
        r"""Encode a tool message.

        Args:
            message: The message to encode.
            is_before_last_user_message: Whether the message is before the last user message. If true, the message is
                not encoded.
            media_encoding_policy: Not used; V2 tool messages only contain text.

        Returns:
            The encoded tokens, images, and audios.
        """
        if is_before_last_user_message:
            # don't tokenize last tool response before last user msg
            return [], [], []

        # Currently only supports single tool results
        tool_result_str = json.dumps([self._prepare_tool_result(message)], ensure_ascii=False)
        curr_tokens = [
            self.BEGIN_TOOL_RESULTS,
            *self.tokenizer.encode(tool_result_str, bos=False, eos=False),
            self.END_TOOL_RESULTS,
        ]
        return curr_tokens, [], []

    def _prepare_function_call(self, tool_call: ToolCall) -> dict[str, Any]:
        r"""Bit of a hack due to the way function calls are tokenized."""
        return {
            "name": tool_call.function.name,
            "arguments": self._parse_json_content(tool_call.function.arguments),
        }

    def _encode_normal_content_assistant_message(self, message: AssistantMessage) -> list[int]:
        assert message.content, "Assistant message must have non-empty content."
        assert isinstance(message.content, str), "Message content must be a string for tokenizer < V7"
        # Only a prefix is continued by the model, so only its trailing spaces are stripped.
        content = message.content.rstrip(" ") if message.prefix else message.content
        return self.tokenizer.encode(content, bos=False, eos=False)

    def _encode_tool_calls_in_assistant_message(self, message: AssistantMessage) -> list[int]:
        assert message.tool_calls, "Assistant message must have non-empty tool_calls."
        prepared_tool_calls = []
        for tool_call in message.tool_calls:
            prepared_tool_calls.append(self._prepare_function_call(tool_call))
        tool_call_str = json.dumps(prepared_tool_calls, ensure_ascii=False)
        curr_tokens = [
            self.TOOL_CALLS,
            *self.tokenizer.encode(tool_call_str, bos=False, eos=False),
        ]
        return curr_tokens

    def _encode_settings(
        self,
        settings: ModelSettings,
    ) -> list[int]:
        r"""Encode model settings as tokens. Returns empty list by default."""
        assert self.tokenizer.model_settings_builder is None, "`model_settings_builder` not supported for this version."
        return []

    def encode_assistant_message(self, message: AssistantMessage, is_before_last_user_message: bool) -> list[int]:
        r"""Encode an assistant message.

        Args:
            message: The message to encode.
            is_before_last_user_message: Whether the message is before the last user message. If has tools and true, the
                message is not encoded.
        Returns:
            The encoded tokens.
        """
        if message.tool_calls and message.content:
            raise ValueError("Cannot have tool calls and content defined in the same assistant message.")
        if message.tool_calls:
            if is_before_last_user_message:
                # don't tokenize tool call before last user message
                return []
            curr_tokens = self._encode_tool_calls_in_assistant_message(message)
        elif message.content:
            assert isinstance(message.content, str), "Message content must be a string for tokenizer < V7"
            curr_tokens = self._encode_normal_content_assistant_message(message)
        else:
            raise TokenizerException("Invalid assistant message: must have non-empty content or tool_calls.")
        if not message.prefix:
            curr_tokens.append(self.tokenizer.eos_id)
        return curr_tokens

    def _encode_infilling(self, text: str) -> list[int]:
        r"""Remove prefix space in the case of SentencePieceTokenizers."""

        return self.tokenizer.encode("☺" + text, bos=False, eos=False)[2:]

    def encode_fim(self, request: FIMRequest) -> Tokenized:
        r"""Encode a FIM request.

        Args:
            request: The request to encode.

        Returns:
            The encoded tokens.
        """
        missing = [
            name
            for name, tok in (("[PREFIX]", self.PREFIX), ("[SUFFIX]", self.SUFFIX))
            if tok is None or not self.tokenizer.is_special(tok)
        ]
        if missing:
            raise UnsupportedTokenizerFeatureException(
                f"Tokenizer {self.tokenizer.version.value} does not provide the {' and '.join(missing)} "
                f"special token{'s' if len(missing) > 1 else ''} required for FIM."
            )
        prefix_tokens = self.tokenizer.encode(request.prompt, bos=False, eos=False)
        suffix_tokens = self._encode_infilling(request.suffix) if request.suffix else []
        tokens = [
            self.BOS,
            self.SUFFIX,
            *suffix_tokens,
            self.PREFIX,
            *prefix_tokens,
        ]
        tokenized = Tokenized(tokens=tokens, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
        return tokenized


class InstructTokenizerV3(InstructTokenizerV2, Generic[InstructRequestType, FIMRequestType, TokenizedType]):
    r"""Instruct tokenizer V3.

    The only difference with V2 tokenizer is that it encodes the tool messages differently.
    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        image_encoder: ImageEncoder | None = None,
        audio_encoder: AudioEncoder | None = None,
    ):
        r"""Initialize the tokenizer.

        Args:
            tokenizer: The tokenizer to use.
            image_encoder: The image encoder to use.
            audio_encoder: The audio encoder to use.
        """
        super().__init__(tokenizer, image_encoder=image_encoder, audio_encoder=audio_encoder)

    def _validate_tool_results(self, request: InstructRequest[ChatMessage, Tool]) -> None:
        r"""Skip the v2 multiple-tool-result restriction.

        V3 encodes each tool result as its own block, so one assistant turn may
        carry multiple tool results.
        """

    def _prepare_function_call(self, tool_call: ToolCall) -> dict[str, Any]:
        function_call = {
            "name": tool_call.function.name,
            "arguments": self._parse_json_content(tool_call.function.arguments),
        }

        if tool_call.id and tool_call.id != "null":
            function_call["id"] = tool_call.id

        return function_call

    def _prepare_tool_result(self, tool_message: ToolMessage) -> dict[str, Any]:
        assert tool_message.tool_call_id is not None, "Tool message has to have the tool call id defined in v3"

        return {
            "content": self._parse_tool_content(tool_message.content),
            "call_id": tool_message.tool_call_id,
        }

    def encode_tool_message(
        self,
        message: ToolMessage,
        is_before_last_user_message: bool,
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> tuple[list[int], list[np.ndarray], list[Audio]]:
        r"""Encode a tool message.

        Note:
            Same as [V2][mistral_common.tokens.tokenizers.instruct.InstructTokenizerV2.encode_tool_message] but tools
            are not wrapped in a list and the history is also tokenized.

        Args:
            message: The message to encode.
            is_before_last_user_message: Whether the message is before the last user message. If true, the message is
                not encoded.
            media_encoding_policy: Not used; V3 tool messages only contain text.

        Returns:
            The encoded tokens, images, and audios.
        """
        tool_result_str = json.dumps(self._prepare_tool_result(message), ensure_ascii=False)
        curr_tokens = [
            self.BEGIN_TOOL_RESULTS,
            *self.tokenizer.encode(tool_result_str, bos=False, eos=False),
            self.END_TOOL_RESULTS,
        ]
        return curr_tokens, [], []

    def encode_assistant_message(self, message: AssistantMessage, is_before_last_user_message: bool) -> list[int]:
        r"""Encode an assistant message.

        Note:
            Same as [V2][mistral_common.tokens.tokenizers.instruct.InstructTokenizerV2.encode_assistant_message] but
            always encode the tool history.

        Args:
            message: The message to encode.
            is_before_last_user_message: Not used.

        Returns:
            The encoded tokens.
        """
        return super().encode_assistant_message(message=message, is_before_last_user_message=False)

    @overload
    def _encode_content_chunk(
        self, chunk: str | TextChunk | ThinkChunk, *, media_encoding_policy: MediaEncodingPolicy
    ) -> tuple[list[int], None, None]: ...
    @overload
    def _encode_content_chunk(
        self, chunk: ImageChunk | ImageURLChunk, *, media_encoding_policy: MediaEncodingPolicy
    ) -> tuple[list[int], np.ndarray | None, None]: ...
    @overload
    def _encode_content_chunk(
        self, chunk: AudioChunk | AudioURLChunk, *, media_encoding_policy: MediaEncodingPolicy
    ) -> tuple[list[int], None, Audio | None]: ...
    def _encode_content_chunk(
        self,
        chunk: str | ContentChunk,
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> tuple[list[int], np.ndarray | None, Audio | None]:
        if isinstance(chunk, str):
            return self.tokenizer.encode(chunk, bos=False, eos=False), None, None
        elif isinstance(chunk, TextChunk):
            return self.tokenizer.encode(chunk.text, bos=False, eos=False), None, None
        elif isinstance(chunk, ThinkChunk):
            return self.encode_think(chunk), None, None
        elif isinstance(chunk, (ImageChunk, ImageURLChunk)):
            assert self.image_encoder is not None, "Make sure to define a image encoder at init"
            if media_encoding_policy is MediaEncodingPolicy.TOKENIZED:
                img_encoding = self.image_encoder(chunk)
                return img_encoding.tokens, img_encoding.image, None
            elif media_encoding_policy is MediaEncodingPolicy.PLACEHOLDER:
                return [self.image_encoder.image_token], None, None
            else:
                assert_never(media_encoding_policy)
        elif isinstance(chunk, (AudioChunk, AudioURLChunk)):
            # the following is only possible for >= v7
            assert self.audio_encoder is not None, "Make sure to define a audio encoder at init"
            if media_encoding_policy is MediaEncodingPolicy.TOKENIZED:
                audio_encoding = self.audio_encoder(chunk)
                return audio_encoding.tokens, None, audio_encoding.audio
            elif media_encoding_policy is MediaEncodingPolicy.PLACEHOLDER:
                return [self.audio_encoder.audio_token], None, None
            else:
                assert_never(media_encoding_policy)
        else:
            raise ValueError(f"Unknown chunk type: {type(chunk).__name__}.")

    @staticmethod
    def _maybe_put_image_first(content: Sequence[ContentChunk]) -> list[ContentChunk]:
        # Compatibility hack: this belongs in normalization and will be removed in an upcoming version.
        image_types = (ImageChunk, ImageURLChunk)
        if (
            len(content) >= 2
            and isinstance(content[-1], image_types)
            and all(isinstance(chunk, TextChunk) for chunk in content[:-1])
        ):
            return [content[-1], *content[:-1]]
        return list(content)

    def _encode_content_chunks(
        self,
        content: Sequence[ContentChunk],
        force_img_first: bool,
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> tuple[list[int], list[np.ndarray], list[Audio]]:
        if force_img_first:
            content = self._maybe_put_image_first(content=content)

        tokens: list[int] = []
        images: list[np.ndarray] = []
        audio: list[Audio] = []

        for chunk in content:
            chunk_tokens, maybe_image, maybe_audio = self._encode_content_chunk(
                chunk=chunk,
                media_encoding_policy=media_encoding_policy,
            )
            tokens.extend(chunk_tokens)
            if maybe_image is not None:
                images.append(maybe_image)
            if maybe_audio is not None:
                audio.append(maybe_audio)
        return tokens, images, audio

    def encode_user_content(
        self,
        content: str | list[ContentChunk],
        is_last: bool,
        system_prompt: str | None = None,
        force_img_first: bool = False,
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> tuple[list[int], list[np.ndarray], list[Audio]]:
        r"""Encode a user content.

        Args:
            content: The content to encode.
            is_last: Whether the message is the last one.
            system_prompt: The system prompt.
            force_img_first: Whether to force the image to be first.
            media_encoding_policy: Policy controlling whether media chunks are
                decoded and expanded (`TOKENIZED`) or replaced by a single
                placeholder token without media I/O (`PLACEHOLDER`).

        Returns:
            The encoded tokens and the images.
        """
        if isinstance(content, str):
            return super().encode_user_content(
                content=content,
                is_last=is_last,
                system_prompt=system_prompt,
                media_encoding_policy=media_encoding_policy,
            )

        tokens: list[int] = []
        images: list[np.ndarray] = []
        audio: list[Audio] = []

        if force_img_first:
            content = self._maybe_put_image_first(content)

        first_chunk = True
        for chunk in content:
            content_str = ""
            if first_chunk and is_last and system_prompt:
                first_chunk = False
                content_str = system_prompt + "\n\n"
                tokens += self.tokenizer.encode(content_str, bos=False, eos=False)

            if isinstance(chunk, (AudioChunk, AudioURLChunk)):
                assert not content_str, (
                    f"It is not possible that `content` is non-empty when chunk is of type {type(chunk)}."
                )
                chunk_tokens, maybe_image, chunk_audio = self._encode_content_chunk(
                    chunk=chunk,
                    media_encoding_policy=media_encoding_policy,
                )
                assert maybe_image is None, f"Unexpected image for audio chunk {type(chunk).__name__}."
                if chunk_audio is not None:
                    audio.append(chunk_audio)
            elif isinstance(chunk, (ImageChunk, ImageURLChunk)):
                chunk_tokens, chunk_image, maybe_audio = self._encode_content_chunk(
                    chunk=chunk,
                    media_encoding_policy=media_encoding_policy,
                )
                assert maybe_audio is None, f"Unexpected audio for image chunk {type(chunk).__name__}."
                if chunk_image is not None:
                    images.append(chunk_image)
            else:
                chunk_tokens, maybe_image, maybe_audio = self._encode_content_chunk(
                    chunk=chunk,
                    media_encoding_policy=media_encoding_policy,
                )
                assert maybe_image is None and maybe_audio is None, (
                    f"Unexpected image/audio for chunk {type(chunk).__name__}."
                )
            tokens.extend(chunk_tokens)

        return tokens, images, audio


class InstructTokenizerV7(InstructTokenizerV3):
    r"""Instruct tokenizer V7.

    The difference with V3 tokenizer is that it encodes the system prompts differently:
    - in V7 the system prompts are treated as separate SystemMessages
    - they are no longer prepended to the last user message
    - they are printed between special tokens

    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        image_encoder: ImageEncoder | None = None,
        audio_encoder: AudioEncoder | None = None,
    ) -> None:
        r"""Initialize the tokenizer.

        Args:
            tokenizer: The tokenizer to use.
            image_encoder: The image encoder to use.
            audio_encoder: The audio encoder to use.
        """

        super().__init__(tokenizer, image_encoder, audio_encoder)
        self.BEGIN_SYSTEM = self.tokenizer.get_special_token(SpecialTokens.begin_system.value)
        self.END_SYSTEM = self.tokenizer.get_special_token(SpecialTokens.end_system.value)
        self.BEGIN_TOOL_CONTENT = self.tokenizer.get_special_token(SpecialTokens.begin_tool_content.value)

        self.TRANSCRIBE = None
        if audio_encoder is not None and not audio_encoder.audio_config.is_streaming:
            self.TRANSCRIBE = self.tokenizer.get_special_token(SpecialTokens.transcribe.value)

    def _truncate_for_max_tokens(
        self,
        tokenized_messages: list[list[int] | None],
        messages: list[ChatMessage],
        max_tokens: int,
        last_user_message_index: int,
    ) -> None:
        # drop some messages to fit in max_tokens. Rules:
        # - don't drop any system messages
        # - when a user message is dropped, all following assistant|tool message should be dropped until the next
        #   user message
        # - we never drop the last message
        to_drop = sum(len(t) for t in tokenized_messages if t is not None) - max_tokens

        def drop(idx: int) -> None:
            nonlocal to_drop
            if isinstance(messages[idx], SystemMessage):
                # never drop system messages
                return
            if idx == last_user_message_index:
                # never drop the last user message
                return
            tok = tokenized_messages[idx]
            assert tok is not None
            to_drop -= len(tok)
            tokenized_messages[idx] = None

        current_idx = 0
        while to_drop > 0 and current_idx < len(messages):
            drop(current_idx)
            current_idx += 1
            if isinstance(messages[current_idx - 1], UserMessage):
                # if we just dropped a UserMessage,
                # also drop everything until the next user message
                while current_idx < len(messages) and not isinstance(messages[current_idx], UserMessage):
                    drop(current_idx)
                    current_idx += 1

        if to_drop > 0:
            raise TokenizerException("Input couldn't fit in truncate_at_max_token")

    def encode_system_message(
        self,
        message: SystemMessage,
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> tuple[list[int], list[Audio]]:
        r"""Encode a system message.

        Args:
            message: The message to encode.
            media_encoding_policy: Policy controlling whether media chunks are
                decoded and expanded (`TOKENIZED`) or replaced by a single
                placeholder token without media I/O (`PLACEHOLDER`).

        Returns:
            The encoded tokens and audios.
        """
        tokens = [self.BEGIN_SYSTEM]
        if isinstance(content := message.content, str):
            content = [TextChunk(text=content)]
        assert not any(isinstance(chunk, (ImageChunk, ImageURLChunk)) for chunk in content), (
            "System messages cannot contain images."
        )
        content_tokens, images, audios = self._encode_content_chunks(
            content=content,
            force_img_first=True,
            media_encoding_policy=media_encoding_policy,
        )
        assert not images, f"System messages cannot contain images, got {len(images)}."
        tokens += content_tokens
        tokens.append(self.END_SYSTEM)
        return tokens, audios

    def encode_user_content(
        self,
        content: str | list[ContentChunk],
        is_last: bool,
        system_prompt: str | None = None,
        force_img_first: bool = False,
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> tuple[list[int], list[np.ndarray], list[Audio]]:
        r"""Encode a user content.

        Args:
            content: The content to encode.
            is_last: Whether the message is the last one.
            system_prompt: The system prompt.
            force_img_first: Whether to force the image to be first.
            media_encoding_policy: Policy controlling whether media chunks are
                decoded and expanded (`TOKENIZED`) or replaced by a single
                placeholder token without media I/O (`PLACEHOLDER`).

        Returns:
            The encoded tokens and the images.
        """
        assert system_prompt is None, "in Tokenizer V7 we don't encode system prompts in user messages"

        if isinstance(content, str):
            return super().encode_user_content(
                content=content,
                is_last=is_last,
                system_prompt=system_prompt,
                media_encoding_policy=media_encoding_policy,
            )

        tokens, images, audio = self._encode_content_chunks(
            content=content,
            force_img_first=force_img_first,
            media_encoding_policy=media_encoding_policy,
        )
        return tokens, images, audio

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
            message: The message to encode.
            available_tools: The list of available tools if any.
            is_last: Whether the message is the last one.
            is_first: Whether the message is the first one.
            system_prompt: Not used.
            force_img_first: Whether to force the image to be first.
            settings: Not used.
            media_encoding_policy: Policy controlling whether media chunks are
                decoded and expanded (`TOKENIZED`) or replaced by a single
                placeholder token without media I/O (`PLACEHOLDER`).

        Returns:
            The encoded tokens and the list of images.
        """
        assert system_prompt is None, "in Tokenizer V7 we don't encode system prompts in user messages"

        tokens, images, audio = super().encode_user_message(
            message=message,
            available_tools=available_tools,
            is_last=is_last,
            is_first=is_first,
            system_prompt=None,
            force_img_first=force_img_first,
            settings=settings,
            media_encoding_policy=media_encoding_policy,
        )

        return tokens, images, audio

    def encode_transcription(self, request: TranscriptionRequest) -> Tokenized:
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
        if self.audio_encoder is None:
            raise UnsupportedTokenizerFeatureException(
                f"Tokenizer {self.tokenizer.version.value} does not provide an audio encoder for transcription."
            )
        if self.audio_encoder.audio_config.transcription_format == TranscriptionFormat.INSTRUCT:
            return self._encode_instruct_transcription(request)
        elif self.audio_encoder.audio_config.transcription_format == TranscriptionFormat.STREAMING:
            return self._encode_streaming_transcription(request)

        raise InvalidRequestException(
            "Transcription format should be one of 'instruct', 'streaming', got "
            f"{self.audio_encoder.audio_config.transcription_format=}."
        )

    def _encode_instruct_transcription(self, request: TranscriptionRequest) -> Tokenized:
        if request.streaming != StreamingMode.DISABLED:
            raise InvalidRequestException(
                f"Instruct transcription requires streaming mode DISABLED, got {request.streaming.upper()}."
            )
        if self.TRANSCRIBE is None:
            raise UnsupportedTokenizerFeatureException(
                f"Tokenizer {self.tokenizer.version.value} does not provide the TRANSCRIBE marker required for "
                "transcription."
            )
        assert self.audio_encoder is not None
        if self.audio_encoder.special_ids.begin_audio is None:
            raise UnsupportedTokenizerFeatureException(
                "Audio encoder does not provide the begin_audio marker required for transcription."
            )
        if self.audio_encoder.special_ids.audio is None:
            raise UnsupportedTokenizerFeatureException(
                "Audio encoder does not provide the audio marker required for transcription."
            )
        prefix = self.start()
        tokens, images, audio = self.encode_user_message(
            message=UserMessage(content=[AudioChunk(input_audio=request.audio)]),
            available_tools=[],
            is_last=True,
            is_first=True,
            system_prompt=None,
            settings=ModelSettings.none(),
            media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
        )
        assert not images, f"Transcription input cannot contain images, got {len(images)}."

        tokens = [*prefix, *tokens]
        if request.language is not None:
            language_string = f"lang:{request.language}"  # no space.
            tokens += self.tokenizer.encode(language_string, bos=False, eos=False)

        tokens.append(self.TRANSCRIBE)
        tokenized = Tokenized(
            tokens=tokens,
            audios=audio,
            media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
        )
        return tokenized

    def _encode_audio(self, audio: str | bytes, transcription_delay_ms: float | None = None) -> Tokenized:
        assert self.audio_encoder is not None, (
            f"Audio encoder must be defined to encode audio, got {self.audio_encoder=}"
        )
        _audio = Audio.from_base64(audio) if isinstance(audio, str) else Audio.from_bytes(audio)
        audio_enc = self.audio_encoder.encode_audio(_audio, transcription_delay_ms)

        audios = [audio_enc.audio] if audio_enc.audio is not None else []
        return Tokenized(
            tokens=audio_enc.tokens,
            audios=audios,
            media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
        )

    def _encode_streaming_transcription(self, request: TranscriptionRequest) -> Tokenized:
        if request.streaming == StreamingMode.OFFLINE:
            assert self.audio_encoder is not None
            if self.audio_encoder.special_ids.streaming_pad is None:
                raise UnsupportedTokenizerFeatureException(
                    "Audio encoder does not provide the streaming_pad marker required for transcription."
                )
            tokenized = self._encode_audio(request.audio, request.target_streaming_delay_ms)

            # we also add a BOS token in the beginning
            tokens = self.start() + tokenized.tokens

            audios = tokenized.audios
        elif request.streaming == StreamingMode.ONLINE:
            assert self.audio_encoder is not None
            if self.audio_encoder.special_ids.streaming_pad is None:
                raise UnsupportedTokenizerFeatureException(
                    "Audio encoder does not provide the streaming_pad marker required for transcription."
                )
            if request.audio:
                raise InvalidRequestException(
                    "Online streaming transcription requests must not contain audio: pass empty audio, "
                    "the audio is streamed separately."
                )
            left_pad, right_pad = self.audio_encoder.get_padding_audio(request.target_streaming_delay_ms)
            audios = [left_pad, right_pad]

            # we also add a BOS token in the beginning
            tokens = self.start() + self.audio_encoder.encode_streaming_tokens(request.target_streaming_delay_ms)
        else:
            raise InvalidRequestException(
                f"Streaming transcription requires mode OFFLINE or ONLINE, got {request.streaming.upper()}."
            )

        tokenized = Tokenized(
            tokens=tokens,
            audios=audios,
            media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
        )
        return tokenized

    @classmethod
    def validate_messages(cls, messages: list[UATS]) -> None:
        r"""Validate that system prompts and audio chunks are not used together in v7.

        Args:
            messages: The messages to validate.

        Raises:
            InvalidMessageStructureException: If audio chunks are present alongside a system message.
        """
        if cls._has_audio(messages):
            if any(isinstance(message, SystemMessage) for message in messages):
                raise InvalidMessageStructureException("System messages are not yet allowed when audio is present")

    @staticmethod
    def _has_audio(messages: list[UATS]) -> bool:
        return any(
            isinstance(message, UserMessage)
            and isinstance(message.content, list)
            and any(isinstance(chunk, (AudioChunk, AudioURLChunk)) for chunk in message.content)
            for message in messages
        )

    def encode_tool_message(
        self,
        message: ToolMessage,
        is_before_last_user_message: bool,
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> tuple[list[int], list[np.ndarray], list[Audio]]:
        r"""Encode a tool message.

        Note:
            Same as [V3][mistral_common.tokens.tokenizers.instruct.InstructTokenizerV3.encode_tool_message]
            but tools are not wrapped in a list and history is also tokenized

        Args:
            message: The message to encode.
            is_before_last_user_message: Not used.
            media_encoding_policy: Not used; V7 tool messages only contain text.

        Returns:
            The encoded tokens, images, and audios.
        """
        assert message.tool_call_id is not None
        assert isinstance(message.content, str), "Message content must be normalized"
        tool_call_id_tokens = self.tokenizer.encode(message.tool_call_id, bos=False, eos=False)
        tokens = self.tokenizer.encode(message.content, bos=False, eos=False)

        prefix_tokens = [
            self.BEGIN_TOOL_RESULTS,
            *tool_call_id_tokens,
            self.BEGIN_TOOL_CONTENT,
        ]
        curr_tokens = [
            *prefix_tokens,
            *tokens,
            self.END_TOOL_RESULTS,
        ]
        return curr_tokens, [], []

    def encode_assistant_message(self, message: AssistantMessage, is_before_last_user_message: bool) -> list[int]:
        r"""Encode an assistant message.

        Args:
            message: The message to encode.
            is_before_last_user_message: Not used.
        Returns:
            The encoded tokens.
        """
        if not message.content and not message.tool_calls:
            raise TokenizerException("Invalid assistant message: must have non-empty content or tool_calls.")
        curr_tokens: list = []
        if message.content:
            if isinstance(message.content, str):
                curr_tokens = self._encode_normal_content_assistant_message(message)
            elif isinstance(message.content, list):
                content_tokens, images, audios = self._encode_content_chunks(
                    content=message.content,
                    force_img_first=True,
                    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
                )
                assert not images and not audios, (
                    f"Assistant messages cannot contain images or audios, got {len(images)} images "
                    f"and {len(audios)} audios."
                )
                curr_tokens += content_tokens
        if message.tool_calls:
            curr_tokens += self._encode_tool_calls_in_assistant_message(message)
        if not message.prefix:
            curr_tokens.append(self.tokenizer.eos_id)

        return curr_tokens

    def _encode_audio_for_speech_request(self, ref_audio: str | bytes | None, voice: str | None) -> Tokenized:
        r"""Encode reference audio or voice preset into a Tokenized object.

        Args:
            ref_audio: Base64-encoded string or raw bytes of reference audio, or `None`.
            voice: Preset voice name, or `None`.

        Returns:
            Tokenized object with audio tokens and optional audio data.
        """
        assert self.audio_encoder is not None, (
            f"Audio encoder must be defined to encode audio, got {self.audio_encoder=}"
        )
        _audio = None
        if ref_audio is not None:
            _audio = Audio.from_base64(ref_audio) if isinstance(ref_audio, str) else Audio.from_bytes(ref_audio)
        audio_enc = self.audio_encoder.encode_audio_for_speech_request(_audio, voice)

        return Tokenized(
            tokens=audio_enc.tokens,
            audios=[audio_enc.audio] if audio_enc.audio is not None else [],
            media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
        )

    def encode_speech_request(self, request: SpeechRequest) -> Tokenized:
        r"""Encode a speech synthesis request into a tokenized sequence.

        Produces: [BOS] + `audio_tokens` + [TEXT_TO_AUDIO] + `text_tokens` + [AUDIO_TO_TEXT] + [BEGIN_AUDIO].

        Args:
            request: The speech request containing input text and voice/audio data.

        Returns:
            Tokenized object with the full token sequence and optional audio data.
        """
        if self.audio_encoder is None:
            raise UnsupportedTokenizerFeatureException(
                f"Tokenizer {self.tokenizer.version.value} does not provide an audio encoder for speech."
            )
        init_tokens = self.start()
        tokenized = Tokenized(tokens=init_tokens, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
        tokenized_audio = self._encode_audio_for_speech_request(request.ref_audio, request.voice)
        tokenized.tokens.extend(tokenized_audio.tokens)
        tokenized.audios.extend(tokenized_audio.audios)
        tokens: list[int] = tokenized.tokens
        if self.audio_encoder.special_ids.text_to_audio is None:
            raise UnsupportedTokenizerFeatureException(
                f"Tokenizer {self.tokenizer.version.value} does not provide the text_to_audio marker required for "
                "speech."
            )
        if self.audio_encoder.special_ids.audio_to_text is None:
            raise UnsupportedTokenizerFeatureException(
                f"Tokenizer {self.tokenizer.version.value} does not provide the audio_to_text marker required for "
                "speech."
            )
        tokens.append(self.audio_encoder.text_to_audio_token)
        tokens.extend(self.tokenizer.encode(request.input, bos=False, eos=False))
        tokens.append(self.audio_encoder.audio_to_text_token)
        tokens.append(self.audio_encoder.begin_audio_token)
        tokenized.tokens = tokens

        return tokenized


class InstructTokenizerV11(InstructTokenizerV7):
    r"""Instruct tokenizer V11.

    The difference with V7 tokenizer is that it encodes tool calls differently:
    Tool call results are encoded as :
    - [begin tool call] `call_name_tokens` [call id] `call_id_tokens` [args] content tokens
    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        image_encoder: ImageEncoder | None = None,
        audio_encoder: AudioEncoder | None = None,
    ) -> None:
        super().__init__(tokenizer, image_encoder, audio_encoder)
        self.ARGS = self.tokenizer.get_special_token(SpecialTokens.args.value)
        self.CALL_ID = self.tokenizer.get_special_token(SpecialTokens.call_id.value)

    def _encode_tool_calls_in_assistant_message(self, message: AssistantMessage) -> list[int]:
        assert message.tool_calls, "Assistant message must have non-empty tool_calls."
        curr_tokens = []
        for tool_call in message.tool_calls:
            prepared = self._prepare_function_call(tool_call)

            ids = []
            if "id" in prepared:
                ids = [self.CALL_ID, *self.tokenizer.encode(prepared["id"], bos=False, eos=False)]

            curr_tokens += [
                self.TOOL_CALLS,
                *self.tokenizer.encode(prepared["name"], bos=False, eos=False),
                *ids,
                self.ARGS,
                *self.tokenizer.encode(json.dumps(prepared["arguments"], ensure_ascii=False), bos=False, eos=False),
            ]
        return curr_tokens


class InstructTokenizerV13(InstructTokenizerV11):
    r"""Instruct tokenizer V13.

    The difference with V11 tokenizer is that it encodes tool calls differently:
        - available tools are tokenized at the first user message.
        - call id is no longer tokenized for tool calls or results.
    """

    _message_position_to_encode_tools_settings = UserMessagePosition.first

    def __init__(
        self,
        tokenizer: Tokenizer,
        image_encoder: ImageEncoder | None = None,
        audio_encoder: AudioEncoder | None = None,
    ) -> None:
        super().__init__(tokenizer, image_encoder, audio_encoder)
        assert isinstance(tokenizer, Tekkenizer), f"Tokenizer must be a Tekkenizer. Got {type(tokenizer)}"
        if (
            SpecialTokens.begin_think.value in tokenizer._special_tokens_reverse_vocab
            and SpecialTokens.end_think.value in tokenizer._special_tokens_reverse_vocab
        ):
            self.BEGIN_THINK: int | None = tokenizer.get_special_token(SpecialTokens.begin_think.value)
            self.END_THINK: int | None = tokenizer.get_special_token(SpecialTokens.end_think.value)
        else:
            self.BEGIN_THINK = None
            self.END_THINK = None

    def _encode_tool_calls_in_assistant_message(self, message: AssistantMessage) -> list[int]:
        assert message.tool_calls, "Assistant message must have non-empty tool_calls."
        curr_tokens = []
        for tool_call in message.tool_calls:
            assert tool_call.id and tool_call.id != "null"
            prepared = self._prepare_function_call(tool_call)

            curr_tokens += [
                self.TOOL_CALLS,
                *self.tokenizer.encode(prepared["name"], bos=False, eos=False),
                self.ARGS,
                *self.tokenizer.encode(json.dumps(prepared["arguments"], ensure_ascii=False), bos=False, eos=False),
            ]
        return curr_tokens

    def encode_tool_message(
        self,
        message: ToolMessage,
        is_before_last_user_message: bool,
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> tuple[list[int], list[np.ndarray], list[Audio]]:
        r"""Encode a tool message.

        Args:
            message: The message to encode.
            is_before_last_user_message: Not used.
            media_encoding_policy: Policy controlling whether media chunks are
                decoded and expanded (`TOKENIZED`) or replaced by a single
                placeholder token without media I/O (`PLACEHOLDER`).

        Returns:
            The encoded tokens, images, and audios.
        """
        assert message.tool_call_id is not None, "Tool call id must be provided for tokenizer >= v13"

        if isinstance(message.content, str):
            content_tokens = self.tokenizer.encode(message.content, bos=False, eos=False)
            images: list[np.ndarray] = []
            audios: list[Audio] = []
        else:
            content_tokens, images, audios = self._encode_content_chunks(
                content=message.content,
                force_img_first=True,
                media_encoding_policy=media_encoding_policy,
            )

        curr_tokens = [
            self.BEGIN_TOOL_RESULTS,
            *content_tokens,
            self.END_TOOL_RESULTS,
        ]
        return curr_tokens, images, audios

    def encode_think(self, chunk: ThinkChunk) -> list[int]:
        r"""Encode a thinking chunk.

        Args:
            chunk: The thinking chunk to encode.
        Returns:
            The encoded tokens.
        """
        assert self.BEGIN_THINK is not None, "think tokens are not available for this tokenizer."
        assert self.END_THINK is not None, "think tokens are not available for this tokenizer."
        tokens = self.tokenizer.encode(chunk.thinking, bos=False, eos=False)
        think_tokens = [self.BEGIN_THINK, *tokens]
        if chunk.closed:
            think_tokens.append(self.END_THINK)
        return think_tokens

    @classmethod
    def validate_messages(cls, messages: list[UATS]) -> None:
        r"""Validate messages before tokenization.

        No-op: unlike v7, this version allows system prompts and audio chunks
        to coexist.

        Args:
            messages: The messages that were validated.
        """
        return


class InstructTokenizerV15(InstructTokenizerV13):
    r"""Instruct tokenizer V15.

    Extends V13 with model settings encoding. Inherits V13's tool call behavior
    (no call ID in tool calls/results, first-position tools, think support).
    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        image_encoder: ImageEncoder | None = None,
        audio_encoder: AudioEncoder | None = None,
    ) -> None:
        super().__init__(tokenizer, image_encoder=image_encoder, audio_encoder=audio_encoder)
        self.BEGIN_MODEL_SETTINGS = self.tokenizer.get_special_token(SpecialTokens.begin_model_settings.value)
        self.END_MODEL_SETTINGS = self.tokenizer.get_special_token(SpecialTokens.end_model_settings.value)

    def _validate_settings(self, settings: ModelSettings) -> None:
        r"""Validate model settings against the tokenizer's model settings builder."""
        model_settings_builder = self.tokenizer.model_settings_builder
        if model_settings_builder is None:
            raise TokenizerException(f"Tokenizer {self.tokenizer.version} needs a `model_settings_builder`.")
        model_settings_builder.validate_settings(settings)

    def _encode_settings(
        self,
        settings: ModelSettings,
    ) -> list[int]:
        r"""Encode model settings as special-token-delimited JSON tokens."""
        self._validate_settings(settings)
        if settings == ModelSettings.none():
            return []
        dumped = settings.model_dump(exclude_none=True)
        # Sort only top-level setting names: a recursive sort would reorder the user's JSON schema,
        # whose property order conveys the intended generation order.
        ordered = {k: dumped[k] for k in sorted(dumped)}
        dumped_settings = json.dumps(obj=ordered, ensure_ascii=False)
        setting_json_tokens = self.tokenizer.encode(dumped_settings, bos=False, eos=False)
        settings_tokens = [
            self.BEGIN_MODEL_SETTINGS,
            *setting_json_tokens,
            self.END_MODEL_SETTINGS,
        ]
        return settings_tokens

    def encode_system_message(
        self,
        message: SystemMessage,
        *,
        media_encoding_policy: MediaEncodingPolicy,
    ) -> tuple[list[int], list[Audio]]:
        r"""Encode a system message, rejecting ThinkChunk content."""
        if isinstance(message.content, list):
            if any(isinstance(chunk, ThinkChunk) for chunk in message.content):
                raise TokenizerException("ThinkChunk in system message is not supported for this model")
        return super().encode_system_message(message=message, media_encoding_policy=media_encoding_policy)
