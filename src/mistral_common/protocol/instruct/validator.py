import re
from collections.abc import Sequence
from enum import StrEnum, auto
from typing import Final, Generic, assert_never

from mistral_common.exceptions import (
    InvalidAssistantMessageException,
    InvalidFunctionCallException,
    InvalidMessageStructureException,
    InvalidRequestException,
    InvalidSystemPromptException,
    InvalidToolException,
    InvalidToolMessageException,
    InvalidToolSchemaException,
    InvalidUserMessageException,
    MistralCommonException,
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
    AssistantMessageType,
    FinetuningAssistantMessage,
    Roles,
    SystemMessage,
    SystemMessageType,
    ToolMessageType,
    UserMessage,
    UserMessageType,
)
from mistral_common.protocol.instruct.request import InstructRequest, ModelSettings
from mistral_common.protocol.instruct.tool_calls import (
    Function,
    FunctionCall,
    Tool,
    ToolCall,
)
from mistral_common.protocol.speech.request import SpeechRequest
from mistral_common.protocol.transcription.request import StreamingMode, TranscriptionRequest
from mistral_common.tokens.tokenizers.audio import AudioConfig, TranscriptionFormat
from mistral_common.tokens.tokenizers.base import InstructRequestType, SpecialTokens, TokenizerVersion
from mistral_common.tokens.tokenizers.image import ImageConfig
from mistral_common.utils.json_utils import validate_json_schema_by_draft7

_NULL_TOOL_CALL_ID = "null"
_TOOL_CALL_ID_REGEX = re.compile(r"^[a-zA-Z0-9]{9}$")
_INVALID_TOOL_CALL_ID_MESSAGE = (
    f"Tool call id must be a non-empty string other than '{_NULL_TOOL_CALL_ID}' for tokenizer version 13 or newer."
)
TOOL_NAME_REGEX = r"^(?!.*\.\.)[a-zA-Z0-9_.-]{1,256}$"
_TOOL_NAME_PATTERN = re.compile(TOOL_NAME_REGEX)
_INVALID_TOOL_NAME_MESSAGE = (
    "Function name must be a-z, A-Z, 0-9, or contain underscores, dashes, and non consecutive dots "
    "with a maximum length of 256."
)
_ROLE_EXCEPTION_CLS: Final[dict[Roles, type[MistralCommonException]]] = {
    Roles.user: InvalidUserMessageException,
    Roles.assistant: InvalidAssistantMessageException,
    Roles.system: InvalidSystemPromptException,
    Roles.tool: InvalidToolMessageException,
}
_THINK_SPECIAL_TOKENS: Final[frozenset[SpecialTokens]] = frozenset((SpecialTokens.begin_think, SpecialTokens.end_think))
_FIM_SPECIAL_TOKENS: Final[frozenset[SpecialTokens]] = frozenset((SpecialTokens.prefix, SpecialTokens.suffix))


class ValidationMode(StrEnum):
    r"""Validation mode controlling which validation rules are applied.

    Attributes:
        serving: Strict validation for production serving. Requires
            [`ChatCompletionRequest.model`][mistral_common.protocol.instruct.request.ChatCompletionRequest]
            to be set (not `None`) when encoding via
            [`MistralTokenizer.encode_chat_completion`][mistral_common.tokens.tokenizers.mistral.MistralTokenizer.encode_chat_completion],
            requires every tool call to be matched by a tool result (including
            at the end of the conversation), rejects `"null"` tool call IDs in
            v3+ (v1–v2 do not validate tool call IDs), and for multi-message
            conversations rejects a trailing `AssistantMessage` unless
            `prefix=True`.
        finetuning: Validation for fine-tuning datasets. Requires the
            conversation to end with an `AssistantMessage` with `prefix=False`,
            rejects extra trailing tool results while allowing unanswered
            trailing tool calls, allows `"null"` tool call IDs on the final
            assistant message in v3–v11 (v1–v2 do not validate tool call IDs;
            v13+ rejects empty/`"null"` IDs in all modes), and validates that
            `FinetuningAssistantMessage.weight` is `0` or `1`.
            `ChatCompletionRequest.model` is optional.
        test: Default mode for local development and testing. Applies
            message-order, content, and multi-message terminal-role checks
            (rejecting a trailing non-prefix `AssistantMessage`) and rejects
            `"null"` tool call IDs in v3+ (v1–v2 do not validate tool call
            IDs), while keeping `ChatCompletionRequest.model` optional. At the
            end of the conversation, trailing tool-call/result balance is not
            checked in v1–v11; in v13+, extra trailing tool results are
            rejected by ID matching while unanswered trailing tool calls are
            allowed.
        agnostic: Pipeline-agnostic validation. Applies content and
            message-order checks, validates `FinetuningAssistantMessage.weight`
            is `0` or `1`, and allows `"null"` tool call IDs on the final
            assistant message in v3–v11 (v1–v2 do not validate tool call IDs;
            v13+ rejects empty/`"null"` IDs in all modes). At the end of the
            conversation, trailing tool-call/result balance is not checked in
            v1–v11; in v13+, extra trailing tool results are rejected by ID
            matching while unanswered trailing tool calls are allowed. Skips
            terminal-role rules and keeps `ChatCompletionRequest.model`
            optional.

    Examples:
        >>> mode = ValidationMode.serving
    """

    serving = auto()
    finetuning = auto()
    test = auto()
    agnostic = auto()


class MistralRequestValidator(Generic[UserMessageType, AssistantMessageType, ToolMessageType, SystemMessageType]):
    r"""Validates normalized Mistral instruct requests and messages.

    Performs comprehensive validation of request structure, message content,
    tool definitions, and model settings according to the specified validation mode.

    Examples:
        >>> from mistral_common.protocol.instruct.messages import UserMessage
        >>> from mistral_common.protocol.instruct.request import InstructRequest
        >>> validator = MistralRequestValidator(
        ...     image_config=None, audio_config=None, special_tokens=frozenset()
        ... )
        >>> request = InstructRequest(messages=[UserMessage(content="Hello how are you ?")])
        >>> _ = validator.validate_request(request)
    """

    _allow_tool_call_and_content: bool = False

    def __init__(
        self,
        mode: ValidationMode = ValidationMode.test,
        *,
        image_config: ImageConfig | None,
        audio_config: AudioConfig | None,
        special_tokens: frozenset[SpecialTokens],
    ) -> None:
        r"""Initialize the MistralRequestValidator.

        Args:
            mode: Validation mode controlling which rules are enforced.
                Defaults to `ValidationMode.test`. See
                [`ValidationMode`][mistral_common.protocol.instruct.validator.ValidationMode]
                for the rules applied in each mode.
            image_config: Image configuration of the loaded tokenizer, or `None`
                when the tokenizer has no image encoder (in which case image
                chunks are rejected).
            audio_config: Audio configuration of the loaded tokenizer, or `None`
                when the tokenizer has no audio encoder (in which case audio
                chunks are rejected).
            special_tokens: `SpecialTokens` members present in the loaded
                tokenizer. Features requiring optional special tokens (e.g.
                `[THINK]`/`[/THINK]`, `[PREFIX]`/`[SUFFIX]`) are validated
                against this set.
        """
        self._mode = mode
        self._image_config = image_config
        self._audio_config = audio_config
        self._special_tokens = special_tokens
        self._supports_think = _THINK_SPECIAL_TOKENS.issubset(special_tokens)
        self._supports_fim = _FIM_SPECIAL_TOKENS.issubset(special_tokens)

    @property
    def mode(self) -> ValidationMode:
        r"""The validation mode this validator enforces.

        Returns:
            The ValidationMode (serving, finetuning, test, or agnostic) this
            instance was constructed with.
        """
        return self._mode

    def validate_messages(self, messages: list[UATS]) -> None:
        r"""Validate a list of messages.

        Checks message structure (alternating user/assistant, valid roles) and
        content (valid chunk types for each role, valid tool calls, etc.).

        Args:
            messages: List of message objects to validate. Each message must be
                a subclass of BaseMessage with a valid role.

        Raises:
            InvalidMessageStructureException: If message structure is invalid
                (e.g., consecutive assistant messages without intervening user message).
            InvalidUserMessageException: If a user message has invalid content.
            InvalidAssistantMessageException: If an assistant message has invalid content.
            InvalidToolMessageException: If a tool message has invalid content.
            InvalidSystemPromptException: If a system message has invalid content.
            InvalidToolCallException: If a tool call in an assistant message is invalid.

        Examples:
            >>> from mistral_common.protocol.instruct.messages import UserMessage, AssistantMessage
            >>> validator = MistralRequestValidator(
            ...     image_config=None, audio_config=None, special_tokens=frozenset()
            ... )
            >>> messages = [AssistantMessage(content="Hi"), UserMessage(content="Hello")]
            >>> validator.validate_messages(messages)
        """
        self._validate_message_list_structure(messages)
        self._validate_message_list_content(messages)

    def validate_request(self, request: InstructRequestType) -> InstructRequestType:
        r"""Validate a normalized InstructRequest.

        Performs full validation including:
        - Message list structure and content
        - Tool definitions and tool calls
        - Model settings

        Args:
            request: The normalized InstructRequest to validate.

        Returns:
            The same request object after validation.

        Raises:
            InvalidRequestException: If `request` is not a normalized
                `InstructRequest`, or if request fails validation (invalid
                messages, invalid tools, unsupported model settings, etc.).

        Examples:
            >>> from mistral_common.protocol.instruct.messages import UserMessage
            >>> from mistral_common.protocol.instruct.request import InstructRequest
            >>> validator = MistralRequestValidator(
            ...     image_config=None, audio_config=None, special_tokens=frozenset()
            ... )
            >>> request = InstructRequest(messages=[UserMessage(content="Hello")])
            >>> validated_request = validator.validate_request(request)
        """
        if not isinstance(request, InstructRequest):
            raise InvalidRequestException(
                f"validate_request expects a normalized InstructRequest, got {type(request).__name__}. "
                "Normalize the request first with InstructRequestNormalizer.from_chat_completion_request."
            )

        # Validate the messages
        self.validate_messages(request.messages)

        # Validate the tools
        self._validate_tools(request.available_tools or [])

        self._validate_model_settings(request)

        self._validate_tools_and_settings_have_user_message(request)

        return request

    def validate_fim_request(self, request: FIMRequest) -> FIMRequest:
        r"""Validate a FIM request against the tokenizer's special tokens.

        Args:
            request: The FIM request to validate.

        Returns:
            The same FIM request after validation.

        Raises:
            InvalidRequestException: If `request` is not a `FIMRequest`, or if
                `special_tokens` does not contain both `[PREFIX]` and `[SUFFIX]`.
        """
        if not isinstance(request, FIMRequest):
            raise InvalidRequestException(f"validate_fim_request expects a FIMRequest, got {type(request).__name__}.")
        if not self._supports_fim:
            missing = sorted(token.value for token in _FIM_SPECIAL_TOKENS - self._special_tokens)
            raise InvalidRequestException(
                f"FIM is not supported by this tokenizer: missing special token"
                f"{'s' if len(missing) > 1 else ''} {', '.join(missing)}."
            )
        return request

    def validate_transcription_request(self, request: TranscriptionRequest) -> TranscriptionRequest:
        r"""Validate a transcription request.

        Transcription is only supported on tokenizer versions >= v7.

        Args:
            request: The transcription request to validate.

        Returns:
            The validated transcription request.

        Raises:
            InvalidRequestException: If `request` is not a `TranscriptionRequest`.
            UnsupportedTokenizerFeatureException: Always on tokenizer versions < v7.
        """
        if not isinstance(request, TranscriptionRequest):
            raise InvalidRequestException(
                f"validate_transcription_request expects a TranscriptionRequest, got {type(request).__name__}."
            )
        raise UnsupportedTokenizerFeatureException("Transcription is not supported by this tokenizer version.")

    def validate_speech_request(self, request: SpeechRequest) -> SpeechRequest:
        r"""Validate a speech synthesis request.

        Speech synthesis is only supported on tokenizer versions >= v7.

        Args:
            request: The speech request to validate.

        Returns:
            The validated speech request.

        Raises:
            InvalidRequestException: If `request` is not a `SpeechRequest`.
            UnsupportedTokenizerFeatureException: Always on tokenizer versions < v7.
        """
        if not isinstance(request, SpeechRequest):
            raise InvalidRequestException(
                f"validate_speech_request expects a SpeechRequest, got {type(request).__name__}."
            )
        raise UnsupportedTokenizerFeatureException("Speech request is not supported by this tokenizer version.")

    def _validate_content_chunks(
        self,
        content: str | Sequence[ContentChunk] | None,
        allowed: tuple[type[ContentChunk], ...],
        role: Roles,
    ) -> None:
        r"""Validate content chunk types and loaded tokenizer capabilities.

        Checks each chunk in order, raising immediately on the first disallowed
        chunk type or chunk whose required encoder config or special tokens are
        absent from the loaded tokenizer.

        Args:
            content: Content to validate. If not a list, returns immediately.
            allowed: Tuple of ContentChunk subclasses allowed for this role and
                tokenizer version.
            role: The message role (used for both the exception class and error
                message).

        Raises:
            MistralCommonException: The role's `Invalid*` exception if `content`
                contains a disallowed chunk type or a chunk unsupported by the
                loaded tokenizer's capabilities.
        """
        if not isinstance(content, list):
            return
        exception_cls = _ROLE_EXCEPTION_CLS[role]
        for chunk in content:
            if not isinstance(chunk, allowed):
                raise exception_cls(f"Unexpected content chunk type in {role} message: {type(chunk).__name__}")
            if self._image_config is None and isinstance(chunk, (ImageChunk, ImageURLChunk)):
                raise exception_cls(
                    f"Image chunks in {role} message are not supported by this tokenizer: "
                    "no image config is configured."
                )
            if self._audio_config is None and isinstance(chunk, (AudioChunk, AudioURLChunk)):
                raise exception_cls(
                    f"Audio chunks in {role} message are not supported by this tokenizer: "
                    "no audio config is configured."
                )
            if not self._supports_think and isinstance(chunk, ThinkChunk):
                missing = sorted(token.value for token in _THINK_SPECIAL_TOKENS - self._special_tokens)
                raise exception_cls(
                    f"Thinking chunks in {role} message are not supported by this tokenizer: "
                    f"missing special token{'s' if len(missing) > 1 else ''} {', '.join(missing)}."
                )

    def _validate_function(self, function: Function) -> None:
        r"""Check that the function schema and name are valid.

        The schema must be a valid JSON Schema (Draft 7) and the name must
        match `TOOL_NAME_REGEX` (`^(?!.*\.\.)[a-zA-Z0-9_.-]{1,256}$`).

        Raises:
            InvalidToolSchemaException: If the parameters schema is not valid JSON Schema.
            InvalidToolException: If the function name is invalid.
        """
        try:
            validate_json_schema_by_draft7(value=function.parameters)
        except ValueError:
            raise InvalidToolSchemaException("Invalid tool schema: must be a valid Draft 7 JSON Schema.") from None

        if not _TOOL_NAME_PATTERN.match(function.name):
            raise InvalidToolException(_INVALID_TOOL_NAME_MESSAGE)

    def _validate_tools(self, tools: list[Tool]) -> None:
        r"""Check that every tool's function schema and name are valid.

        Raises:
            InvalidToolSchemaException: If any tool's parameters schema is not
                valid JSON Schema.
            InvalidToolException: If any tool's function name is invalid.
        """

        for tool in tools:
            self._validate_function(tool.function)

    def _validate_user_message(self, message: UserMessageType) -> None:
        self._validate_user_content_chunks(message.content)

    def _validate_user_content_chunks(self, content: str | Sequence[ContentChunk] | None) -> None:
        r"""v1/v2 user messages accept text content only (image >= v3, audio >= v7)."""
        self._validate_content_chunks(content=content, allowed=(TextChunk,), role=Roles.user)

    def _validate_assistant_content_chunks(self, content: str | Sequence[ContentChunk] | None) -> None:
        r"""Pre-v13 assistant messages accept text content only."""
        self._validate_content_chunks(content=content, allowed=(TextChunk,), role=Roles.assistant)

    def _validate_system_content_chunks(self, content: str | Sequence[ContentChunk] | None) -> None:
        r"""v1-v3 system messages accept text content only."""
        self._validate_content_chunks(content=content, allowed=(TextChunk,), role=Roles.system)

    def _validate_tool_content_chunks(self, content: str | Sequence[ContentChunk] | None) -> None:
        r"""Pre-v15 tool messages accept text content only."""
        self._validate_content_chunks(content=content, allowed=(TextChunk,), role=Roles.tool)

    def _validate_tool_message_name(self, message: ToolMessageType) -> None:
        r"""Check that a tool message's optional name is valid.

        Raises:
            InvalidToolMessageException: If the optional tool name is set but
                does not match `TOOL_NAME_REGEX`
                (`^(?!.*\.\.)[a-zA-Z0-9_.-]{1,256}$`).
        """
        if message.name is not None and not _TOOL_NAME_PATTERN.match(message.name):
            raise InvalidToolMessageException(_INVALID_TOOL_NAME_MESSAGE)

    def _validate_tool_message(self, message: ToolMessageType) -> None:
        r"""Check that a tool message's name, content chunks, and ID are valid.

        Raises:
            InvalidToolMessageException: If the optional tool name is set but
                does not match `TOOL_NAME_REGEX`, or content chunks are not text.
        """
        self._validate_tool_content_chunks(message.content)
        self._validate_tool_message_name(message)
        self._validate_tool_message_id(message)

    def _validate_tool_message_id(self, message: ToolMessageType) -> None:
        return

    def _validate_system_message(self, message: SystemMessageType) -> None:
        r"""Check that a system message has content and valid content chunks.

        Raises:
            InvalidSystemPromptException: If content is `None` or contains
                non-text chunks.
        """
        if message.content is None:
            raise InvalidSystemPromptException("System prompt must have content")
        self._validate_system_content_chunks(message.content)

    def _validate_function_call(self, function_call: FunctionCall) -> None:
        r"""Check that a function call's name is valid.

        Raises:
            InvalidFunctionCallException: If the name does not match
                `TOOL_NAME_REGEX` (`^(?!.*\.\.)[a-zA-Z0-9_.-]{1,256}$`).
        """
        if not _TOOL_NAME_PATTERN.match(function_call.name):
            raise InvalidFunctionCallException(_INVALID_TOOL_NAME_MESSAGE)

    def _validate_tool_call(self, tool_call: ToolCall, is_last_message: bool) -> None:
        r"""Check that a tool call has a valid function call.

        Raises:
            InvalidFunctionCallException: If the function call's name is invalid.
        """

        self._validate_function_call(tool_call.function)

    def _validate_assistant_message(self, message: AssistantMessageType, is_last_message: bool = False) -> None:
        r"""Check that an assistant message's content, tool calls, and prefix are valid.

        Content and `tool_calls` are mutually exclusive unless
        `_allow_tool_call_and_content` is `True`. Tool calls are each validated.
        In finetuning mode, FinetuningAssistantMessage weights must be 0 or 1.
        A prefix message must be the last message in the conversation.

        Args:
            message: The assistant message to validate.
            is_last_message: `True` if this is the last message of the conversation,
                required to allow `prefix=True`.

        Raises:
            InvalidAssistantMessageException: If content and `tool_calls` are both
                present or both absent, a tool call is invalid, the weight is
                invalid, or `prefix=True` on a non-last message.
        """

        self._validate_assistant_content_chunks(message.content)

        # Validate that the message has either text or tool_calls
        # but not both and not neither.
        if (not self._allow_tool_call_and_content) and (bool(message.content) == bool(message.tool_calls)):
            raise InvalidAssistantMessageException(
                "Assistant message must have either content or tool_calls, but not both."
            )
        if not message.content and not message.tool_calls:
            raise InvalidAssistantMessageException(
                "Assistant message must have either content or tool_calls, but not none."
            )

        # If we have tool calls, validate them
        if message.tool_calls is not None:
            # Validate that the tool calls are valid
            for tool_call in message.tool_calls:
                self._validate_tool_call(tool_call, is_last_message=is_last_message)

        if self._mode in {ValidationMode.finetuning, ValidationMode.agnostic} and isinstance(
            message, FinetuningAssistantMessage
        ):
            if message.weight is not None and message.weight not in [0, 1]:
                raise InvalidAssistantMessageException("Assistant message weight must be either 0 or 1")

        if message.prefix:
            if not is_last_message:
                raise InvalidAssistantMessageException("Assistant message with prefix True must be last message")
            # note: an assistant message with neither content nor tool_calls is rejected above.

    def _validate_tool_calls_followed_by_tool_messages(self, messages: list[UATS]) -> None:
        r"""Check that every tool call is followed by a matching tool message.

        Each assistant message's `tool_calls` must be answered by exactly as many
        tool messages before the next assistant message. In serving mode the
        counts must balance exactly; in finetuning mode extra tool responses
        are rejected but missing ones are tolerated.

        Raises:
            InvalidMessageStructureException: If tool calls and tool messages
                do not match up per the active mode's rule.
        """
        expected_tool_messages = 0
        for message in messages:
            if message.role == Roles.tool:
                expected_tool_messages -= 1
            elif message.role == Roles.assistant:
                # if we have an assistant message and we have not received all the function calls
                # we need to raise an exception
                if expected_tool_messages != 0:
                    raise InvalidMessageStructureException("Not the same number of function calls and responses")

                if message.tool_calls is not None:
                    # Validate that the number of function calls and responses are the same
                    expected_tool_messages = len(message.tool_calls)

        match self._mode:
            case ValidationMode.serving:
                if expected_tool_messages != 0:
                    raise InvalidMessageStructureException("Not the same number of function calls and responses")
            case ValidationMode.finetuning:
                if expected_tool_messages < 0:
                    raise InvalidMessageStructureException("More tool responses than tool calls")
            case ValidationMode.test | ValidationMode.agnostic:
                pass
            case _:
                assert_never(self._mode)

    def _validate_message_order(self, messages: list[UATS]) -> None:
        r"""Check that consecutive roles are in a valid sequence.

        Allowed transitions: system can be followed by user/assistant/system,
        user by assistant/system/user, assistant by assistant/user/tool, and
        tool by assistant/tool/user.

        Raises:
            InvalidMessageStructureException: If a message's role does not
                follow a valid transition from the previous role.
        """
        previous_role = None
        for message in messages:
            current_role = message.role

            if previous_role is not None:
                if previous_role == Roles.system:
                    expected_roles = {Roles.user, Roles.assistant, Roles.system}
                elif previous_role == Roles.user:
                    expected_roles = {Roles.assistant, Roles.system, Roles.user}
                elif previous_role == Roles.assistant:
                    expected_roles = {Roles.assistant, Roles.user, Roles.tool}
                elif previous_role == Roles.tool:
                    expected_roles = {Roles.assistant, Roles.tool, Roles.user}
                else:
                    assert_never(previous_role)

                if current_role not in expected_roles:
                    error = f"Unexpected role '{current_role}' after role '{previous_role}'"
                    if current_role == Roles.tool and previous_role == Roles.user:
                        error += (
                            ": tool messages must come right after the assistant message that made the tool calls "
                            "(or after another tool message). Send all tool results first, then any user message."
                        )
                    raise InvalidMessageStructureException(error)

            previous_role = current_role

    def _validate_last_message(self, message: UATS) -> None:
        r"""Check that the last message's role is valid for the mode.

        In finetuning mode the last message must be an assistant without
        `prefix=True`. In other modes it must be a user or tool message, or an
        assistant message with `prefix=True` (continuation). In agnostic mode,
        no pipeline-specific final-role rule is enforced.

        Raises:
            InvalidMessageStructureException: If the last message's role or
                prefix is invalid for the mode.
        """

        match self._mode:
            case ValidationMode.agnostic:
                return
            case ValidationMode.finetuning:
                last_message_role = message.role
                if last_message_role != Roles.assistant:
                    raise InvalidMessageStructureException(
                        f"Expected last role Assistant for finetuning but got {last_message_role}"
                    )
                if isinstance(message, AssistantMessage) and message.prefix:
                    raise InvalidMessageStructureException("Cannot continue final message in finetuning mode")
            case ValidationMode.serving | ValidationMode.test:
                bad_assistant = isinstance(message, AssistantMessage) and not message.prefix
                bad_role = message.role not in {Roles.user, Roles.tool}
                if bad_assistant and bad_role:
                    raise InvalidMessageStructureException(
                        f"Expected last role User or Tool (or Assistant with prefix) for serving but got {message.role}"
                    )
            case _:
                assert_never(self._mode)

    def _validate_message_list_structure(self, messages: list[UATS]) -> None:
        r"""Check the overall structure of the conversation.

        The conversation must have at least one message; a single message must
        be a user or system message; the first message cannot be a tool
        message; and message order, last-message role, and tool call/result
        pairing are all validated.

        Raises:
            InvalidMessageStructureException: If the conversation is empty,
            is a single non-user/system message, starts with a tool message,
            or violates message order or tool call pairing rules.
        """

        if len(messages) == 0:
            raise InvalidMessageStructureException("Conversation must have at least one message")

        # If we have one message it must be a user or a system message
        if len(messages) == 1:
            if messages[0].role not in {Roles.user, Roles.system}:
                raise InvalidMessageStructureException("Conversation must start with a user message or system message")
        # A tool message answers an assistant tool call, so it cannot come first
        elif messages[0].role == Roles.tool:
            raise InvalidMessageStructureException("Conversation must start with a user message or system message")

        # Always check the last message if in fine-tuning mode
        if self._mode == ValidationMode.finetuning or len(messages) > 1:
            self._validate_last_message(messages[-1])

        self._validate_message_order(messages)
        self._validate_tool_calls_followed_by_tool_messages(messages)

    def _validate_message_list_content(self, messages: list[UATS]) -> None:
        r"""Check each message's content according to its role.

        Dispatches to the per-role validators (`_validate_user_message`,
        `_validate_assistant_message`, `_validate_tool_message`,
        `_validate_system_message`).

        Raises:
            InvalidRequestException: If a message has an unsupported role.
            MistralCommonException: Subclasses raised by the per-role validators.
        """

        for idx, message in enumerate(messages):
            if message.role == Roles.user:
                self._validate_user_message(message)
            elif message.role == Roles.assistant:
                self._validate_assistant_message(message, is_last_message=idx == len(messages) - 1)
            elif message.role == Roles.tool:
                self._validate_tool_message(message)
            elif message.role == Roles.system:
                self._validate_system_message(message)
            else:
                raise InvalidRequestException(f"Unsupported message type {type(message)}")

    def _validate_model_settings(self, request: InstructRequestType) -> None:
        if (reasoning_effort := request.settings.reasoning_effort) is not None:
            raise InvalidRequestException(f"{reasoning_effort=} is not supported for this model")

    def _validate_tools_and_settings_have_user_message(self, request: InstructRequestType) -> None:
        r"""Check that tools and model settings have a user message to encode with.

        Available tools and model settings are encoded as part of a user
        message, so a conversation without one (for example a system-only or
        assistant-prefix continuation request on tokenizer versions that keep
        system messages in-band) would silently drop them from the tokenized
        request.

        Args:
            request: The normalized request to validate.

        Raises:
            InvalidRequestException: If `available_tools` is non-empty or
                `settings` is non-default and no message has the user role.
        """
        features: list[str] = []
        if request.available_tools:
            features.append("available_tools")
        if request.settings != ModelSettings.none():
            features.append("model settings")
        if features and not any(message.role == Roles.user for message in request.messages):
            raise InvalidRequestException(
                f"Request with {' and '.join(features)} must contain at least one user message: "
                "tools and model settings are encoded with a user message and would otherwise "
                "not appear in the tokenized request."
            )


class MistralRequestValidatorV3(MistralRequestValidator):
    r"""Validator for v3 Mistral requests.

    This validator adds additional validation for tool call IDs.

    Examples:
        >>> validator = MistralRequestValidatorV3(
        ...     image_config=None, audio_config=None, special_tokens=frozenset()
        ... )
    """

    def _validate_user_content_chunks(self, content: str | Sequence[ContentChunk] | None) -> None:
        r"""v3 user messages accept text and image chunks (audio >= v7)."""
        self._validate_content_chunks(
            content=content,
            allowed=(TextChunk, ImageChunk, ImageURLChunk),
            role=Roles.user,
        )

    def _validate_tool_message_id(self, message: ToolMessageType) -> None:
        r"""Check that a tool message's call ID is defined.

        Raises:
            InvalidRequestException: If the tool call ID is None.
        """
        if message.tool_call_id is None:
            raise InvalidRequestException("Tool call id has to be defined.")

        if not _TOOL_CALL_ID_REGEX.match(message.tool_call_id):
            raise InvalidToolMessageException("Tool call id must be a-z, A-Z, 0-9, with a length of 9.")

    def _validate_tool_call_id(self, tool_call: ToolCall, is_last_message: bool) -> None:
        r"""Check that a tool call ID is valid for the mode.

        The "null" ID is only allowed for the last assistant message in
        finetuning or agnostic mode. All other IDs must match `^[a-zA-Z0-9]{9}$`.

        Args:
            tool_call: The tool call whose ID is validated.
            is_last_message: `True` if the parent message is the last message of
                the conversation.

        Raises:
            InvalidFunctionCallException: If the ID is "null" in a context that
                does not allow it, or the ID does not match the expected format.
        """
        if tool_call.id == _NULL_TOOL_CALL_ID:
            match self._mode:
                case ValidationMode.finetuning | ValidationMode.agnostic:
                    if not is_last_message:
                        raise InvalidFunctionCallException(
                            "Tool call id of assistant message that is not last has to be defined in "
                            f"{self._mode.value} mode."
                        )
                    return
                case ValidationMode.serving:
                    raise InvalidFunctionCallException("Tool call id has to be defined in serving mode.")
                case _:
                    raise InvalidFunctionCallException(
                        f"Tool call id '{_NULL_TOOL_CALL_ID}' is only allowed for the last assistant message "
                        "in finetuning mode."
                    )

        if not _TOOL_CALL_ID_REGEX.match(tool_call.id):
            raise InvalidFunctionCallException("Tool call id must be a-z, A-Z, 0-9, with a length of 9.")

    def _validate_tool_call(self, tool_call: ToolCall, is_last_message: bool) -> None:
        self._validate_tool_call_id(tool_call, is_last_message=is_last_message)
        self._validate_function_call(tool_call.function)

    def _validate_last_message(self, message: UATS) -> None:
        super()._validate_last_message(message)

        if self._mode == ValidationMode.finetuning:
            # in finetuning mode it has to be an assistant message
            # as checked by parent `_validate_last_message`
            if message.tool_calls is not None:
                for tool_call in message.tool_calls:
                    self._validate_tool_call(tool_call, is_last_message=True)


class MistralRequestValidatorV5(MistralRequestValidatorV3):
    r"""Validator for v5 Mistral requests.

    This validator allows for both tool calls and content in the assistant message.

    Note:
        For requests containing audio, this validator ensures that no system prompt is present.

    Examples:
        >>> validator = MistralRequestValidatorV5(
        ...     image_config=None, audio_config=None, special_tokens=frozenset()
        ... )
    """

    _allow_tool_call_and_content: bool = True

    def _validate_user_content_chunks(self, content: str | Sequence[ContentChunk] | None) -> None:
        r"""v7+ user messages accept text, image and audio chunks."""
        self._validate_content_chunks(
            content=content,
            allowed=(TextChunk, ImageChunk, ImageURLChunk, AudioChunk, AudioURLChunk),
            role=Roles.user,
        )

    def _validate_system_content_chunks(self, content: str | Sequence[ContentChunk] | None) -> None:
        r"""v7/v11 system messages accept text and audio chunks."""
        self._validate_content_chunks(content=content, allowed=(TextChunk, AudioChunk), role=Roles.system)

    def _validate_system_prompt_and_audio(self, messages: list[UATS]) -> None:
        r"""Validates that system prompts and audio chunks are not used together prior to v13."""

        def _is_system(message: UATS) -> bool:
            return isinstance(message, SystemMessage)

        def _has_audio(message: UATS) -> bool:
            return (
                isinstance(message, UserMessage)
                and isinstance(message.content, list)
                and any(isinstance(chunk, (AudioChunk, AudioURLChunk)) for chunk in message.content)
            )

        has_sp = any(_is_system(message=message) for message in messages)
        has_sp_and_audio = has_sp and any(_has_audio(message=message) for message in messages)

        if has_sp_and_audio:
            sp_indexes = [i for i, message in enumerate(messages) if _is_system(message=message)]
            audio_indexes = [i for i, message in enumerate(messages) if _has_audio(message=message)]
            raise InvalidMessageStructureException(
                f"Found system messages at indexes {sp_indexes} and audio chunks in messages at indexes {audio_indexes}"
                ". This is not allowed prior to the tokenizer version 13."
            )

    def _validate_message_list_structure(self, messages: list[UATS]) -> None:
        super()._validate_message_list_structure(messages=messages)
        self._validate_system_prompt_and_audio(messages)

    def validate_transcription_request(self, request: TranscriptionRequest) -> TranscriptionRequest:
        r"""Validate a transcription request against the tokenizer's audio config and special tokens.

        Args:
            request: The transcription request to validate.

        Returns:
            The validated transcription request.

        Raises:
            InvalidRequestException: If `request` is not a `TranscriptionRequest`,
                `transcription_format` is invalid, or `streaming` / `audio`
                parameters are incompatible with `transcription_format`.
            UnsupportedTokenizerFeatureException: If `audio_config` is `None` or
                required transcription special tokens are absent.
        """
        if not isinstance(request, TranscriptionRequest):
            raise InvalidRequestException(
                f"validate_transcription_request expects a TranscriptionRequest, got {type(request).__name__}."
            )
        if self._audio_config is None:
            raise UnsupportedTokenizerFeatureException(
                "This tokenizer does not provide an audio encoder for transcription."
            )
        transcription_format = self._audio_config.transcription_format
        if transcription_format == TranscriptionFormat.INSTRUCT:
            if request.streaming != StreamingMode.DISABLED:
                raise InvalidRequestException(
                    f"Instruct transcription requires streaming mode DISABLED, got {request.streaming.upper()}."
                )
            if SpecialTokens.transcribe not in self._special_tokens:
                raise UnsupportedTokenizerFeatureException(
                    "This tokenizer does not provide the TRANSCRIBE marker required for transcription."
                )
            if SpecialTokens.begin_audio not in self._special_tokens:
                raise UnsupportedTokenizerFeatureException(
                    "Audio encoder does not provide the begin_audio marker required for transcription."
                )
            if SpecialTokens.audio not in self._special_tokens:
                raise UnsupportedTokenizerFeatureException(
                    "Audio encoder does not provide the audio marker required for transcription."
                )
        elif transcription_format == TranscriptionFormat.STREAMING:
            if request.streaming not in {StreamingMode.OFFLINE, StreamingMode.ONLINE}:
                raise InvalidRequestException(
                    f"Streaming transcription requires mode OFFLINE or ONLINE, got {request.streaming.upper()}."
                )
            if SpecialTokens.streaming_pad not in self._special_tokens:
                raise UnsupportedTokenizerFeatureException(
                    "Audio encoder does not provide the streaming_pad marker required for transcription."
                )
            if request.streaming == StreamingMode.ONLINE and request.audio:
                raise InvalidRequestException(
                    "Online streaming transcription requests must not contain audio: pass empty audio, "
                    "the audio is streamed separately."
                )
        else:
            raise InvalidRequestException(
                f"Transcription format should be one of 'instruct', 'streaming', got {transcription_format=}."
            )
        return request

    def validate_speech_request(self, request: SpeechRequest) -> SpeechRequest:
        r"""Validate a speech synthesis request against the tokenizer's audio config and special tokens.

        Args:
            request: The speech request to validate.

        Returns:
            The validated speech request.

        Raises:
            InvalidRequestException: If `request` is not a `SpeechRequest`,
                neither `ref_audio` nor `voice` is provided, or `voice` is unknown.
            UnsupportedTokenizerFeatureException: If `audio_config` is `None`,
                preset voices are unconfigured when `voice` is requested without
                `ref_audio`, or required speech special tokens are absent.
        """
        if not isinstance(request, SpeechRequest):
            raise InvalidRequestException(
                f"validate_speech_request expects a SpeechRequest, got {type(request).__name__}."
            )
        if self._audio_config is None:
            raise UnsupportedTokenizerFeatureException("This tokenizer does not provide an audio encoder for speech.")
        if request.ref_audio is None and request.voice is None:
            raise InvalidRequestException("Either audio or voice must be defined to encode speech.")
        if request.ref_audio is None:
            if self._audio_config.voice_num_audio_tokens is None:
                raise UnsupportedTokenizerFeatureException(
                    "Preset voices are not configured for this audio configuration."
                )
            if request.voice not in self._audio_config.voice_num_audio_tokens:
                raise InvalidRequestException(
                    f"Unknown voice, expected one of {list(self._audio_config.voice_num_audio_tokens)}."
                )
        if SpecialTokens.begin_audio not in self._special_tokens:
            raise UnsupportedTokenizerFeatureException(
                "Audio encoder does not provide the begin_audio marker required for speech."
            )
        if SpecialTokens.audio not in self._special_tokens:
            raise UnsupportedTokenizerFeatureException(
                "Audio encoder does not provide the audio marker required for speech."
            )
        if SpecialTokens.text_to_audio not in self._special_tokens:
            raise UnsupportedTokenizerFeatureException(
                "This tokenizer does not provide the text_to_audio marker required for speech."
            )
        if SpecialTokens.audio_to_text not in self._special_tokens:
            raise UnsupportedTokenizerFeatureException(
                "This tokenizer does not provide the audio_to_text marker required for speech."
            )
        return request


class MistralRequestValidatorV13(MistralRequestValidatorV5):
    r"""Validator for v13 Mistral requests.

    This validator extends v5 functionality by:
    - Allowing thinking chunks in assistant and system messages.
    - Allowing system prompts with audio chunks.
    - Adding ID-based tool call/result pairing validation.
    - Requiring non-empty tool call IDs other than `'null'`.
    - Skipping tool message name validation and validating function call names
      only in finetuning mode.
    """

    def _validate_assistant_content_chunks(self, content: str | Sequence[ContentChunk] | None) -> None:
        r"""v13+ assistant messages accept text and thinking chunks."""
        self._validate_content_chunks(content=content, allowed=(TextChunk, ThinkChunk), role=Roles.assistant)

    def _validate_system_content_chunks(self, content: str | Sequence[ContentChunk] | None) -> None:
        r"""v13 system messages accept text, audio and thinking chunks."""
        self._validate_content_chunks(content=content, allowed=(TextChunk, AudioChunk, ThinkChunk), role=Roles.system)

    def _validate_system_prompt_and_audio(self, messages: list[UATS]) -> None:
        r"""Allow system prompts and audio chunks to coexist."""
        return

    def _validate_tool_calls_followed_by_tool_messages(self, messages: list[UATS]) -> None:
        r"""Check tool call/result pairing by ID.

        Extends the base check with ID-level rules: tool results must reference
        pending call IDs without duplicates, and IDs must be unique within an
        assistant message.

        Raises:
            InvalidMessageStructureException: If tool calls and tool messages
                do not pair up by ID per the active mode's rule, or IDs are
                duplicated or unexpected.
        """
        expected_tool_ids: set[str] = set()
        observed_tool_ids: set[str] = set()
        for message in messages:
            if message.role == Roles.tool:
                tool_call_id = message.tool_call_id
                if tool_call_id in observed_tool_ids:
                    raise InvalidMessageStructureException("Duplicate tool call id in tool results")
                if tool_call_id not in expected_tool_ids:
                    raise InvalidMessageStructureException("Unexpected tool call id in tool results")
                observed_tool_ids.add(tool_call_id)

            elif message.role == Roles.assistant:
                # if we have an assistant message and we have not received all the function calls
                # we need to raise an exception
                if len(expected_tool_ids) != len(observed_tool_ids):
                    raise InvalidMessageStructureException("Not the same number of function calls and responses")

                expected_tool_ids.clear()
                observed_tool_ids.clear()
                if message.tool_calls is not None:
                    # Validate that the number of function calls and ids are the same
                    for tool_call in message.tool_calls:
                        if tool_call.id in expected_tool_ids:
                            raise InvalidMessageStructureException("Duplicate tool call id in assistant message")
                        expected_tool_ids.add(tool_call.id)

        match self._mode:
            case ValidationMode.serving:
                if len(expected_tool_ids) != len(observed_tool_ids):
                    raise InvalidMessageStructureException("Not the same number of function calls and responses")
            case ValidationMode.finetuning | ValidationMode.agnostic:
                if len(expected_tool_ids) < len(observed_tool_ids):
                    raise InvalidMessageStructureException("More tool responses than tool calls")
            case ValidationMode.test:
                pass
            case _:
                assert_never(self._mode)

    def _validate_tool_message_name(self, message: ToolMessageType) -> None:
        r"""Skip tool message name validation for v13+."""
        pass

    def _validate_tool_message_id(self, message: ToolMessageType) -> None:
        if not message.tool_call_id or message.tool_call_id == _NULL_TOOL_CALL_ID:
            raise InvalidToolMessageException(_INVALID_TOOL_CALL_ID_MESSAGE)

    def _validate_tool_call_id(self, tool_call: ToolCall, is_last_message: bool) -> None:
        if not tool_call.id or tool_call.id == _NULL_TOOL_CALL_ID:
            raise InvalidFunctionCallException(_INVALID_TOOL_CALL_ID_MESSAGE)

    def _validate_tool_call(self, tool_call: ToolCall, is_last_message: bool) -> None:
        r"""Validate tool call ID, and validate function call name only in finetuning mode."""
        self._validate_tool_call_id(tool_call, is_last_message=is_last_message)
        if self._mode == ValidationMode.finetuning:
            self._validate_function_call(tool_call.function)


class MistralRequestValidatorV15(MistralRequestValidatorV13):
    r"""Validator for v15 Mistral requests."""

    def _validate_system_content_chunks(self, content: str | Sequence[ContentChunk] | None) -> None:
        r"""v15 system messages accept text and audio but reject thinking chunks."""
        self._validate_content_chunks(content=content, allowed=(TextChunk, AudioChunk), role=Roles.system)

    def _validate_tool_content_chunks(self, content: str | Sequence[ContentChunk] | None) -> None:
        r"""v15 tool messages accept text, image, and audio chunks (no thinking)."""
        self._validate_content_chunks(
            content=content,
            allowed=(TextChunk, ImageChunk, ImageURLChunk, AudioChunk, AudioURLChunk),
            role=Roles.tool,
        )

    def _validate_model_settings(self, request: InstructRequestType) -> None:
        pass


def get_validator(
    version: TokenizerVersion,
    mode: ValidationMode,
    *,
    image_config: ImageConfig | None,
    audio_config: AudioConfig | None,
    special_tokens: frozenset[SpecialTokens],
) -> MistralRequestValidator:
    r"""Get the appropriate validator for a given tokenizer version and validation mode.

    The validator version matches the tokenizer version and enforces the
    content chunk types, tool call ID rules, model settings, and loaded
    tokenizer capabilities supported by that version. Requests referencing
    media or special-token features absent from the loaded tokenizer are
    rejected with `Invalid*` exceptions.

    Args:
        version: The tokenizer version the validator should match.
        mode: The validation mode (serving, finetuning, test, or agnostic)
            controlling which constraints are enforced.
        image_config: Image configuration of the loaded tokenizer, or `None`
            when the tokenizer has no image encoder (in which case image chunks
            are rejected).
        audio_config: Audio configuration of the loaded tokenizer, or `None`
            when the tokenizer has no audio encoder (in which case audio chunks
            are rejected).
        special_tokens: `SpecialTokens` members supported by the loaded
            tokenizer.

    Returns:
        The validator instance appropriate for the version, mode, and capabilities.
    """
    validator: MistralRequestValidator
    match version:
        case TokenizerVersion.v1 | TokenizerVersion.v2:
            validator = MistralRequestValidator(
                mode=mode,
                image_config=image_config,
                audio_config=audio_config,
                special_tokens=special_tokens,
            )
        case TokenizerVersion.v3:
            validator = MistralRequestValidatorV3(
                mode=mode,
                image_config=image_config,
                audio_config=audio_config,
                special_tokens=special_tokens,
            )
        case TokenizerVersion.v7 | TokenizerVersion.v11:
            validator = MistralRequestValidatorV5(
                mode=mode,
                image_config=image_config,
                audio_config=audio_config,
                special_tokens=special_tokens,
            )
        case TokenizerVersion.v13:
            validator = MistralRequestValidatorV13(
                mode=mode,
                image_config=image_config,
                audio_config=audio_config,
                special_tokens=special_tokens,
            )
        case TokenizerVersion.v15:
            validator = MistralRequestValidatorV15(
                mode=mode,
                image_config=image_config,
                audio_config=audio_config,
                special_tokens=special_tokens,
            )
        case _:
            assert_never(f"Unsupported tokenizer version: {version}")

    return validator
