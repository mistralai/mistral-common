r"""Unit tests for `mistral_common.protocol.instruct.validator`.

Migrated from the legacy `tests/validation/` modules and parametrized across
every supported tokenizer version: each behavior is proven through
`_make_validator(version, mode)` on all of v1, v2, v3, v7, v11, v13 and v15, with
the per-version expectation derived from the documented validator dispatch
(base for v1/v2, V3 for v3, V5 for v7, V11 for v11, V13 for v13, V15 for v15).

Every candidate message is constructed before the validator is called, so a
rejection always comes from the validator rule under test and never from
message/request construction.
"""

import re
from collections.abc import Callable
from typing import Any

import pytest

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
    UnsupportedTokenizerFeatureException,
)
from mistral_common.protocol.fim.request import FIMRequest
from mistral_common.protocol.instruct.chunk import (
    AudioChunk,
    AudioURLChunk,
    ThinkChunk,
)
from mistral_common.protocol.instruct.messages import (
    AssistantMessage,
    ChatMessage,
    FinetuningAssistantMessage,
    Roles,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.normalize import get_normalizer
from mistral_common.protocol.instruct.request import (
    ChatCompletionRequest,
    InstructRequest,
    ModelSettings,
    ReasoningEffort,
)
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
from mistral_common.protocol.instruct.validator import (
    MistralRequestValidator,
    MistralRequestValidatorV3,
    MistralRequestValidatorV5,
    MistralRequestValidatorV13,
    MistralRequestValidatorV15,
    ValidationMode,
    get_validator,
)
from mistral_common.protocol.speech.request import SpeechRequest
from mistral_common.protocol.transcription.request import StreamingMode, TranscriptionRequest
from mistral_common.tokens.tokenizers.audio import AudioConfig, AudioSpectrogramConfig, TranscriptionFormat
from mistral_common.tokens.tokenizers.base import (
    MediaEncodingPolicy,
    SpecialTokenPolicy,
    SpecialTokens,
    TokenizerVersion,
)
from mistral_common.tokens.tokenizers.image import ImageConfig
from mistral_common.tokens.tokenizers.instruct import (
    InstructTokenizerV1,
    InstructTokenizerV2,
    InstructTokenizerV3,
    InstructTokenizerV7,
    InstructTokenizerV11,
    InstructTokenizerV13,
    InstructTokenizerV15,
)
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.tokens.tokenizers.model_settings_builder import ModelSettingsBuilder
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
from tests.fixtures.audio import get_dummy_audio_chunk, get_dummy_audio_url_chunk
from tests.fixtures.chunks import get_content_chunks
from tests.integration.chat_recipes import build_tool_call_messages, build_user_content_request
from tests.utils.special_tokens import get_special_tokens, quick_vocab

_Messages = list[UserMessage | AssistantMessage | SystemMessage | ToolMessage]

_ALL_VERSIONS = list(TokenizerVersion)
_PRE_V3_VERSIONS = [version for version in _ALL_VERSIONS if version < TokenizerVersion.v3]
_V3_UP_TO_V11_VERSIONS = [
    version for version in _ALL_VERSIONS if TokenizerVersion.v3 <= version <= TokenizerVersion.v11
]
_PRE_V7_VERSIONS = [version for version in _ALL_VERSIONS if version < TokenizerVersion.v7]
_V7_UP_TO_V11_VERSIONS = [
    version for version in _ALL_VERSIONS if TokenizerVersion.v7 <= version <= TokenizerVersion.v11
]
_V7_AND_LATER_VERSIONS = [version for version in _ALL_VERSIONS if version >= TokenizerVersion.v7]
_PRE_V13_VERSIONS = [version for version in _ALL_VERSIONS if version < TokenizerVersion.v13]
_POST_V13_VERSIONS = [version for version in _ALL_VERSIONS if version >= TokenizerVersion.v13]
_PRE_V15_VERSIONS = [version for version in _ALL_VERSIONS if version < TokenizerVersion.v15]


def _user_convo(content: "str | list[Any]") -> _Messages:
    return [UserMessage(content=content)]


def _assistant_convo(content: "str | list[Any]") -> _Messages:
    return [UserMessage(content="hi"), AssistantMessage(content=content), UserMessage(content="next")]


def _system_convo(content: "str | list[Any]") -> _Messages:
    return [SystemMessage(content=content), UserMessage(content="hi")]


def _tool_convo(content: "str | list[Any]") -> _Messages:
    return [
        UserMessage(content="hi"),
        AssistantMessage(tool_calls=[ToolCall(function=FunctionCall(name="fn", arguments="{}"), id="test12345")]),
        ToolMessage(content=content, tool_call_id="test12345"),
    ]


# Per-version chunk allow-lists, mirroring the validator dispatch: base allows
# text only; v3 adds image chunks to user messages; v7 (V5) and v11 add audio
# to user and system; v13 adds think to assistant and system; v15 drops the
# tool content check and removes think from system.
def _user_chunk_allowed(version: TokenizerVersion, chunk_name: str) -> bool:
    if chunk_name == "text":
        return True
    if chunk_name in ("image", "image_url"):
        return version >= TokenizerVersion.v3
    return version >= TokenizerVersion.v7


def _system_chunk_allowed(version: TokenizerVersion, chunk_name: str) -> bool:
    if chunk_name == "text":
        return True
    if chunk_name == "audio":
        return version >= TokenizerVersion.v7
    return version == TokenizerVersion.v13


def _assistant_chunk_allowed(version: TokenizerVersion, chunk_name: str) -> bool:
    if chunk_name == "text":
        return True
    return version >= TokenizerVersion.v13


def _tool_chunk_allowed(version: TokenizerVersion, chunk_name: str) -> bool:
    if chunk_name == "text":
        return True
    return version == TokenizerVersion.v15


_ROLE_CHUNKS: dict[str, tuple[str, ...]] = {
    "user": ("text", "image", "image_url", "audio", "audio_url"),
    "system": ("text", "audio", "think"),
    "assistant": ("text", "think"),
    "tool": ("text", "image", "image_url", "audio", "audio_url"),
}


@pytest.fixture(params=_ALL_VERSIONS, ids=lambda version: version.value)
def version(request: pytest.FixtureRequest) -> TokenizerVersion:
    param = request.param
    assert isinstance(param, TokenizerVersion)
    return param


def _dummy_image_config() -> ImageConfig:
    return ImageConfig(image_patch_size=14, max_image_size=1024)


def _dummy_audio_config(
    *,
    transcription_format: TranscriptionFormat = TranscriptionFormat.INSTRUCT,
    voice_num_audio_tokens: dict[str, int] | None = None,
) -> AudioConfig:
    if transcription_format == TranscriptionFormat.STREAMING:
        return AudioConfig(
            sampling_rate=16_000,
            frame_rate=12.5,
            encoding_config=AudioSpectrogramConfig(num_mel_bins=128, hop_length=160, window_size=400),
            transcription_format=TranscriptionFormat.STREAMING,
            transcription_delay_ms=480.0,
            streaming_look_ahead_ms=2.5,
            streaming_look_back_ms=52.5,
            streaming_n_left_pad_tokens=16,
            voice_num_audio_tokens=voice_num_audio_tokens,
        )
    return AudioConfig(
        sampling_rate=16_000,
        frame_rate=12.5,
        encoding_config=AudioSpectrogramConfig(num_mel_bins=128, hop_length=160, window_size=400),
        transcription_format=transcription_format,
        voice_num_audio_tokens=voice_num_audio_tokens,
    )


def _make_validator(version: TokenizerVersion, mode: ValidationMode) -> MistralRequestValidator:
    return get_validator(
        version=version,
        mode=mode,
        image_config=_dummy_image_config(),
        audio_config=_dummy_audio_config(),
        special_tokens=frozenset(SpecialTokens),
    )


@pytest.fixture
def validator_serving(version: TokenizerVersion) -> MistralRequestValidator:
    return _make_validator(version=version, mode=ValidationMode.serving)


@pytest.fixture
def validator_finetuning(version: TokenizerVersion) -> MistralRequestValidator:
    return _make_validator(version=version, mode=ValidationMode.finetuning)


@pytest.fixture
def validator_agnostic(version: TokenizerVersion) -> MistralRequestValidator:
    return _make_validator(version=version, mode=ValidationMode.agnostic)


@pytest.fixture
def validator_v15() -> MistralRequestValidatorV15:
    return MistralRequestValidatorV15(
        ValidationMode.serving,
        image_config=_dummy_image_config(),
        audio_config=_dummy_audio_config(),
        special_tokens=frozenset(SpecialTokens),
    )


@pytest.fixture(
    params=[get_dummy_audio_chunk, get_dummy_audio_url_chunk],
    ids=["audio_chunk", "audio_url_chunk"],
)
def audio_content_chunk(request: pytest.FixtureRequest) -> AudioChunk | AudioURLChunk:
    chunk = request.param()
    assert isinstance(chunk, (AudioChunk, AudioURLChunk))
    return chunk


class TestChatStructureAcrossVersions:
    r"""Structure, order and terminal-role rules proven on every version in serving mode."""

    def test_multiple_system_messages_OK(self, validator_serving: MistralRequestValidator) -> None:
        validator_serving.validate_messages(
            messages=[
                SystemMessage(content="foo"),
                SystemMessage(content="foo"),
                SystemMessage(content="foo"),
                UserMessage(content="foo"),  # so we don't get an error for ending with a system message
            ],
        )

    def test_system_user_messages_OK(self, validator_serving: MistralRequestValidator) -> None:
        validator_serving.validate_messages(
            messages=[
                SystemMessage(content="foo"),
                UserMessage(content="foo"),
            ],
        )

    def test_user_system_messages_OK(self, validator_serving: MistralRequestValidator) -> None:
        validator_serving.validate_messages(
            messages=[
                UserMessage(content="foo"),
                SystemMessage(content="foo"),
                UserMessage(content="foo"),  # so we don't get an error for ending with a system message
            ],
        )

    def test_user_user_messages_OK(self, validator_serving: MistralRequestValidator) -> None:
        validator_serving.validate_messages(
            messages=[
                UserMessage(content="foo"),
                UserMessage(content="foo"),  # so we don't get an error for ending with a system message
            ],
        )

    def test_empty_messages(self, validator_serving: MistralRequestValidator) -> None:
        with pytest.raises(InvalidMessageStructureException, match=r"Conversation must have at least one message"):
            validator_serving.validate_messages(
                messages=[],
            )

    def test_starts_with_system_or_user(self, validator_serving: MistralRequestValidator) -> None:
        """
        This is allowed in validation, we will add a blank message in normalization
        """
        validator_serving.validate_messages(
            messages=[
                AssistantMessage(content="foo"),
                UserMessage(content="foo"),  # so we don't get an error for ending with a system message
            ],
        )

    def test_ends_with_assistant(self, validator_serving: MistralRequestValidator) -> None:
        with pytest.raises(
            InvalidMessageStructureException,
            match=(r"Expected last role User or Tool \(or Assistant with prefix\) for serving but got assistant"),
        ):
            validator_serving.validate_messages(
                messages=[
                    UserMessage(content="foo"),
                    AssistantMessage(content="foo"),
                ],
            )

    def test_assistant_prefix(self, validator_serving: MistralRequestValidator) -> None:
        validator_serving.validate_messages(
            messages=[
                UserMessage(content="foo"),
                AssistantMessage(content="foo", prefix=True),
            ],
        )
        with pytest.raises(
            InvalidAssistantMessageException,
            match=r"Assistant message with prefix True must be last message",
        ):
            validator_serving.validate_messages(
                messages=[
                    UserMessage(content="foo"),
                    AssistantMessage(content="foo", prefix=True),
                    UserMessage(content="foo"),
                ],
            )

    def test_unprefixed_assistant_remains_invalid(self, validator_serving: MistralRequestValidator) -> None:
        with pytest.raises(
            InvalidMessageStructureException,
            match=(r"Expected last role User or Tool \(or Assistant with prefix\) for serving but got assistant"),
        ):
            validator_serving.validate_messages(
                messages=[
                    UserMessage(content="foo"),
                    AssistantMessage(content="foo"),
                ],
            )

    def test_user_tool_user(self, validator_serving: MistralRequestValidator) -> None:
        with pytest.raises(
            InvalidMessageStructureException,
            match=(
                r"^Unexpected role 'tool' after role 'user': tool messages must come right after the assistant "
                r"message that made the tool calls \(or after another tool message\)\. Send all tool results first, "
                r"then any user message\.$"
            ),
        ):
            validator_serving.validate_messages(
                messages=[
                    UserMessage(content="foo"),
                    ToolMessage(content="foo"),
                    UserMessage(content="foo"),
                ],
            )

    @pytest.mark.parametrize(
        ("invalid_request", "expected_type"),
        [
            (ChatCompletionRequest(messages=[UserMessage(content="foo")]), "ChatCompletionRequest"),
            ({"messages": []}, "dict"),
            (object(), "object"),
        ],
        ids=["chat_completion_request", "dict", "object"],
    )
    def test_rejects_non_instruct_request(
        self, version: TokenizerVersion, invalid_request: Any, expected_type: str
    ) -> None:
        validator = _make_validator(version, ValidationMode.serving)
        with pytest.raises(
            InvalidRequestException,
            match=rf"expects a normalized InstructRequest, got {expected_type}\.",
        ):
            validator.validate_request(invalid_request)

    def test_tool_calls_OK(self, validator_serving: MistralRequestValidator) -> None:
        validator_serving.validate_messages(
            messages=build_tool_call_messages(call_ids=("123456789",), result_ids=("123456789",))
        )

    def test_not_enough_tool_messages(self, validator_serving: MistralRequestValidator) -> None:
        with pytest.raises(
            InvalidMessageStructureException, match=r"Not the same number of function calls and responses"
        ):
            validator_serving.validate_messages(
                messages=build_tool_call_messages(call_ids=("123456789", "999999999"), result_ids=("123456789",)),
            )

    def test_too_many_tool_messages(self, validator_serving: MistralRequestValidator) -> None:
        with pytest.raises(
            InvalidMessageStructureException,
            match=r"Not the same number of function calls and responses|Unexpected tool call id",
        ):
            validator_serving.validate_messages(
                messages=build_tool_call_messages(call_ids=("123456789",), result_ids=("123456789", "999999999")),
            )

    def test_tool_then_user_ok(self, validator_serving: MistralRequestValidator) -> None:
        validator_serving.validate_messages(
            messages=[
                *build_tool_call_messages(call_ids=("123456789",), result_ids=("123456789",)),
                UserMessage(content="continue with this context"),
            ],
        )

    def test_tool_then_user_full_loop(self, validator_serving: MistralRequestValidator) -> None:
        validator_serving.validate_messages(
            messages=[
                UserMessage(content="search for info"),
                AssistantMessage(
                    tool_calls=[
                        ToolCall(id="aaaaaaaaa", function=FunctionCall(name="search", arguments="{}")),
                        ToolCall(id="bbbbbbbbb", function=FunctionCall(name="search", arguments="{}")),
                    ]
                ),
                ToolMessage(name="search", content="result1", tool_call_id="aaaaaaaaa"),
                ToolMessage(name="search", content="result2", tool_call_id="bbbbbbbbb"),
                UserMessage(content="now refine"),
                AssistantMessage(
                    tool_calls=[ToolCall(id="ccccccccc", function=FunctionCall(name="search", arguments="{}"))]
                ),
                ToolMessage(name="search", content="result3", tool_call_id="ccccccccc"),
                AssistantMessage(content="here is the final answer"),
                UserMessage(content="thanks"),
            ],
        )

    def test_partial_tool_results_then_user_fails(self, validator_serving: MistralRequestValidator) -> None:
        with pytest.raises(
            InvalidMessageStructureException, match=r"Not the same number of function calls and responses"
        ):
            validator_serving.validate_messages(
                messages=[
                    *build_tool_call_messages(call_ids=("123456789", "999999999"), result_ids=("123456789",)),
                    UserMessage(content="stop, only need the first result"),
                ],
            )

    def test_allow_tool_results_wrong_order(self, validator_serving: MistralRequestValidator) -> None:
        # v13+ pairing compares the sets of expected and observed ids, and the count-based
        # pre-v13 validator is order-agnostic too, so reversed results are accepted on every
        # version; normalizer reordering is owned by the normalization tests.
        validator_serving.validate_messages(
            messages=[
                *build_tool_call_messages(call_ids=("123456789", "999999999"), result_ids=("999999999", "123456789")),
                UserMessage(content="next"),
            ],
        )

    @pytest.mark.parametrize("version", _PRE_V13_VERSIONS, ids=lambda v: v.value)
    def test_tool_call_duplicate_ids_same_assistant_messages_pre_v13(
        self, version: TokenizerVersion, validator_serving: MistralRequestValidator
    ) -> None:
        # The count-based validator rejects at the final message: 2 calls, 1 result.
        messages = build_tool_call_messages(call_ids=("123456789", "123456789"), result_ids=("123456789",))
        with pytest.raises(
            InvalidMessageStructureException, match=r"Not the same number of function calls and responses"
        ):
            validator_serving.validate_messages(messages=messages)

    @pytest.mark.parametrize("version", _POST_V13_VERSIONS, ids=lambda v: v.value)
    def test_tool_call_duplicate_ids_same_assistant_messages_post_v13(
        self, version: TokenizerVersion, validator_serving: MistralRequestValidator
    ) -> None:
        # The id-aware validator rejects the duplicate id inside the assistant message.
        messages = build_tool_call_messages(call_ids=("123456789", "123456789"), result_ids=("123456789",))
        with pytest.raises(InvalidMessageStructureException, match=r"Duplicate tool call id in assistant message"):
            validator_serving.validate_messages(messages=messages)

    def test_tool_call_duplicate_ids_different_assistant_messages(
        self, validator_serving: MistralRequestValidator
    ) -> None:
        validator_serving.validate_messages(
            messages=[
                *build_tool_call_messages(call_ids=("123456789",), result_ids=("123456789",)),
                *build_tool_call_messages(call_ids=("123456789",), result_ids=("123456789",))[1:],
            ],
        )

    def test_multiple_assistant_messages_some_with_tool_calls(self, validator_serving: MistralRequestValidator) -> None:
        validator_serving.validate_messages(
            messages=[
                *build_tool_call_messages(call_ids=("123456789",), result_ids=("123456789",)),
                AssistantMessage(content="h"),
                UserMessage(content="foo"),
                *build_tool_call_messages(call_ids=("123456789",), result_ids=("123456789",))[1:],
                AssistantMessage(content="h"),
                UserMessage(content="foo"),
            ],
        )

    @pytest.mark.parametrize("version", _PRE_V15_VERSIONS, ids=lambda v: v.value)
    def test_reasoning_effort_rejected_pre_v15(
        self, version: TokenizerVersion, validator_serving: MistralRequestValidator
    ) -> None:
        # v15 acceptance is covered by test_v15_accepts_every_reasoning_effort below.
        request = InstructRequest[ChatMessage, Tool](
            messages=[UserMessage(content="Hello")], settings=ModelSettings(reasoning_effort=ReasoningEffort.none)
        )
        with pytest.raises(InvalidRequestException, match="reasoning_effort='none' is not supported for this model"):
            validator_serving._validate_model_settings(request)

    @pytest.mark.parametrize("reasoning_effort", [*list(ReasoningEffort), None])
    def test_v15_accepts_every_reasoning_effort(
        self, reasoning_effort: ReasoningEffort | None, validator_v15: MistralRequestValidatorV15
    ) -> None:
        request = InstructRequest[ChatMessage, Tool](
            messages=[UserMessage(content="Hello")], settings=ModelSettings(reasoning_effort=reasoning_effort)
        )
        validator_v15._validate_model_settings(request)


def _tool_message_for_variant(variant: str) -> ToolMessage:
    if variant == "missing":
        return ToolMessage(name="foo", content="bar")
    if variant == "bad_format":
        return ToolMessage(name="foo", content="bar", tool_call_id="bad_id")
    if variant == "null":
        return ToolMessage(name="foo", content="bar", tool_call_id="null")
    return ToolMessage(name="foo", content="bar", tool_call_id="123456789")


def _tool_message_id_expectation(version: TokenizerVersion, variant: str) -> tuple[type[Exception] | None, str | None]:
    r"""Expected (exception type, match) for a tool-message id, or (None, None) when accepted.

    Derived from the validator dispatch: base has no id rule; v3-v11 require a
    defined 9-char alphanumeric id; v13+ require a non-empty non-"null" id and
    dropped the format check.
    """
    if variant == "valid":
        return (None, None)
    if version < TokenizerVersion.v3:
        return (None, None)
    if version >= TokenizerVersion.v13:
        if variant in ("missing", "null"):
            return (InvalidToolMessageException, r"Tool call id must be a non-empty string other than 'null'")
        return (None, None)
    if variant == "missing":
        return (InvalidRequestException, r"Tool call id has to be defined")
    return (InvalidToolMessageException, r"Tool call id must be a-z, A-Z, 0-9, with a length of 9")


_TOOL_MESSAGE_ID_ROWS = [
    (version, variant, *_tool_message_id_expectation(version, variant))
    for version in _ALL_VERSIONS
    for variant in ("missing", "bad_format", "null", "valid")
]


def _chunk_policy_rows(role: str) -> list[tuple[TokenizerVersion, str, bool]]:
    r"""One row per (version, chunk) with its expected allow-list outcome as data."""
    allowed = {
        "user": _user_chunk_allowed,
        "system": _system_chunk_allowed,
        "assistant": _assistant_chunk_allowed,
        "tool": _tool_chunk_allowed,
    }[role]
    return [
        (version, chunk_name, allowed(version, chunk_name))
        for version in _ALL_VERSIONS
        for chunk_name in _ROLE_CHUNKS[role]
    ]


def _chunk_policy_ids(rows: list[tuple[TokenizerVersion, str, bool]]) -> list[str]:
    return [
        f"{version.value}-{chunk_name}-{'allowed' if allowed else 'rejected'}" for version, chunk_name, allowed in rows
    ]


_CHUNK_TYPE_NAMES = {"audio": "AudioChunk", "image_url": "ImageURLChunk"}


def _first_invalid_chunk_rows() -> list[tuple[TokenizerVersion, str | None]]:
    r"""One row per version with the expected first-invalid-chunk rejection message, or `None` when accepted."""
    rows: list[tuple[TokenizerVersion, str | None]] = []
    for version in _ALL_VERSIONS:
        first_rejected = next(
            (_CHUNK_TYPE_NAMES[name] for name in ("audio", "image_url") if not _user_chunk_allowed(version, name)),
            None,
        )
        match = (
            rf"Unexpected content chunk type in user message: {re.escape(first_rejected)}$"
            if first_rejected is not None
            else None
        )
        rows.append((version, match))
    return rows


class TestChunkPolicyAcrossVersions:
    r"""Per-role content-chunk allow-lists proven on every version."""

    @pytest.mark.parametrize(
        ("version", "chunk_name", "allowed"),
        _chunk_policy_rows("user"),
        ids=_chunk_policy_ids(_chunk_policy_rows("user")),
    )
    def test_user_chunk_policy(self, version: TokenizerVersion, chunk_name: str, allowed: bool) -> None:
        validator = _make_validator(version, ValidationMode.serving)
        request = build_user_content_request(content=get_content_chunks((chunk_name,)))
        if allowed:
            validator.validate_messages(request.messages)
        else:
            with pytest.raises(InvalidUserMessageException, match="Unexpected content chunk type in user message"):
                validator.validate_messages(request.messages)

    @pytest.mark.parametrize(
        ("version", "chunk_name", "allowed"),
        _chunk_policy_rows("system"),
        ids=_chunk_policy_ids(_chunk_policy_rows("system")),
    )
    def test_system_chunk_policy(self, version: TokenizerVersion, chunk_name: str, allowed: bool) -> None:
        validator = _make_validator(version, ValidationMode.serving)
        if allowed:
            validator.validate_messages(_system_convo(get_content_chunks((chunk_name,))))
        else:
            with pytest.raises(InvalidSystemPromptException, match="Unexpected content chunk type in system message"):
                validator.validate_messages(_system_convo(get_content_chunks((chunk_name,))))

    @pytest.mark.parametrize(
        ("version", "chunk_name", "allowed"),
        _chunk_policy_rows("assistant"),
        ids=_chunk_policy_ids(_chunk_policy_rows("assistant")),
    )
    def test_assistant_chunk_policy(self, version: TokenizerVersion, chunk_name: str, allowed: bool) -> None:
        validator = _make_validator(version, ValidationMode.serving)
        if allowed:
            validator.validate_messages(_assistant_convo(get_content_chunks((chunk_name,))))
        else:
            with pytest.raises(
                InvalidAssistantMessageException, match="Unexpected content chunk type in assistant message"
            ):
                validator.validate_messages(_assistant_convo(get_content_chunks((chunk_name,))))

    @pytest.mark.parametrize(
        ("version", "chunk_name", "allowed"),
        _chunk_policy_rows("tool"),
        ids=_chunk_policy_ids(_chunk_policy_rows("tool")),
    )
    def test_tool_chunk_policy(self, version: TokenizerVersion, chunk_name: str, allowed: bool) -> None:
        # "think" is rejected at the Pydantic model level (ToolMessage construction), not by the validator.
        validator = _make_validator(version, ValidationMode.serving)
        if allowed:
            validator.validate_messages(_tool_convo(get_content_chunks((chunk_name,))))
        else:
            with pytest.raises(InvalidToolMessageException, match="Unexpected content chunk type in tool message"):
                validator.validate_messages(_tool_convo(get_content_chunks((chunk_name,))))

    @pytest.mark.parametrize(
        ("version", "match"),
        _first_invalid_chunk_rows(),
        ids=[
            f"{version.value}-{'accepted' if match is None else 'rejected'}"
            for version, match in _first_invalid_chunk_rows()
        ],
    )
    def test_reports_first_invalid_chunk_type(self, version: TokenizerVersion, match: str | None) -> None:
        validator = _make_validator(version, ValidationMode.serving)
        chunks = get_content_chunks(("audio", "image_url"))
        if match is None:
            validator.validate_messages(_user_convo(chunks))
        else:
            with pytest.raises(InvalidUserMessageException, match=match):
                validator.validate_messages(_user_convo(chunks))

    @pytest.mark.parametrize("version", _V7_UP_TO_V11_VERSIONS, ids=lambda v: v.value)
    def test_system_prompt_with_audio_raises_v7_to_v11(
        self, version: TokenizerVersion, audio_content_chunk: AudioChunk | AudioURLChunk
    ) -> None:
        # V5 (selected by v7) and V11 (selected by v11) forbid system+audio.
        validator = _make_validator(version, ValidationMode.serving)
        messages = [
            SystemMessage(content="This is a system prompt"),
            UserMessage(content=[audio_content_chunk]),
        ]
        with pytest.raises(
            InvalidMessageStructureException,
            match=(
                r"Found system messages at indexes \[0\] and audio chunks in messages at indexes \[1\]\. This is "
                r"not allowed prior to the tokenizer version 13\."
            ),
        ):
            validator.validate_messages(messages=messages)

    @pytest.mark.parametrize("version", _POST_V13_VERSIONS, ids=lambda v: v.value)
    def test_system_prompt_with_audio_allowed_post_v13(
        self, version: TokenizerVersion, audio_content_chunk: AudioChunk | AudioURLChunk
    ) -> None:
        validator = _make_validator(version, ValidationMode.serving)
        validator.validate_messages(
            messages=[
                SystemMessage(content="This is a system prompt"),
                UserMessage(content=[audio_content_chunk]),
            ],
        )

    @pytest.mark.parametrize("version", _PRE_V7_VERSIONS, ids=lambda v: v.value)
    def test_system_prompt_with_audio_rejected_pre_v7(
        self, version: TokenizerVersion, audio_content_chunk: AudioChunk | AudioURLChunk
    ) -> None:
        # Pre-v7 user messages reject audio chunks before any system/audio rule.
        validator = _make_validator(version, ValidationMode.serving)
        with pytest.raises(InvalidUserMessageException, match="Unexpected content chunk type in user message"):
            validator.validate_messages(
                messages=[
                    SystemMessage(content="This is a system prompt"),
                    UserMessage(content=[audio_content_chunk]),
                ],
            )

    @pytest.mark.parametrize("version", _V7_AND_LATER_VERSIONS, ids=lambda v: v.value)
    def test_audio_without_system_prompt_allowed_v7_and_later(
        self, version: TokenizerVersion, audio_content_chunk: AudioChunk | AudioURLChunk
    ) -> None:
        validator = _make_validator(version, ValidationMode.serving)
        validator.validate_messages(
            messages=[
                UserMessage(content=[audio_content_chunk]),
                UserMessage(content="User message after audio"),
            ],
        )

    @pytest.mark.parametrize("version", _PRE_V7_VERSIONS, ids=lambda v: v.value)
    def test_audio_without_system_prompt_rejected_pre_v7(
        self, version: TokenizerVersion, audio_content_chunk: AudioChunk | AudioURLChunk
    ) -> None:
        validator = _make_validator(version, ValidationMode.serving)
        with pytest.raises(InvalidUserMessageException, match="Unexpected content chunk type in user message"):
            validator.validate_messages(
                messages=[
                    UserMessage(content=[audio_content_chunk]),
                    UserMessage(content="User message after audio"),
                ],
            )

    def test_system_prompt_without_audio_ok(self, validator_serving: MistralRequestValidator) -> None:
        validator_serving.validate_messages(
            messages=[
                SystemMessage(content="This is a system prompt"),
                UserMessage(content="User message after system"),
            ],
        )


class TestToolCallIdPolicyAcrossVersionsAndModes:
    r"""Tool-call-id rules proven on every version in every validation mode."""

    _VARIANTS = ("missing", "empty", "null", "bad_format", "valid")

    @staticmethod
    def _make_call(variant: str) -> ToolCall:
        function = FunctionCall(name="foo", arguments="{}")
        if variant == "missing":
            return ToolCall(function=function)
        if variant == "empty":
            return ToolCall(id="", function=function)
        if variant == "null":
            return ToolCall(id="null", function=function)
        if variant == "bad_format":
            return ToolCall(id="bad_id", function=function)
        return ToolCall(id="123456789", function=function)

    @staticmethod
    def _expected_rejection(version: TokenizerVersion, mode: ValidationMode, variant: str) -> str | None:
        r"""Expected `pytest.raises` match, or `None` when the id is accepted.

        Derived from the validator dispatch: base has no id rule; v3-v11 require
        a 9-char alphanumeric id and allow "null" only on the last assistant
        message in finetuning/agnostic mode; v13+ require a non-empty non-"null"
        id in every mode and dropped the format check.
        """
        if variant == "valid":
            return None
        if version < TokenizerVersion.v3:
            return None
        if version >= TokenizerVersion.v13:
            if variant in ("missing", "empty", "null"):
                return r"Tool call id must be a non-empty string other than 'null'"
            return None
        if variant in ("empty", "bad_format"):
            return r"must be a-z, A-Z, 0-9, with a length of 9"
        # missing / null
        if mode in (ValidationMode.finetuning, ValidationMode.agnostic):
            return None
        if mode == ValidationMode.serving:
            return r"Tool call id has to be defined in serving mode"
        return r"only allowed for the last assistant message in finetuning mode"

    @pytest.mark.parametrize("version", _ALL_VERSIONS, ids=lambda v: v.value)
    @pytest.mark.parametrize("mode", list(ValidationMode))
    @pytest.mark.parametrize("variant", _VARIANTS)
    def test_tool_call_id_policy(self, version: TokenizerVersion, mode: ValidationMode, variant: str) -> None:
        tool_call = self._make_call(variant)
        messages: list[ChatMessage] = [UserMessage(content="foo"), AssistantMessage(tool_calls=[tool_call])]
        if mode == ValidationMode.serving:
            messages.append(ToolMessage(content="result", tool_call_id=tool_call.id))
        elif mode == ValidationMode.test:
            messages.append(UserMessage(content="continue"))

        validator = _make_validator(version, mode)
        match = self._expected_rejection(version, mode, variant)
        if match is None:
            validator.validate_request(InstructRequest(messages=messages))
        else:
            with pytest.raises(InvalidFunctionCallException, match=match):
                validator.validate_request(InstructRequest(messages=messages))

    @pytest.mark.parametrize(
        ("version", "variant", "exc_type", "match"),
        _TOOL_MESSAGE_ID_ROWS,
        ids=[
            f"{version.value}-{variant}-{'accepted' if exc is None else 'rejected'}"
            for version, variant, exc, _ in _TOOL_MESSAGE_ID_ROWS
        ],
    )
    def test_tool_message_id_policy(
        self,
        version: TokenizerVersion,
        variant: str,
        exc_type: type[Exception] | None,
        match: str | None,
    ) -> None:
        message = _tool_message_for_variant(variant)
        validator = _make_validator(version, ValidationMode.serving)
        if exc_type is None:
            validator._validate_tool_message(message)
        else:
            with pytest.raises(exc_type, match=match):
                validator._validate_tool_message(message)

    @pytest.mark.parametrize("version", _V3_UP_TO_V11_VERSIONS, ids=lambda v: v.value)
    def test_tool_call_id_re_match_trailing_newline(self, version: TokenizerVersion) -> None:
        r"""Pin `re.match` semantics for `_TOOL_CALL_ID_REGEX`: one trailing newline matches `$`."""
        validator = _make_validator(version, ValidationMode.serving)
        valid_id = "abcDEF123\n"
        validator._validate_assistant_message(
            AssistantMessage(
                tool_calls=[ToolCall(id=valid_id, function=FunctionCall(name="get_weather", arguments="{}"))]
            )
        )
        validator._validate_tool_message(ToolMessage(name="get_weather", content="{}", tool_call_id=valid_id))

        for invalid_id in ("abcDEF123\n\n", "abcDEF123\nx"):
            with pytest.raises(InvalidFunctionCallException, match=r"must be a-z, A-Z, 0-9, with a length of 9"):
                validator._validate_assistant_message(
                    AssistantMessage(
                        tool_calls=[ToolCall(id=invalid_id, function=FunctionCall(name="get_weather", arguments="{}"))]
                    )
                )
            with pytest.raises(InvalidToolMessageException, match=r"must be a-z, A-Z, 0-9, with a length of 9"):
                validator._validate_tool_message(ToolMessage(name="get_weather", content="{}", tool_call_id=invalid_id))


class TestToolNamePolicyAcrossVersionsAndModes:
    r"""Tool/function name rules proven on every version and validation mode."""

    _EXPECTED_INVALID_NAME_MSG = (
        "Function name must be a-z, A-Z, 0-9, or contain underscores, dashes, and non consecutive dots "
        "with a maximum length of 256."
    )
    _VALID_NAMES: tuple[tuple[str, str], ...] = (
        ("single_char", "a"),
        ("len_64", "a" * 64),
        ("len_65", "a" * 65),
        ("len_256", "a" * 256),
        ("single_dot", "mcp.get_weather"),
        ("multiple_single_dots", "ns.sub.fn_1-2"),
        ("leading_dot", ".leading"),
        ("trailing_dot", "trailing."),
        ("trailing_newline", "foo\n"),
        ("len_256_trailing_newline", "a" * 256 + "\n"),
    )
    _INVALID_NAMES: tuple[tuple[str, str], ...] = (
        ("empty", ""),
        ("len_257", "a" * 257),
        ("len_257_trailing_newline", "a" * 257 + "\n"),
        ("consecutive_dots", "foo..bar"),
        ("only_consecutive_dots", ".."),
        ("consecutive_dots_trailing_newline", "foo..bar\n"),
        ("double_trailing_newline", "foo\n\n"),
        ("embedded_newline", "foo\nbar"),
        ("space", "foo bar"),
        ("slash", "foo/bar"),
        ("colon", "foo:bar"),
        ("disallowed_symbols", ')_(_)~@:}>""'),
    )

    @staticmethod
    def _make_tool(name: str) -> Tool:
        return Tool(function=Function(name=name, parameters={"type": "object", "properties": {}}))

    @pytest.mark.parametrize(("case_id", "name"), _VALID_NAMES, ids=[case_id for case_id, _ in _VALID_NAMES])
    def test_valid_tool_names(self, case_id: str, name: str) -> None:
        _make_validator(TokenizerVersion.v1, ValidationMode.serving)._validate_tools(tools=[self._make_tool(name)])

    @pytest.mark.parametrize(("case_id", "name"), _INVALID_NAMES, ids=[case_id for case_id, _ in _INVALID_NAMES])
    def test_invalid_tool_names(self, case_id: str, name: str) -> None:
        with pytest.raises(InvalidToolException) as exc_info:
            _make_validator(TokenizerVersion.v1, ValidationMode.serving)._validate_tools(tools=[self._make_tool(name)])
        assert str(exc_info.value) == self._EXPECTED_INVALID_NAME_MSG
        if name:
            assert name not in str(exc_info.value)

    @pytest.mark.parametrize("version", _ALL_VERSIONS, ids=lambda v: v.value)
    @pytest.mark.parametrize("mode", list(ValidationMode))
    def test_tool_declaration_name_policy(self, version: TokenizerVersion, mode: ValidationMode) -> None:
        r"""Tool declarations validate `Function.name` on every version and mode, including v13+ serving."""
        validator = _make_validator(version, mode)
        validator._validate_tools(tools=[self._make_tool("mcp.get_weather")])
        with pytest.raises(InvalidToolException) as exc_info:
            validator._validate_tools(tools=[self._make_tool("foo..bar")])
        assert str(exc_info.value) == self._EXPECTED_INVALID_NAME_MSG

    @pytest.mark.parametrize("version", _ALL_VERSIONS, ids=lambda v: v.value)
    @pytest.mark.parametrize("mode", list(ValidationMode))
    def test_function_call_invalid_name_policy(self, version: TokenizerVersion, mode: ValidationMode) -> None:
        r"""Pre-v13 rejects invalid `FunctionCall.name` in all modes; v13+ only in finetuning mode."""
        validator = _make_validator(version, mode)

        def _make_messages(name: str) -> list[ChatMessage]:
            messages: list[ChatMessage] = [
                UserMessage(content="hi"),
                AssistantMessage(
                    tool_calls=[ToolCall(id="AbCd56789", function=FunctionCall(name=name, arguments="{}"))]
                ),
            ]
            if mode == ValidationMode.serving:
                messages.append(ToolMessage(content="ok", tool_call_id="AbCd56789"))
            elif mode == ValidationMode.test:
                messages.append(UserMessage(content="next"))
            return messages

        validator.validate_request(InstructRequest(messages=_make_messages("mcp.get_weather")))
        if version < TokenizerVersion.v13 or mode == ValidationMode.finetuning:
            with pytest.raises(InvalidFunctionCallException) as exc_info:
                validator.validate_request(InstructRequest(messages=_make_messages("foo..bar")))
            assert str(exc_info.value) == self._EXPECTED_INVALID_NAME_MSG
        else:
            validator.validate_request(InstructRequest(messages=_make_messages("foo..bar")))

    @pytest.mark.parametrize("version", _ALL_VERSIONS, ids=lambda v: v.value)
    @pytest.mark.parametrize("mode", list(ValidationMode))
    def test_tool_message_invalid_name_policy(self, version: TokenizerVersion, mode: ValidationMode) -> None:
        r"""Pre-v13 rejects invalid `ToolMessage.name` in all modes; v13+ skips name but still checks `tool_call_id`."""
        validator = _make_validator(version, mode)
        validator._validate_tool_message(ToolMessage(name="mcp.get_weather", content="{}", tool_call_id="AbCd56789"))
        invalid_name_msg = ToolMessage(name="foo..bar", content="{}", tool_call_id="AbCd56789")
        if version < TokenizerVersion.v13:
            with pytest.raises(InvalidToolMessageException) as exc_info:
                validator._validate_tool_message(invalid_name_msg)
            assert str(exc_info.value) == self._EXPECTED_INVALID_NAME_MSG
        else:
            validator._validate_tool_message(invalid_name_msg)
            with pytest.raises(
                InvalidToolMessageException,
                match=r"Tool call id must be a non-empty string other than 'null' for tokenizer version 13 or newer\.",
            ):
                validator._validate_tool_message(ToolMessage(name="foo..bar", content="{}"))


class TestServingMessagePolicyAcrossVersions:
    r"""Assistant/tool message-level rules proven on every version in serving mode."""

    @staticmethod
    def _assistant_content_and_tool_calls() -> AssistantMessage:
        return AssistantMessage(
            role=Roles.assistant,
            content="a",
            tool_calls=[ToolCall(id="AbCd56789", function=FunctionCall(name="a", arguments='{"a": 1}'))],
        )

    @pytest.mark.parametrize("version", _PRE_V7_VERSIONS, ids=lambda v: v.value)
    def test_content_and_tool_calls_rejected_pre_v7(self, version: TokenizerVersion) -> None:
        validator = _make_validator(version, ValidationMode.serving)
        with pytest.raises(
            InvalidAssistantMessageException,
            match=r"Assistant message must have either content or tool_calls, but not both.",
        ):
            validator._validate_assistant_message(self._assistant_content_and_tool_calls())

    @pytest.mark.parametrize("version", _V7_AND_LATER_VERSIONS, ids=lambda v: v.value)
    def test_content_and_tool_calls_allowed_v7_and_later(self, version: TokenizerVersion) -> None:
        # V5+ allows content and tool calls together.
        validator = _make_validator(version, ValidationMode.serving)
        validator._validate_assistant_message(self._assistant_content_and_tool_calls())

    @pytest.mark.parametrize("content,tool_calls", [("", None), (None, None), ("", []), (None, [])])
    @pytest.mark.parametrize("version", _PRE_V7_VERSIONS, ids=lambda v: v.value)
    def test_no_content_and_no_tool_calls_rejected_pre_v7(
        self, version: TokenizerVersion, content: str | None, tool_calls: list | None
    ) -> None:
        validator = _make_validator(version, ValidationMode.serving)
        message = AssistantMessage(role=Roles.assistant, content=content, tool_calls=tool_calls)
        with pytest.raises(
            InvalidAssistantMessageException,
            match=r"Assistant message must have either content or tool_calls, but not both.",
        ):
            validator._validate_assistant_message(message)

    @pytest.mark.parametrize("content,tool_calls", [("", None), (None, None), ("", []), (None, [])])
    @pytest.mark.parametrize("version", _V7_AND_LATER_VERSIONS, ids=lambda v: v.value)
    def test_no_content_and_no_tool_calls_rejected_v7_and_later(
        self, version: TokenizerVersion, content: str | None, tool_calls: list | None
    ) -> None:
        # V5+ allows content and tool calls together, but still rejects neither.
        validator = _make_validator(version, ValidationMode.serving)
        message = AssistantMessage(role=Roles.assistant, content=content, tool_calls=tool_calls)
        with pytest.raises(
            InvalidAssistantMessageException,
            match=r"^Assistant message must have either content or tool_calls, but not none\.$",
        ):
            validator._validate_assistant_message(message)

    def test_no_content_and_tool_calls_OK(self, validator_serving: MistralRequestValidator) -> None:
        validator_serving._validate_assistant_message(
            AssistantMessage(
                role=Roles.assistant,
                content="",
                tool_calls=[
                    ToolCall(
                        id="AbCd56789",
                        function=FunctionCall(name="function_call", arguments='{"a": 1}'),
                    )
                ],
            ),
        )

    def test_content_and_no_tool_calls_OK(self, validator_serving: MistralRequestValidator) -> None:
        validator_serving._validate_assistant_message(
            AssistantMessage(
                role=Roles.assistant,
                content="content",
                tool_calls=[],
            ),
        )

    def test_bad_function_name(self, version: TokenizerVersion, validator_serving: MistralRequestValidator) -> None:
        message = AssistantMessage(
            role=Roles.assistant,
            tool_calls=[
                ToolCall(
                    id="AbCd56789",
                    function=FunctionCall(name=')_(_)~@:}>""', arguments='{"a": 1}'),
                )
            ],
        )
        if version < TokenizerVersion.v13:
            with pytest.raises(InvalidFunctionCallException, match=r"must be a-z, A-Z, 0-9"):
                validator_serving._validate_assistant_message(message)
        else:
            validator_serving._validate_assistant_message(message)

    def test_accepts_opaque_function_arguments(self, validator_serving: MistralRequestValidator) -> None:
        # Malformed JSON in function arguments is treated as opaque text, not as a name/JSON
        # error; the valid id lets id-aware validators reach the argument check.
        validator_serving._validate_assistant_message(
            AssistantMessage(
                role=Roles.assistant,
                tool_calls=[
                    ToolCall(id="AbCd56789", function=FunctionCall(name="function_name", arguments='{"a":aewfawef 1}'))
                ],
            )
        )

    def test_user_message_blank_content_OK(self, validator_serving: MistralRequestValidator) -> None:
        validator_serving._validate_user_message(UserMessage(content=""))

    def test_tool_message_bad_name(self, version: TokenizerVersion, validator_serving: MistralRequestValidator) -> None:
        message = ToolMessage(name="~@}£Q_+", content="{}", tool_call_id="AbCd56789")
        if version < TokenizerVersion.v13:
            with pytest.raises(InvalidToolMessageException, match=r"must be a-z, A-Z, 0-9"):
                validator_serving._validate_tool_message(message)
        else:
            validator_serving._validate_tool_message(message)

    def test_accepts_opaque_tool_result(self, validator_serving: MistralRequestValidator) -> None:
        # Malformed JSON in a tool result is treated as opaque text, not as a name/JSON error;
        # the valid id lets id-aware validators reach the content check.
        validator_serving._validate_tool_message(
            ToolMessage(name="function_name", content='{"afewfaef}', tool_call_id="AbCd56789")
        )


class TestFinetuningPolicyAcrossVersions:
    r"""Finetuning-mode rules proven on every version."""

    def test_ends_with_assistant(self, validator_finetuning: MistralRequestValidator) -> None:
        validator_finetuning.validate_messages(
            messages=[
                UserMessage(content="foo"),
                FinetuningAssistantMessage(content="foo"),
            ],
        )

    def test_rejects_prefixed_final_assistant(self, validator_finetuning: MistralRequestValidator) -> None:
        with pytest.raises(InvalidMessageStructureException, match=r"Cannot continue final message in finetuning mode"):
            validator_finetuning.validate_messages(
                messages=[
                    UserMessage(content="foo"),
                    FinetuningAssistantMessage(content="foo", prefix=True),
                ],
            )

    @pytest.mark.parametrize("weight", [0, 1])
    def test_valid_weight_accepted(self, weight: float, validator_finetuning: MistralRequestValidator) -> None:
        validator_finetuning.validate_messages(
            messages=[
                UserMessage(content="foo"),
                FinetuningAssistantMessage(content="foo", weight=weight),
            ],
        )

    def test_invalid_weight_rejected(self, validator_finetuning: MistralRequestValidator) -> None:
        with pytest.raises(InvalidAssistantMessageException, match=r"Assistant message weight must be either 0 or 1"):
            validator_finetuning.validate_messages(
                messages=[
                    UserMessage(content="foo"),
                    FinetuningAssistantMessage(content="foo", weight=0.5),
                ],
            )

    def test_should_allow_multiple_weights(self, validator_finetuning: MistralRequestValidator) -> None:
        validator_finetuning.validate_messages(
            messages=[
                UserMessage(content="foo"),
                FinetuningAssistantMessage(content="foo", weight=0),
                FinetuningAssistantMessage(content="foo", weight=1),
                FinetuningAssistantMessage(content="foo", weight=1),
            ],
        )

    def test_one_message_with_user_is_not_valid(self, validator_finetuning: MistralRequestValidator) -> None:
        with pytest.raises(InvalidMessageStructureException) as exc:
            validator_finetuning.validate_messages(
                messages=[
                    UserMessage(content="foo"),
                ],
            )
        assert str(exc.value) == "Expected last role Assistant for finetuning but got user"

    def test_parallel_tool_calls_unanswered_final_calls_accepted(
        self, validator_finetuning: MistralRequestValidator
    ) -> None:
        validator_finetuning.validate_messages(
            messages=build_tool_call_messages(call_ids=("123456789", "912345678")),
        )

    def test_parallel_tool_results_wrong_order_accepted(self, validator_finetuning: MistralRequestValidator) -> None:
        validator_finetuning.validate_messages(
            messages=[
                *build_tool_call_messages(call_ids=("123456789", "912345678"), result_ids=("912345678", "123456789")),
                FinetuningAssistantMessage(content="foo"),
            ],
        )

    @staticmethod
    def _parallel_tool_extra_result_messages() -> list[ChatMessage]:
        return [
            *build_tool_call_messages(
                call_ids=("123456789", "912345678"), result_ids=("912345678", "123456789", "891234567")
            ),
            FinetuningAssistantMessage(content="foo"),
        ]

    @pytest.mark.parametrize("version", _PRE_V13_VERSIONS, ids=lambda v: v.value)
    def test_parallel_tool_extra_result_rejected_pre_v13(
        self, version: TokenizerVersion, validator_finetuning: MistralRequestValidator
    ) -> None:
        # The count-based validator rejects at the final assistant message.
        with pytest.raises(
            InvalidMessageStructureException, match=r"Not the same number of function calls and responses"
        ):
            validator_finetuning.validate_messages(messages=self._parallel_tool_extra_result_messages())

    @pytest.mark.parametrize("version", _POST_V13_VERSIONS, ids=lambda v: v.value)
    def test_parallel_tool_extra_result_rejected_post_v13(
        self, version: TokenizerVersion, validator_finetuning: MistralRequestValidator
    ) -> None:
        # The id-aware validator rejects the unknown third result id when it is consumed.
        with pytest.raises(InvalidMessageStructureException, match=r"Unexpected tool call id"):
            validator_finetuning.validate_messages(messages=self._parallel_tool_extra_result_messages())

    @staticmethod
    def _ends_with_tool_call_null_messages() -> list[ChatMessage]:
        function = FunctionCall(name="foo", arguments='{"a": 1}')
        return [
            UserMessage(content="foo"),
            FinetuningAssistantMessage(tool_calls=[ToolCall(id="123456789", function=function)]),
            ToolMessage(name="foo", content="bar", tool_call_id="123456789"),
            # tool_call id left "null" as final message
            FinetuningAssistantMessage(tool_calls=[ToolCall(function=function)]),
        ]

    @pytest.mark.parametrize("version", _PRE_V13_VERSIONS, ids=lambda v: v.value)
    def test_ends_with_tool_call_null_accepted_pre_v13(
        self, version: TokenizerVersion, validator_finetuning: MistralRequestValidator
    ) -> None:
        validator_finetuning.validate_messages(messages=self._ends_with_tool_call_null_messages())

    @pytest.mark.parametrize("version", _POST_V13_VERSIONS, ids=lambda v: v.value)
    def test_ends_with_tool_call_null_rejected_post_v13(
        self, version: TokenizerVersion, validator_finetuning: MistralRequestValidator
    ) -> None:
        with pytest.raises(
            InvalidFunctionCallException,
            match=r"Tool call id must be a non-empty string other than 'null'",
        ):
            validator_finetuning.validate_messages(messages=self._ends_with_tool_call_null_messages())

    def test_ends_with_no_tool_call(
        self, version: TokenizerVersion, validator_finetuning: MistralRequestValidator
    ) -> None:
        function = FunctionCall(name="foo", arguments='{"a": 1}')
        messages = [
            UserMessage(content="foo"),
            FinetuningAssistantMessage(tool_calls=[ToolCall(id="123456789", function=function)]),
            ToolMessage(name="foo", content="bar", tool_call_id="123456789"),
            FinetuningAssistantMessage(content="foo"),
        ]
        validator_finetuning.validate_messages(messages=messages)

    @staticmethod
    def _middle_with_tool_call_null_messages() -> list[ChatMessage]:
        function = FunctionCall(name="foo", arguments='{"a": 1}')
        return [
            UserMessage(content="foo"),
            # tool_call id left "null" as non-final message
            FinetuningAssistantMessage(tool_calls=[ToolCall(function=function)]),
            ToolMessage(name="foo", content="bar", tool_call_id="null"),
            FinetuningAssistantMessage(tool_calls=[ToolCall(function=function)]),
        ]

    @pytest.mark.parametrize("version", _PRE_V3_VERSIONS, ids=lambda v: v.value)
    def test_middle_with_tool_call_null_accepted_pre_v3(
        self, version: TokenizerVersion, validator_finetuning: MistralRequestValidator
    ) -> None:
        # The base validator has no tool-call-id rule.
        validator_finetuning.validate_messages(messages=self._middle_with_tool_call_null_messages())

    @pytest.mark.parametrize("version", _V3_UP_TO_V11_VERSIONS, ids=lambda v: v.value)
    def test_middle_with_tool_call_null_rejected_v3_to_v11(
        self, version: TokenizerVersion, validator_finetuning: MistralRequestValidator
    ) -> None:
        with pytest.raises(
            InvalidFunctionCallException,
            match=r"Tool call id of assistant message that is not last has to be defined in finetuning mode",
        ):
            validator_finetuning.validate_messages(messages=self._middle_with_tool_call_null_messages())

    @pytest.mark.parametrize("version", _POST_V13_VERSIONS, ids=lambda v: v.value)
    def test_middle_with_tool_call_null_rejected_post_v13(
        self, version: TokenizerVersion, validator_finetuning: MistralRequestValidator
    ) -> None:
        with pytest.raises(
            InvalidFunctionCallException,
            match=r"Tool call id must be a non-empty string other than 'null'",
        ):
            validator_finetuning.validate_messages(messages=self._middle_with_tool_call_null_messages())


class TestAgnosticPolicyAcrossVersions:
    r"""Agnostic-mode rules proven on every version."""

    @pytest.mark.parametrize(
        "messages",
        [
            [UserMessage(content="foo"), AssistantMessage(content="answer")],
            [UserMessage(content="foo"), UserMessage(content="follow-up")],
            [UserMessage(content="foo"), SystemMessage(content="context")],
            [
                UserMessage(content="foo"),
                AssistantMessage(
                    tool_calls=[ToolCall(id="123456789", function=FunctionCall(name="foo", arguments="{}"))]
                ),
                ToolMessage(content="result", tool_call_id="123456789"),
            ],
        ],
        ids=["assistant", "user", "system", "tool"],
    )
    def test_accepts_any_terminal_role(self, messages: _Messages, validator_agnostic: MistralRequestValidator) -> None:
        validator_agnostic.validate_messages(messages=messages)

    @pytest.mark.parametrize(
        "messages",
        [
            [AssistantMessage(content="answer")],
            [ToolMessage(content="result")],
        ],
        ids=["assistant", "tool"],
    )
    def test_retains_single_message_start_rule(
        self, messages: _Messages, validator_agnostic: MistralRequestValidator
    ) -> None:
        with pytest.raises(
            InvalidMessageStructureException,
            match=r"Conversation must start with a user message or system message",
        ):
            validator_agnostic.validate_messages(messages=messages)

    def test_allows_interrupted_tool_sequence_at_terminal_user(
        self, validator_agnostic: MistralRequestValidator
    ) -> None:
        validator_agnostic.validate_messages(
            messages=[
                *build_tool_call_messages(call_ids=("123456789",)),
                UserMessage(content="stop here"),
            ],
        )

    def test_allows_terminal_tool_call_without_response(self, validator_agnostic: MistralRequestValidator) -> None:
        validator_agnostic.validate_messages(messages=build_tool_call_messages(call_ids=("123456789",)))

    def test_rejects_unresolved_tool_call_before_later_assistant(
        self, validator_agnostic: MistralRequestValidator
    ) -> None:
        with pytest.raises(
            InvalidMessageStructureException,
            match=r"Not the same number of function calls and responses",
        ):
            validator_agnostic.validate_messages(
                messages=[
                    *build_tool_call_messages(call_ids=("123456789",)),
                    AssistantMessage(content="answer"),
                ],
            )

    @pytest.mark.parametrize("version", _PRE_V13_VERSIONS, ids=lambda v: v.value)
    def test_extra_tool_response_accepted_pre_v13(
        self, version: TokenizerVersion, validator_agnostic: MistralRequestValidator
    ) -> None:
        messages = build_tool_call_messages(call_ids=("123456789",), result_ids=("123456789", "999999999"))
        validator_agnostic.validate_messages(messages=messages)

    @pytest.mark.parametrize("version", _POST_V13_VERSIONS, ids=lambda v: v.value)
    def test_extra_tool_response_rejected_post_v13(
        self, version: TokenizerVersion, validator_agnostic: MistralRequestValidator
    ) -> None:
        messages = build_tool_call_messages(call_ids=("123456789",), result_ids=("123456789", "999999999"))
        with pytest.raises(InvalidMessageStructureException, match=r"Unexpected tool call id"):
            validator_agnostic.validate_messages(messages=messages)

    @pytest.mark.parametrize("version", _PRE_V13_VERSIONS, ids=lambda v: v.value)
    def test_duplicate_tool_response_accepted_pre_v13(
        self, version: TokenizerVersion, validator_agnostic: MistralRequestValidator
    ) -> None:
        messages = build_tool_call_messages(call_ids=("123456789",), result_ids=("123456789", "123456789"))
        validator_agnostic.validate_messages(messages=messages)

    @pytest.mark.parametrize("version", _POST_V13_VERSIONS, ids=lambda v: v.value)
    def test_duplicate_tool_response_rejected_post_v13(
        self, version: TokenizerVersion, validator_agnostic: MistralRequestValidator
    ) -> None:
        messages = build_tool_call_messages(call_ids=("123456789",), result_ids=("123456789", "123456789"))
        with pytest.raises(
            InvalidMessageStructureException,
            match=r"Duplicate tool call id in tool results",
        ):
            validator_agnostic.validate_messages(messages=messages)

    @pytest.mark.parametrize("version", _PRE_V13_VERSIONS, ids=lambda v: v.value)
    def test_final_null_tool_call_id_accepted_pre_v13(
        self, version: TokenizerVersion, validator_agnostic: MistralRequestValidator
    ) -> None:
        validator_agnostic.validate_messages(messages=build_tool_call_messages(call_ids=(None,)))

    @pytest.mark.parametrize("version", _POST_V13_VERSIONS, ids=lambda v: v.value)
    def test_final_null_tool_call_id_rejected_post_v13(
        self, version: TokenizerVersion, validator_agnostic: MistralRequestValidator
    ) -> None:
        with pytest.raises(
            InvalidFunctionCallException,
            match=r"Tool call id must be a non-empty string other than 'null'",
        ):
            validator_agnostic.validate_messages(messages=build_tool_call_messages(call_ids=(None,)))

    @pytest.mark.parametrize("version", _PRE_V3_VERSIONS, ids=lambda v: v.value)
    def test_non_final_null_tool_call_id_accepted_pre_v3(
        self, version: TokenizerVersion, validator_agnostic: MistralRequestValidator
    ) -> None:
        messages = [
            *build_tool_call_messages(call_ids=(None,)),
            UserMessage(content="continue"),
        ]
        validator_agnostic.validate_messages(messages=messages)

    @pytest.mark.parametrize("version", _V3_UP_TO_V11_VERSIONS, ids=lambda v: v.value)
    def test_non_final_null_tool_call_id_rejected_v3_to_v11(
        self, version: TokenizerVersion, validator_agnostic: MistralRequestValidator
    ) -> None:
        messages = [
            *build_tool_call_messages(call_ids=(None,)),
            UserMessage(content="continue"),
        ]
        with pytest.raises(InvalidFunctionCallException, match=r"Tool call id"):
            validator_agnostic.validate_messages(messages=messages)

    @pytest.mark.parametrize("version", _POST_V13_VERSIONS, ids=lambda v: v.value)
    def test_non_final_null_tool_call_id_rejected_post_v13(
        self, version: TokenizerVersion, validator_agnostic: MistralRequestValidator
    ) -> None:
        messages = [
            *build_tool_call_messages(call_ids=(None,)),
            UserMessage(content="continue"),
        ]
        with pytest.raises(
            InvalidFunctionCallException,
            match=r"Tool call id must be a non-empty string other than 'null'",
        ):
            validator_agnostic.validate_messages(messages=messages)

    @pytest.mark.parametrize("weight", [None, 0, 1])
    def test_accepts_valid_finetuning_weight(
        self, weight: float | None, validator_agnostic: MistralRequestValidator
    ) -> None:
        validator_agnostic.validate_messages(
            messages=[
                UserMessage(content="foo"),
                FinetuningAssistantMessage(content="answer", weight=weight),
            ],
        )

    def test_rejects_invalid_finetuning_weight(self, validator_agnostic: MistralRequestValidator) -> None:
        with pytest.raises(InvalidAssistantMessageException, match=r"Assistant message weight must be either 0 or 1"):
            validator_agnostic.validate_messages(
                messages=[
                    UserMessage(content="foo"),
                    FinetuningAssistantMessage(content="answer", weight=0.5),
                ],
            )


class TestValidateTools:
    @pytest.mark.parametrize("version", _ALL_VERSIONS, ids=lambda v: v.value)
    def test_tool_function_bad_name(self, version: TokenizerVersion) -> None:
        validator = _make_validator(version, ValidationMode.test)
        with pytest.raises(InvalidToolException, match=r"must be a-z, A-Z, 0-9"):
            validator._validate_tools(
                tools=[
                    Tool(
                        function=Function(
                            name=')_(_)~@:}>""',
                            parameters={
                                "type": "object",
                                "properties": {
                                    "location": {
                                        "type": "string",
                                        "description": "The city and state, e.g. San Francisco, CA",
                                    },
                                },
                            },
                        )
                    )
                ]
            )

    @pytest.mark.parametrize("version", _ALL_VERSIONS, ids=lambda v: v.value)
    def test_tool_function_invalid_schema(self, version: TokenizerVersion) -> None:
        validator = _make_validator(version, ValidationMode.test)
        with pytest.raises(
            InvalidToolSchemaException, match=r"^Invalid tool schema: must be a valid Draft 7 JSON Schema\.$"
        ):
            validator._validate_tools(tools=[Tool(function=Function(name="function_name", parameters={"type": 32}))])


_TOOLS_WITHOUT_USER_CASES: list[tuple[ValidationMode, _Messages]] = [
    (ValidationMode.serving, [SystemMessage(content="sys")]),
    (ValidationMode.serving, [SystemMessage(content="sys"), AssistantMessage(content="partial", prefix=True)]),
    (ValidationMode.test, [SystemMessage(content="sys")]),
    (ValidationMode.test, [SystemMessage(content="sys"), AssistantMessage(content="partial", prefix=True)]),
    (ValidationMode.agnostic, [SystemMessage(content="sys")]),
    (ValidationMode.agnostic, [SystemMessage(content="sys"), AssistantMessage(content="answer")]),
    (ValidationMode.finetuning, [SystemMessage(content="sys"), AssistantMessage(content="answer")]),
]


class TestToolsAndSettingsRequireUserMessage:
    r"""Tools and model settings encode with a user message, so they must not be dropped without one."""

    @pytest.mark.parametrize("version", _ALL_VERSIONS, ids=lambda v: v.value)
    @pytest.mark.parametrize(
        ("mode", "messages"),
        _TOOLS_WITHOUT_USER_CASES,
        ids=[f"{mode.value}-{len(messages)}msg" for mode, messages in _TOOLS_WITHOUT_USER_CASES],
    )
    def test_tools_without_user_message_rejected(
        self, version: TokenizerVersion, mode: ValidationMode, messages: _Messages
    ) -> None:
        request = InstructRequest[ChatMessage, Tool](
            messages=messages,
            available_tools=[Tool(function=Function(name="get_weather", parameters={"type": "object"}))],
        )
        with pytest.raises(
            InvalidRequestException, match=r"Request with available_tools must contain at least one user message"
        ):
            _make_validator(version, mode).validate_request(request)

    @pytest.mark.parametrize("mode", list(ValidationMode))
    @pytest.mark.parametrize(
        "settings",
        [
            ModelSettings(reasoning_effort=ReasoningEffort.high),
            ModelSettings(json_schema={"type": "object"}),
        ],
        ids=["reasoning_effort", "json_schema"],
    )
    def test_v15_settings_without_user_message_rejected(self, mode: ValidationMode, settings: ModelSettings) -> None:
        messages: _Messages = (
            [SystemMessage(content="sys"), AssistantMessage(content="answer")]
            if mode == ValidationMode.finetuning
            else [SystemMessage(content="sys")]
        )
        request = InstructRequest[ChatMessage, Tool](messages=messages, settings=settings)
        with pytest.raises(
            InvalidRequestException, match=r"Request with model settings must contain at least one user message"
        ):
            _make_validator(TokenizerVersion.v15, mode).validate_request(request)

    def test_tools_and_settings_without_user_message_rejected(self) -> None:
        request = InstructRequest[ChatMessage, Tool](
            messages=[SystemMessage(content="sys")],
            available_tools=[Tool(function=Function(name="get_weather", parameters={"type": "object"}))],
            settings=ModelSettings(reasoning_effort=ReasoningEffort.high),
        )
        with pytest.raises(
            InvalidRequestException,
            match=r"Request with available_tools and model settings must contain at least one user message",
        ):
            _make_validator(TokenizerVersion.v15, ValidationMode.serving).validate_request(request)

    @pytest.mark.parametrize("version", _ALL_VERSIONS, ids=lambda v: v.value)
    @pytest.mark.parametrize("mode", list(ValidationMode))
    def test_tools_with_user_message_accepted(self, version: TokenizerVersion, mode: ValidationMode) -> None:
        messages: _Messages = [UserMessage(content="hi")]
        if mode == ValidationMode.finetuning:
            messages.append(AssistantMessage(content="answer"))
        request = InstructRequest[ChatMessage, Tool](
            messages=messages,
            available_tools=[Tool(function=Function(name="get_weather", parameters={"type": "object"}))],
        )
        _make_validator(version, mode).validate_request(request)

    @pytest.mark.parametrize("available_tools", [None, []], ids=["none", "empty"])
    def test_no_tools_without_user_message_accepted(self, available_tools: list[Tool] | None) -> None:
        request = InstructRequest[ChatMessage, Tool](
            messages=[SystemMessage(content="sys")], available_tools=available_tools
        )
        _make_validator(TokenizerVersion.v7, ValidationMode.serving).validate_request(request)

    @pytest.mark.parametrize("version", _V7_AND_LATER_VERSIONS, ids=lambda v: v.value)
    def test_encode_system_only_with_tools_rejected(self, version: TokenizerVersion) -> None:
        tekkenizer = Tekkenizer(
            quick_vocab(),
            get_special_tokens(version),
            pattern=r".+",
            vocab_size=256 + 100,
            num_special_tokens=100,
            version=version,
            model_settings_builder=ModelSettingsBuilder.none() if version == TokenizerVersion.v15 else None,
        )
        mistral_tokenizer = MistralTokenizer(
            _INSTRUCT_TOKENIZERS[version](tekkenizer),
            validator=_make_validator(version, ValidationMode.serving),
            request_normalizer=get_normalizer(version, tekkenizer.model_settings_builder),
        )
        with pytest.raises(
            InvalidRequestException, match=r"Request with available_tools must contain at least one user message"
        ):
            mistral_tokenizer.encode_chat_completion(
                request=ChatCompletionRequest[ChatMessage](
                    messages=[SystemMessage(content="sys")],
                    tools=[Tool(function=Function(name="get_weather", parameters={"type": "object"}))],
                    model="test",
                ),
                media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
            )


@pytest.mark.parametrize(
    "version,expected_class",
    [
        (TokenizerVersion.v1, MistralRequestValidator),
        (TokenizerVersion.v2, MistralRequestValidator),
        (TokenizerVersion.v3, MistralRequestValidatorV3),
        (TokenizerVersion.v7, MistralRequestValidatorV5),
        (TokenizerVersion.v11, MistralRequestValidatorV5),
        (TokenizerVersion.v13, MistralRequestValidatorV13),
        (TokenizerVersion.v15, MistralRequestValidatorV15),
    ],
)
def test_get_validator_version_mapping(version: TokenizerVersion, expected_class: type) -> None:
    validator = _make_validator(version, ValidationMode.test)
    assert isinstance(validator, expected_class)
    assert validator._mode == ValidationMode.test


@pytest.mark.parametrize("mode", list(ValidationMode))
def test_get_validator_mode_passed_correctly(mode: ValidationMode) -> None:
    validator = _make_validator(TokenizerVersion.v2, mode)
    assert validator._mode == validator.mode == mode


_PAIRING_TOOL_CALL = ToolCall(id="abcdef123", function=FunctionCall(name="get_weather", arguments='{"city": "Paris"}'))
_PAIRING_TOOL_RESULT = ToolMessage(content="22", tool_call_id="abcdef123")
_PAIRING_USER = UserMessage(content="Thanks")
# Serving and test conversations end with a user message, finetuning and agnostic ones with an assistant answer.
_PAIRING_NEXT_MESSAGE: dict[ValidationMode, ChatMessage] = {
    ValidationMode.test: _PAIRING_USER,
    ValidationMode.serving: _PAIRING_USER,
    ValidationMode.finetuning: AssistantMessage(content="It is 22 degrees in Paris."),
    ValidationMode.agnostic: AssistantMessage(content="It is 22 degrees in Paris."),
}
_PAIRING_PREFIXES = pytest.mark.parametrize(
    "prefix", [[], [UserMessage(content="Hi")]], ids=["leading_assistant", "after_user"]
)


class TestToolCallPairingFromFirstMessage:
    r"""Tool calls and results pair the same way in first position as after a user message."""

    @_PAIRING_PREFIXES
    @pytest.mark.parametrize("mode", list(_PAIRING_NEXT_MESSAGE))
    def test_tool_call_followed_by_its_result_is_accepted(
        self, version: TokenizerVersion, mode: ValidationMode, prefix: list[ChatMessage]
    ) -> None:
        messages = [
            *prefix,
            AssistantMessage(tool_calls=[_PAIRING_TOOL_CALL]),
            _PAIRING_TOOL_RESULT,
            _PAIRING_NEXT_MESSAGE[mode],
        ]

        _make_validator(version, mode).validate_messages(messages)

    @_PAIRING_PREFIXES
    @pytest.mark.parametrize("mode", [ValidationMode.serving, ValidationMode.finetuning, ValidationMode.agnostic])
    def test_tool_call_without_result_is_rejected(
        self, version: TokenizerVersion, mode: ValidationMode, prefix: list[ChatMessage]
    ) -> None:
        messages = [*prefix, AssistantMessage(tool_calls=[_PAIRING_TOOL_CALL]), _PAIRING_NEXT_MESSAGE[mode]]

        with pytest.raises(
            InvalidMessageStructureException, match=r"Not the same number of function calls and responses"
        ):
            _make_validator(version, mode).validate_messages(messages)

    @pytest.mark.parametrize(
        ("version", "mode"),
        [
            *[(version, ValidationMode.serving) for version in _ALL_VERSIONS],
            *[(version, ValidationMode.test) for version in _POST_V13_VERSIONS],
            *[
                (version, mode)
                for version in _ALL_VERSIONS
                for mode in [ValidationMode.finetuning, ValidationMode.agnostic]
            ],
        ],
        ids=lambda param: param.value,
    )
    def test_leading_tool_result_without_call_is_rejected(
        self, version: TokenizerVersion, mode: ValidationMode
    ) -> None:
        # Only the exception type is checked: the exact message depends on which structure check runs first.
        with pytest.raises(InvalidMessageStructureException):
            _make_validator(version, mode).validate_messages([_PAIRING_TOOL_RESULT, _PAIRING_NEXT_MESSAGE[mode]])

    @pytest.mark.parametrize("tokenizer_file", ["tekken_240718.json", "tekken_240911.json"])
    def test_leading_assistant_tool_call_encodes_in_serving(self, tokenizer_file: str) -> None:
        tokenizer = MistralTokenizer.from_file(
            MistralTokenizer._data_path() / tokenizer_file, mode=ValidationMode.serving
        )
        messages: list[ChatMessage] = [
            AssistantMessage(tool_calls=[_PAIRING_TOOL_CALL]),
            _PAIRING_TOOL_RESULT,
            _PAIRING_USER,
        ]
        request = ChatCompletionRequest(messages=messages, model="test")

        tokens = tokenizer.encode_chat_completion(
            request=request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
        ).tokens

        assert tokenizer.decode(tokens, special_token_policy=SpecialTokenPolicy.KEEP) == (
            "<s>[INST][/INST][TOOL_CALLS]"
            '[{"name": "get_weather", "arguments": {"city": "Paris"}, "id": "abcdef123"}]</s>'
            '[TOOL_RESULTS]{"content": 22, "call_id": "abcdef123"}[/TOOL_RESULTS][INST]Thanks[/INST]'
        )


@pytest.mark.parametrize("version", _ALL_VERSIONS, ids=lambda v: v.value)
@pytest.mark.parametrize("mode", list(ValidationMode))
@pytest.mark.parametrize(
    "last_message", [UserMessage(content="foo"), AssistantMessage(content="foo")], ids=["user", "assistant"]
)
def test_starts_with_tool(
    version: TokenizerVersion, mode: ValidationMode, last_message: UserMessage | AssistantMessage
) -> None:
    validator = _make_validator(version=version, mode=mode)
    with pytest.raises(
        InvalidMessageStructureException, match=r"Conversation must start with a user message or system message"
    ):
        validator.validate_messages(
            messages=[ToolMessage(content="foo", tool_call_id="123456789"), last_message],
        )


@pytest.mark.parametrize("version", _ALL_VERSIONS, ids=lambda v: v.value)
@pytest.mark.parametrize("mode", list(ValidationMode))
def test_system_tool(version: TokenizerVersion, mode: ValidationMode) -> None:
    validator = _make_validator(version=version, mode=mode)
    last_message: UserMessage | AssistantMessage = UserMessage(content="foo")
    if mode == ValidationMode.finetuning:
        # Fine-tuning checks the last message first, so end with the role it expects.
        last_message = AssistantMessage(content="foo")
    with pytest.raises(InvalidMessageStructureException, match=r"Unexpected role 'tool' after role 'system'"):
        validator.validate_messages(
            messages=[
                SystemMessage(content="foo"),
                ToolMessage(content="foo", tool_call_id="123456789"),
                last_message,
            ],
        )


_NO_CONTENT_NOR_TOOL_CALLS = r"^Assistant message must have either content or tool_calls, but not none\.$"


@pytest.mark.parametrize("version", _V7_AND_LATER_VERSIONS, ids=lambda v: v.value)
@pytest.mark.parametrize("mode", list(ValidationMode))
@pytest.mark.parametrize(("content", "tool_calls"), [(None, None), ("", None), ([], None), (None, [])])
def test_rejects_assistant_without_content_nor_tool_calls(
    version: TokenizerVersion, mode: ValidationMode, content: str | list | None, tool_calls: list | None
) -> None:
    validator = _make_validator(version, mode)
    messages: _Messages = [
        UserMessage(content="a"),
        AssistantMessage(content=content, tool_calls=tool_calls),
        UserMessage(content="b"),
    ]
    if mode == ValidationMode.finetuning:
        messages.append(AssistantMessage(content="c"))
    with pytest.raises(InvalidAssistantMessageException, match=_NO_CONTENT_NOR_TOOL_CALLS):
        validator.validate_messages(messages)


@pytest.mark.parametrize("version", _V7_AND_LATER_VERSIONS, ids=lambda v: v.value)
@pytest.mark.parametrize("mode", [ValidationMode.test, ValidationMode.serving, ValidationMode.agnostic])
def test_rejects_prefix_assistant_without_content_nor_tool_calls(
    version: TokenizerVersion, mode: ValidationMode
) -> None:
    validator = _make_validator(version, mode)
    messages: _Messages = [UserMessage(content="a"), AssistantMessage(content=None, prefix=True)]
    with pytest.raises(InvalidAssistantMessageException, match=_NO_CONTENT_NOR_TOOL_CALLS):
        validator.validate_messages(messages)


# Several rules can reject the same conversation: the structure checks (leading tool message, then the
# system prompt with audio before v13) run before the per-message content checks (empty assistant message).

_MUST_START_WITH_USER_OR_SYSTEM = r"^Conversation must start with a user message or system message$"
_SYSTEM_AUDIO_BEFORE_V13 = r"This is not allowed prior to the tokenizer version 13\.$"
_INSTRUCT_TOKENIZERS = {
    TokenizerVersion.v1: InstructTokenizerV1,
    TokenizerVersion.v2: InstructTokenizerV2,
    TokenizerVersion.v3: InstructTokenizerV3,
    TokenizerVersion.v7: InstructTokenizerV7,
    TokenizerVersion.v11: InstructTokenizerV11,
    TokenizerVersion.v13: InstructTokenizerV13,
    TokenizerVersion.v15: InstructTokenizerV15,
}


def _assert_validate_and_encode_raise(
    version: TokenizerVersion,
    mode: ValidationMode,
    messages: _Messages,
    expected_exception: type[Exception],
    match: str,
) -> None:
    r"""Both `validate_messages` and `MistralTokenizer.encode_chat_completion` raise the same error."""
    with pytest.raises(expected_exception, match=match):
        _make_validator(version, mode).validate_messages(messages)
    tekkenizer = Tekkenizer(
        quick_vocab(),
        get_special_tokens(version),
        pattern=r".+",
        vocab_size=256 + 100,
        num_special_tokens=100,
        version=version,
        model_settings_builder=ModelSettingsBuilder.none() if version == TokenizerVersion.v15 else None,
    )
    mistral_tokenizer = MistralTokenizer(
        _INSTRUCT_TOKENIZERS[version](tekkenizer),
        validator=_make_validator(version, mode),
        request_normalizer=get_normalizer(version, tekkenizer.model_settings_builder),
    )
    with pytest.raises(expected_exception, match=match):
        mistral_tokenizer.encode_chat_completion(
            request=ChatCompletionRequest[ChatMessage](messages=messages, model="test"),
            media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
        )


def _end_for_mode(mode: ValidationMode, messages: _Messages) -> _Messages:
    r"""Fine-tuning conversations end with an assistant message; the other modes end with the user turn."""
    return [*messages, AssistantMessage(content="c")] if mode == ValidationMode.finetuning else messages


@pytest.mark.parametrize("version", _ALL_VERSIONS, ids=lambda v: v.value)
@pytest.mark.parametrize("mode", list(ValidationMode))
@pytest.mark.parametrize("empty_content", [None, ""])
@pytest.mark.parametrize("with_user_turns", [False, True], ids=["tool-assistant", "tool-user-assistant-user"])
def test_leading_tool_wins_over_empty_assistant(
    version: TokenizerVersion, mode: ValidationMode, empty_content: str | None, with_user_turns: bool
) -> None:
    messages: _Messages = [ToolMessage(content="r", tool_call_id="123456789"), AssistantMessage(content=empty_content)]
    if with_user_turns:
        messages = _end_for_mode(mode, [messages[0], UserMessage(content="a"), messages[1], UserMessage(content="b")])
    _assert_validate_and_encode_raise(
        version, mode, messages, InvalidMessageStructureException, _MUST_START_WITH_USER_OR_SYSTEM
    )


@pytest.mark.parametrize("mode", list(ValidationMode))
@pytest.mark.parametrize(
    ("version", "expected_exception", "match"),
    [
        (TokenizerVersion.v7, InvalidMessageStructureException, _SYSTEM_AUDIO_BEFORE_V13),
        (TokenizerVersion.v11, InvalidMessageStructureException, _SYSTEM_AUDIO_BEFORE_V13),
        (TokenizerVersion.v13, InvalidAssistantMessageException, _NO_CONTENT_NOR_TOOL_CALLS),
        (TokenizerVersion.v15, InvalidAssistantMessageException, _NO_CONTENT_NOR_TOOL_CALLS),
    ],
)
def test_system_prompt_with_audio_wins_over_empty_assistant(
    version: TokenizerVersion,
    expected_exception: type[Exception],
    match: str,
    mode: ValidationMode,
    audio_content_chunk: AudioChunk | AudioURLChunk,
) -> None:
    messages = _end_for_mode(
        mode,
        [
            SystemMessage(content="s"),
            UserMessage(content=[audio_content_chunk]),
            AssistantMessage(content=None),
            UserMessage(content="b"),
        ],
    )
    _assert_validate_and_encode_raise(version, mode, messages, expected_exception, match)


@pytest.mark.parametrize("version", _V7_AND_LATER_VERSIONS, ids=lambda v: v.value)
@pytest.mark.parametrize("mode", list(ValidationMode))
@pytest.mark.parametrize("with_empty_assistant", [False, True])
def test_leading_tool_wins_over_system_prompt_with_audio(
    version: TokenizerVersion,
    mode: ValidationMode,
    with_empty_assistant: bool,
    audio_content_chunk: AudioChunk | AudioURLChunk,
) -> None:
    messages: _Messages = [
        ToolMessage(content="r", tool_call_id="123456789"),
        UserMessage(content=[audio_content_chunk]),
        SystemMessage(content="s"),
        UserMessage(content="q"),
    ]
    if with_empty_assistant:
        messages += [AssistantMessage(content=None), UserMessage(content="r")]
    _assert_validate_and_encode_raise(
        version, mode, _end_for_mode(mode, messages), InvalidMessageStructureException, _MUST_START_WITH_USER_OR_SYSTEM
    )


_V3_AND_LATER_VERSIONS = [version for version in _ALL_VERSIONS if version >= TokenizerVersion.v3]

_MEDIA_CAPABILITY_SPECS: list[
    tuple[list[TokenizerVersion], Callable[[list[Any]], _Messages], tuple[str, ...], str, type[Exception], str]
] = [
    (_V3_AND_LATER_VERSIONS, _user_convo, ("image", "image_url"), "image", InvalidUserMessageException, "user"),
    ([TokenizerVersion.v15], _tool_convo, ("image", "image_url"), "image", InvalidToolMessageException, "tool"),
    (_V7_AND_LATER_VERSIONS, _user_convo, ("audio", "audio_url"), "audio", InvalidUserMessageException, "user"),
    (_V7_AND_LATER_VERSIONS, _system_convo, ("audio",), "audio", InvalidSystemPromptException, "system"),
    ([TokenizerVersion.v15], _tool_convo, ("audio", "audio_url"), "audio", InvalidToolMessageException, "tool"),
]
_MEDIA_CAPABILITY_CASES = [
    pytest.param(version, convo, chunk_name, media, exc_cls, role, id=f"{version.value}-{role}-{chunk_name}")
    for versions, convo, chunk_names, media, exc_cls, role in _MEDIA_CAPABILITY_SPECS
    for version in versions
    for chunk_name in chunk_names
]


class TestTokenizerCapabilityValidation:
    r"""Capability-aware validation driven by explicit `image_config`, `audio_config`, and `special_tokens`."""

    @pytest.mark.parametrize(
        ("version", "convo_builder", "chunk_name", "media_kind", "exc_cls", "role"),
        _MEDIA_CAPABILITY_CASES,
    )
    @pytest.mark.parametrize("mode", list(ValidationMode))
    def test_media_chunks_require_config(
        self,
        version: TokenizerVersion,
        convo_builder: Callable[[list[Any]], _Messages],
        chunk_name: str,
        media_kind: str,
        exc_cls: type[Exception],
        role: str,
        mode: ValidationMode,
    ) -> None:
        messages = _end_for_mode(mode, convo_builder(get_content_chunks((chunk_name,))))
        expected_match = rf"{media_kind.capitalize()} chunks in {role} message are not supported"

        if media_kind == "image":
            get_validator(
                version,
                mode,
                image_config=_dummy_image_config(),
                audio_config=None,
                special_tokens=frozenset(),
            ).validate_messages(messages)
            with pytest.raises(exc_cls, match=expected_match):
                get_validator(
                    version,
                    mode,
                    image_config=None,
                    audio_config=_dummy_audio_config(),
                    special_tokens=frozenset(),
                ).validate_messages(messages)
        else:
            get_validator(
                version,
                mode,
                image_config=None,
                audio_config=_dummy_audio_config(),
                special_tokens=frozenset(),
            ).validate_messages(messages)
            with pytest.raises(exc_cls, match=expected_match):
                get_validator(
                    version,
                    mode,
                    image_config=_dummy_image_config(),
                    audio_config=None,
                    special_tokens=frozenset(),
                ).validate_messages(messages)

    @pytest.mark.parametrize(
        ("version", "convo_builder", "exc_cls", "role"),
        [
            (TokenizerVersion.v13, _assistant_convo, InvalidAssistantMessageException, "assistant"),
            (TokenizerVersion.v15, _assistant_convo, InvalidAssistantMessageException, "assistant"),
            (TokenizerVersion.v13, _system_convo, InvalidSystemPromptException, "system"),
        ],
        ids=["v13-assistant", "v15-assistant", "v13-system"],
    )
    @pytest.mark.parametrize("mode", list(ValidationMode))
    @pytest.mark.parametrize(
        "missing_tokens",
        [
            frozenset(),
            frozenset({SpecialTokens.begin_think}),
            frozenset({SpecialTokens.end_think}),
        ],
        ids=["none", "missing-end-think", "missing-begin-think"],
    )
    def test_think_chunks_require_think_special_tokens(
        self,
        version: TokenizerVersion,
        convo_builder: Callable[[list[Any]], _Messages],
        exc_cls: type[Exception],
        role: str,
        mode: ValidationMode,
        missing_tokens: frozenset[SpecialTokens],
    ) -> None:
        messages = _end_for_mode(mode, convo_builder([ThinkChunk(thinking="plan")]))

        get_validator(
            version,
            mode,
            image_config=None,
            audio_config=None,
            special_tokens=frozenset({SpecialTokens.begin_think, SpecialTokens.end_think}),
        ).validate_messages(messages)

        with pytest.raises(exc_cls, match=rf"Thinking chunks in {role} message"):
            get_validator(
                version,
                mode,
                image_config=None,
                audio_config=None,
                special_tokens=missing_tokens,
            ).validate_messages(messages)

    @pytest.mark.parametrize("version", _ALL_VERSIONS, ids=lambda v: v.value)
    @pytest.mark.parametrize("mode", list(ValidationMode))
    @pytest.mark.parametrize(
        "missing_tokens",
        [
            frozenset(),
            frozenset({SpecialTokens.prefix}),
            frozenset({SpecialTokens.suffix}),
        ],
        ids=["none", "missing-suffix", "missing-prefix"],
    )
    def test_validate_fim_request_requires_prefix_and_suffix(
        self, version: TokenizerVersion, mode: ValidationMode, missing_tokens: frozenset[SpecialTokens]
    ) -> None:
        fim_request = FIMRequest(prompt="def f(", suffix="return 1")

        assert (
            get_validator(
                version,
                mode,
                image_config=None,
                audio_config=None,
                special_tokens=frozenset({SpecialTokens.prefix, SpecialTokens.suffix}),
            ).validate_fim_request(fim_request)
            is fim_request
        )

        with pytest.raises(InvalidRequestException, match=r"FIM is not supported by this tokenizer"):
            get_validator(
                version,
                mode,
                image_config=None,
                audio_config=None,
                special_tokens=missing_tokens,
            ).validate_fim_request(fim_request)

    def test_validate_fim_request_rejects_non_fim_request(self) -> None:
        validator = _make_validator(TokenizerVersion.v3, ValidationMode.serving)
        with pytest.raises(InvalidRequestException, match=r"validate_fim_request expects a FIMRequest"):
            validator.validate_fim_request("not-a-fim-request")  # type: ignore[arg-type]

    @pytest.mark.parametrize("version", _PRE_V7_VERSIONS, ids=lambda v: v.value)
    def test_validate_transcription_request_rejects_pre_v7(self, version: TokenizerVersion) -> None:
        validator = _make_validator(version, ValidationMode.serving)
        request = TranscriptionRequest(audio=b"audio", language=None, target_streaming_delay_ms=None)
        with pytest.raises(UnsupportedTokenizerFeatureException, match=r"Transcription is not supported"):
            validator.validate_transcription_request(request)

    def test_validate_transcription_request_rejects_non_transcription_request(self) -> None:
        validator = _make_validator(TokenizerVersion.v7, ValidationMode.serving)
        with pytest.raises(InvalidRequestException, match=r"validate_transcription_request expects"):
            validator.validate_transcription_request("not-a-request")  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("audio_config", "special_tokens", "request_obj", "expected_error", "match"),
        [
            pytest.param(
                _dummy_audio_config(transcription_format=TranscriptionFormat.INSTRUCT),
                frozenset({SpecialTokens.transcribe, SpecialTokens.begin_audio, SpecialTokens.audio}),
                TranscriptionRequest(audio=b"audio", streaming=StreamingMode.DISABLED, language=None),
                None,
                None,
                id="instruct-valid",
            ),
            pytest.param(
                _dummy_audio_config(transcription_format=TranscriptionFormat.STREAMING),
                frozenset({SpecialTokens.streaming_pad}),
                TranscriptionRequest(audio=b"audio", streaming=StreamingMode.OFFLINE, language=None),
                None,
                None,
                id="streaming-offline-valid",
            ),
            pytest.param(
                _dummy_audio_config(transcription_format=TranscriptionFormat.STREAMING),
                frozenset({SpecialTokens.streaming_pad}),
                TranscriptionRequest(audio="", streaming=StreamingMode.ONLINE, language=None),
                None,
                None,
                id="streaming-online-valid",
            ),
            pytest.param(
                None,
                frozenset(SpecialTokens),
                TranscriptionRequest(audio=b"audio", streaming=StreamingMode.DISABLED, language=None),
                UnsupportedTokenizerFeatureException,
                r"does not provide an audio encoder for transcription",
                id="no-audio-config",
            ),
            pytest.param(
                _dummy_audio_config(transcription_format=TranscriptionFormat.INSTRUCT),
                frozenset(SpecialTokens),
                TranscriptionRequest(audio=b"audio", streaming=StreamingMode.OFFLINE, language=None),
                InvalidRequestException,
                r"Instruct transcription requires streaming mode DISABLED, got OFFLINE\.",
                id="instruct-rejects-offline",
            ),
            pytest.param(
                _dummy_audio_config(transcription_format=TranscriptionFormat.INSTRUCT),
                frozenset({SpecialTokens.begin_audio, SpecialTokens.audio}),
                TranscriptionRequest(audio=b"audio", streaming=StreamingMode.DISABLED, language=None),
                UnsupportedTokenizerFeatureException,
                r"the TRANSCRIBE marker required for transcription",
                id="instruct-missing-transcribe",
            ),
            pytest.param(
                _dummy_audio_config(transcription_format=TranscriptionFormat.INSTRUCT),
                frozenset({SpecialTokens.transcribe, SpecialTokens.audio}),
                TranscriptionRequest(audio=b"audio", streaming=StreamingMode.DISABLED, language=None),
                UnsupportedTokenizerFeatureException,
                r"the begin_audio marker required for transcription",
                id="instruct-missing-begin-audio",
            ),
            pytest.param(
                _dummy_audio_config(transcription_format=TranscriptionFormat.INSTRUCT),
                frozenset({SpecialTokens.transcribe, SpecialTokens.begin_audio}),
                TranscriptionRequest(audio=b"audio", streaming=StreamingMode.DISABLED, language=None),
                UnsupportedTokenizerFeatureException,
                r"the audio marker required for transcription",
                id="instruct-missing-audio",
            ),
            pytest.param(
                _dummy_audio_config(transcription_format=TranscriptionFormat.STREAMING),
                frozenset({SpecialTokens.streaming_pad}),
                TranscriptionRequest(audio=b"audio", streaming=StreamingMode.DISABLED, language=None),
                InvalidRequestException,
                r"Streaming transcription requires mode OFFLINE or ONLINE, got DISABLED\.",
                id="streaming-rejects-disabled",
            ),
            pytest.param(
                _dummy_audio_config(transcription_format=TranscriptionFormat.STREAMING),
                frozenset(),
                TranscriptionRequest(audio="", streaming=StreamingMode.ONLINE, language=None),
                UnsupportedTokenizerFeatureException,
                r"the streaming_pad marker required for transcription",
                id="streaming-missing-pad",
            ),
            pytest.param(
                _dummy_audio_config(transcription_format=TranscriptionFormat.STREAMING),
                frozenset({SpecialTokens.streaming_pad}),
                TranscriptionRequest(audio="YWJj", streaming=StreamingMode.ONLINE, language=None),
                InvalidRequestException,
                r"Online streaming transcription requests must not contain audio",
                id="streaming-online-non-empty-audio",
            ),
        ],
    )
    def test_validate_transcription_request_capabilities(
        self,
        audio_config: AudioConfig | None,
        special_tokens: frozenset[SpecialTokens],
        request_obj: TranscriptionRequest,
        expected_error: type[Exception] | None,
        match: str | None,
    ) -> None:
        validator = get_validator(
            TokenizerVersion.v7,
            ValidationMode.serving,
            image_config=None,
            audio_config=audio_config,
            special_tokens=special_tokens,
        )
        if expected_error is None:
            assert validator.validate_transcription_request(request_obj) is request_obj
        else:
            with pytest.raises(expected_error, match=match):
                validator.validate_transcription_request(request_obj)

    @pytest.mark.parametrize("version", _PRE_V7_VERSIONS, ids=lambda v: v.value)
    def test_validate_speech_request_rejects_pre_v7(self, version: TokenizerVersion) -> None:
        validator = _make_validator(version, ValidationMode.serving)
        request = SpeechRequest(input="hello", voice="preset")
        with pytest.raises(UnsupportedTokenizerFeatureException, match=r"Speech request is not supported"):
            validator.validate_speech_request(request)

    def test_validate_speech_request_rejects_non_speech_request(self) -> None:
        validator = _make_validator(TokenizerVersion.v7, ValidationMode.serving)
        with pytest.raises(InvalidRequestException, match=r"validate_speech_request expects"):
            validator.validate_speech_request("not-a-request")  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("audio_config", "special_tokens", "request_obj", "expected_error", "match"),
        [
            pytest.param(
                _dummy_audio_config(voice_num_audio_tokens={"preset": 16}),
                frozenset(
                    {
                        SpecialTokens.begin_audio,
                        SpecialTokens.audio,
                        SpecialTokens.text_to_audio,
                        SpecialTokens.audio_to_text,
                    }
                ),
                SpeechRequest(input="hello", voice="preset"),
                None,
                None,
                id="preset-voice-valid",
            ),
            pytest.param(
                _dummy_audio_config(),
                frozenset(
                    {
                        SpecialTokens.begin_audio,
                        SpecialTokens.audio,
                        SpecialTokens.text_to_audio,
                        SpecialTokens.audio_to_text,
                    }
                ),
                SpeechRequest(input="hello", ref_audio="YWJj", voice="ignored-unknown"),
                None,
                None,
                id="ref-audio-takes-precedence-over-voice",
            ),
            pytest.param(
                None,
                frozenset(SpecialTokens),
                SpeechRequest(input="hello", voice="preset"),
                UnsupportedTokenizerFeatureException,
                r"does not provide an audio encoder for speech",
                id="no-audio-config",
            ),
            pytest.param(
                _dummy_audio_config(),
                frozenset(SpecialTokens),
                SpeechRequest(input="hello", voice="preset"),
                UnsupportedTokenizerFeatureException,
                r"(?i)preset voices.*not configured",
                id="missing-voice-map",
            ),
            pytest.param(
                _dummy_audio_config(voice_num_audio_tokens={"preset": 16}),
                frozenset(SpecialTokens),
                SpeechRequest(input="hello", voice="unknown"),
                InvalidRequestException,
                r"Unknown voice, expected one of \['preset'\]\.",
                id="unknown-voice",
            ),
            pytest.param(
                _dummy_audio_config(voice_num_audio_tokens={"preset": 16}),
                frozenset({SpecialTokens.audio, SpecialTokens.text_to_audio, SpecialTokens.audio_to_text}),
                SpeechRequest(input="hello", voice="preset"),
                UnsupportedTokenizerFeatureException,
                r"the begin_audio marker required for speech",
                id="missing-begin-audio",
            ),
            pytest.param(
                _dummy_audio_config(voice_num_audio_tokens={"preset": 16}),
                frozenset({SpecialTokens.begin_audio, SpecialTokens.text_to_audio, SpecialTokens.audio_to_text}),
                SpeechRequest(input="hello", voice="preset"),
                UnsupportedTokenizerFeatureException,
                r"the audio marker required for speech",
                id="missing-audio",
            ),
            pytest.param(
                _dummy_audio_config(voice_num_audio_tokens={"preset": 16}),
                frozenset({SpecialTokens.begin_audio, SpecialTokens.audio, SpecialTokens.audio_to_text}),
                SpeechRequest(input="hello", voice="preset"),
                UnsupportedTokenizerFeatureException,
                r"the text_to_audio marker required for speech",
                id="missing-text-to-audio",
            ),
            pytest.param(
                _dummy_audio_config(voice_num_audio_tokens={"preset": 16}),
                frozenset({SpecialTokens.begin_audio, SpecialTokens.audio, SpecialTokens.text_to_audio}),
                SpeechRequest(input="hello", voice="preset"),
                UnsupportedTokenizerFeatureException,
                r"the audio_to_text marker required for speech",
                id="missing-audio-to-text",
            ),
        ],
    )
    def test_validate_speech_request_capabilities(
        self,
        audio_config: AudioConfig | None,
        special_tokens: frozenset[SpecialTokens],
        request_obj: SpeechRequest,
        expected_error: type[Exception] | None,
        match: str | None,
    ) -> None:
        validator = get_validator(
            TokenizerVersion.v7,
            ValidationMode.serving,
            image_config=None,
            audio_config=audio_config,
            special_tokens=special_tokens,
        )
        if expected_error is None:
            assert validator.validate_speech_request(request_obj) is request_obj
        else:
            with pytest.raises(expected_error, match=match):
                validator.validate_speech_request(request_obj)

    @pytest.mark.parametrize("missing_kwarg", ["image_config", "audio_config", "special_tokens"])
    def test_capability_kwargs_are_required(self, missing_kwarg: str) -> None:
        kwargs: dict[str, Any] = {
            "image_config": None,
            "audio_config": None,
            "special_tokens": frozenset(),
        }
        del kwargs[missing_kwarg]
        with pytest.raises(TypeError, match=missing_kwarg):
            get_validator(TokenizerVersion.v3, ValidationMode.serving, **kwargs)
        with pytest.raises(TypeError, match=missing_kwarg):
            MistralRequestValidatorV3(ValidationMode.serving, **kwargs)


@pytest.mark.parametrize("validator_cls", [MistralRequestValidator, MistralRequestValidatorV13])
def test_unexpected_validation_mode_raises(validator_cls: type[MistralRequestValidator]) -> None:
    validator = validator_cls(
        mode="unexpected",  # type: ignore[arg-type]
        image_config=None,
        audio_config=None,
        special_tokens=frozenset(),
    )
    with pytest.raises(expected_exception=AssertionError):
        validator._validate_last_message(message=UserMessage(content="hi"))
    with pytest.raises(expected_exception=AssertionError):
        validator._validate_tool_calls_followed_by_tool_messages(messages=[UserMessage(content="hi")])
