r"""Public v15 chat recipes and cases from the legacy v15 selectors."""

from collections.abc import Callable

from mistral_common.exceptions import (
    InvalidAssistantMessageException,
    InvalidRequestException,
    InvalidSystemPromptException,
    InvalidToolMessageException,
    InvalidUserMessageException,
)
from mistral_common.protocol.instruct.chunk import AudioChunk, AudioURLChunk, ImageURLChunk, TextChunk
from mistral_common.protocol.instruct.messages import (
    AssistantMessage,
    ChatMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.request import ChatCompletionRequest, ReasoningEffort
from mistral_common.protocol.instruct.tool_calls import FunctionCall, ToolCall
from tests.fixtures.audio import get_dummy_audio_chunk, get_dummy_audio_url_chunk
from tests.integration.chat_cases import PublicChatErrorCase, PublicChatSuccessCase
from tests.integration.chat_recipes import (
    ASSISTANT_THINK,
    CALL_ID_SLASH,
    CALL_ID_X,
    PREFIXED_FINAL,
    REVERSED_TOOL_RESULTS,
    ChatRecipe,
    build_function_tool,
    build_image_url_chunk,
    build_math_interpreter_tool,
    build_red_image,
    build_two_tool_call_messages,
    build_user_media_request,
)
from tests.integration.tokenizer_configurations import (
    PINNED_V15_IMAGE_SETTINGS_TEST,
    SYNTHETIC_V15_ALL_EFFORTS_DEFAULT_MAX_TEST,
    SYNTHETIC_V15_ALL_EFFORTS_TEST,
    SYNTHETIC_V15_AUDIO_TEST,
    SYNTHETIC_V15_NO_SETTINGS_TEST,
    SYNTHETIC_V15_REASONING_NONE_ONLY_TEST,
)


def _build_settings_request(
    *, reasoning_effort: ReasoningEffort | None, include_tools: bool
) -> ChatCompletionRequest[ChatMessage]:
    r"""Build fresh settings messages with optional available tools.

    Args:
        reasoning_effort: Requested reasoning effort, or `None` when absent.
        include_tools: Whether the request carries the v15 math tool.

    Returns:
        A fresh public chat request.
    """
    return ChatCompletionRequest[ChatMessage](
        messages=build_two_tool_call_messages(tool_results=(("R1", "123456789"), ("R2", "999999999"))),
        tools=[build_math_interpreter_tool()] if include_tools else None,
        reasoning_effort=reasoning_effort,
    )


def _settings_recipe(*, recipe_id: str, reasoning_effort: ReasoningEffort | None, include_tools: bool) -> ChatRecipe:
    r"""Bind v15 settings inputs to a recipe that constructs fresh requests.

    Args:
        recipe_id: Stable identity for the recipe.
        reasoning_effort: Requested reasoning effort, or `None` when absent.
        include_tools: Whether the request carries the v15 math tool.

    Returns:
        A recipe that builds a fresh request each time.
    """

    def build() -> ChatCompletionRequest[ChatMessage]:
        return _build_settings_request(reasoning_effort=reasoning_effort, include_tools=include_tools)

    return ChatRecipe(recipe_id=recipe_id, build=build)


def _dummy_image_url_chunk() -> ImageURLChunk:
    r"""Build a fresh 4x4 red PNG data URL for an image request."""
    return build_image_url_chunk(image=build_red_image())


def _build_tool_multimodal_request(
    *, content_chunk: AudioChunk | AudioURLChunk | ImageURLChunk
) -> ChatCompletionRequest[ChatMessage]:
    r"""Build the v15 tool-result request with the supplied fresh media chunk.

    Args:
        content_chunk: Audio or image content appended to the tool result.

    Returns:
        A fresh public request with one tool call and result.
    """
    return ChatCompletionRequest[ChatMessage](
        messages=[
            UserMessage(content="Use the tool"),
            AssistantMessage(tool_calls=[ToolCall(id="test12345", function=FunctionCall(name="fn", arguments="{}"))]),
            ToolMessage(
                content=[TextChunk(text="result"), content_chunk],
                tool_call_id="test12345",
            ),
        ],
        tools=[build_function_tool(name="fn", description="test", parameters={})],
    )


def _tool_media_recipe(
    *, recipe_id: str, content_factory: Callable[[], AudioChunk | AudioURLChunk | ImageURLChunk]
) -> ChatRecipe:
    r"""Create a tool recipe that obtains a new media chunk per request.

    Args:
        recipe_id: Stable identity for the recipe.
        content_factory: Function returning a fresh media chunk.

    Returns:
        A recipe that builds a fresh multimodal request each time.
    """

    def build() -> ChatCompletionRequest[ChatMessage]:
        return _build_tool_multimodal_request(content_chunk=content_factory())

    return ChatRecipe(recipe_id=recipe_id, build=build)


def _build_system_audio() -> ChatCompletionRequest[ChatMessage]:
    r"""Build the legacy system-audio request with a fresh waveform chunk."""
    return ChatCompletionRequest[ChatMessage](
        messages=[
            SystemMessage(content=[TextChunk(text="System with content"), get_dummy_audio_chunk()]),
            UserMessage(content="Hello"),
        ]
    )


def _user_media_recipe(
    *, recipe_id: str, content_factory: Callable[[], AudioChunk | AudioURLChunk | ImageURLChunk]
) -> ChatRecipe:
    r"""Create a user recipe that obtains a new media chunk per request.

    Args:
        recipe_id: Stable identity for the recipe.
        content_factory: Function returning a fresh media chunk.

    Returns:
        A recipe that builds a fresh multimodal request each time.
    """

    def build() -> ChatCompletionRequest[ChatMessage]:
        return build_user_media_request(prompt="Here is content", content_chunk=content_factory())

    return ChatRecipe(recipe_id=recipe_id, build=build)


_V15_SETTINGS_ABSENT = _settings_recipe(recipe_id="v15-settings-absent", reasoning_effort=None, include_tools=False)
_V15_SETTINGS_BY_EFFORT = {
    effort: _settings_recipe(recipe_id=f"v15-settings-{effort.value}", reasoning_effort=effort, include_tools=False)
    for effort in ReasoningEffort
}
_V15_SETTINGS_NONE = _V15_SETTINGS_BY_EFFORT[ReasoningEffort.none]
_V15_SETTINGS_HIGH = _V15_SETTINGS_BY_EFFORT[ReasoningEffort.high]
_POLICY_ABSENT = _settings_recipe(recipe_id="v15-policy-absent", reasoning_effort=None, include_tools=True)
_POLICY_NONE = _settings_recipe(recipe_id="v15-policy-none", reasoning_effort=ReasoningEffort.none, include_tools=True)
_POLICY_HIGH = _settings_recipe(recipe_id="v15-policy-high", reasoning_effort=ReasoningEffort.high, include_tools=True)
_TOOL_AUDIO = _tool_media_recipe(recipe_id="v15-tool-audio", content_factory=get_dummy_audio_chunk)
_TOOL_AUDIO_URL = _tool_media_recipe(recipe_id="v15-tool-audio-url", content_factory=get_dummy_audio_url_chunk)
_TOOL_IMAGE_URL = _tool_media_recipe(recipe_id="v15-tool-image-url", content_factory=_dummy_image_url_chunk)
_SYSTEM_AUDIO = ChatRecipe(recipe_id="v15-system-audio", build=_build_system_audio)
_USER_AUDIO = _user_media_recipe(recipe_id="v15-user-audio", content_factory=get_dummy_audio_chunk)
_USER_AUDIO_URL = _user_media_recipe(recipe_id="v15-user-audio-url", content_factory=get_dummy_audio_url_chunk)
_USER_IMAGE_URL = _user_media_recipe(recipe_id="v15-user-image-url", content_factory=_dummy_image_url_chunk)
V15_USER_IMAGE_URL_CASE = PublicChatSuccessCase(
    case_id="chat-v15-user-image-url",
    recipe=_USER_IMAGE_URL,
    configuration=PINNED_V15_IMAGE_SETTINGS_TEST,
)

V15_SUCCESS_CASES: tuple[PublicChatSuccessCase, ...] = (
    PublicChatSuccessCase(
        case_id="chat-v15-reversed-results",
        recipe=REVERSED_TOOL_RESULTS,
        configuration=PINNED_V15_IMAGE_SETTINGS_TEST,
    ),
    PublicChatSuccessCase(case_id="chat-v15-call-id-x", recipe=CALL_ID_X, configuration=PINNED_V15_IMAGE_SETTINGS_TEST),
    PublicChatSuccessCase(
        case_id="chat-v15-call-id-slash", recipe=CALL_ID_SLASH, configuration=PINNED_V15_IMAGE_SETTINGS_TEST
    ),
    PublicChatSuccessCase(
        case_id="chat-v15-policy-absent-both", recipe=_POLICY_ABSENT, configuration=PINNED_V15_IMAGE_SETTINGS_TEST
    ),
    PublicChatSuccessCase(
        case_id="chat-v15-policy-none-both", recipe=_POLICY_NONE, configuration=PINNED_V15_IMAGE_SETTINGS_TEST
    ),
    PublicChatSuccessCase(
        case_id="chat-v15-policy-high-both", recipe=_POLICY_HIGH, configuration=PINNED_V15_IMAGE_SETTINGS_TEST
    ),
    PublicChatSuccessCase(
        case_id="chat-v15-policy-none-only", recipe=_POLICY_NONE, configuration=SYNTHETIC_V15_REASONING_NONE_ONLY_TEST
    ),
    PublicChatSuccessCase(
        case_id="chat-v15-policy-none-no-builder",
        recipe=_POLICY_NONE,
        configuration=SYNTHETIC_V15_NO_SETTINGS_TEST,
    ),
    PublicChatSuccessCase(
        case_id="chat-v15-ignore-absent-no-builder",
        recipe=_V15_SETTINGS_ABSENT,
        configuration=SYNTHETIC_V15_NO_SETTINGS_TEST,
    ),
    PublicChatSuccessCase(
        case_id="chat-v15-ignore-none-no-builder",
        recipe=_V15_SETTINGS_NONE,
        configuration=SYNTHETIC_V15_NO_SETTINGS_TEST,
    ),
    PublicChatSuccessCase(
        case_id="chat-v15-default-absent", recipe=_V15_SETTINGS_ABSENT, configuration=PINNED_V15_IMAGE_SETTINGS_TEST
    ),
    PublicChatSuccessCase(
        case_id="chat-v15-default-none", recipe=_V15_SETTINGS_NONE, configuration=PINNED_V15_IMAGE_SETTINGS_TEST
    ),
    PublicChatSuccessCase(
        case_id="chat-v15-default-high", recipe=_V15_SETTINGS_HIGH, configuration=PINNED_V15_IMAGE_SETTINGS_TEST
    ),
    *(
        PublicChatSuccessCase(
            case_id=f"chat-v15-default-{effort.value}",
            recipe=_V15_SETTINGS_BY_EFFORT[effort],
            configuration=SYNTHETIC_V15_ALL_EFFORTS_TEST,
        )
        for effort in ReasoningEffort
        if effort not in (ReasoningEffort.none, ReasoningEffort.high)
    ),
    PublicChatSuccessCase(
        case_id="chat-v15-default-max-absent",
        recipe=_V15_SETTINGS_ABSENT,
        configuration=SYNTHETIC_V15_ALL_EFFORTS_DEFAULT_MAX_TEST,
    ),
    *(
        PublicChatSuccessCase(
            case_id=f"chat-v15-default-max-{effort.value}",
            recipe=_V15_SETTINGS_BY_EFFORT[effort],
            configuration=SYNTHETIC_V15_ALL_EFFORTS_DEFAULT_MAX_TEST,
        )
        for effort in ReasoningEffort
    ),
    PublicChatSuccessCase(
        case_id="chat-v15-prefixed-final", recipe=PREFIXED_FINAL, configuration=PINNED_V15_IMAGE_SETTINGS_TEST
    ),
    PublicChatSuccessCase(case_id="chat-v15-tool-audio", recipe=_TOOL_AUDIO, configuration=SYNTHETIC_V15_AUDIO_TEST),
    PublicChatSuccessCase(
        case_id="chat-v15-tool-audio-url", recipe=_TOOL_AUDIO_URL, configuration=SYNTHETIC_V15_AUDIO_TEST
    ),
    PublicChatSuccessCase(
        case_id="chat-v15-tool-image-url", recipe=_TOOL_IMAGE_URL, configuration=PINNED_V15_IMAGE_SETTINGS_TEST
    ),
    PublicChatSuccessCase(
        case_id="chat-v15-system-audio", recipe=_SYSTEM_AUDIO, configuration=SYNTHETIC_V15_AUDIO_TEST
    ),
    PublicChatSuccessCase(case_id="chat-v15-user-audio", recipe=_USER_AUDIO, configuration=SYNTHETIC_V15_AUDIO_TEST),
    PublicChatSuccessCase(
        case_id="chat-v15-user-audio-url", recipe=_USER_AUDIO_URL, configuration=SYNTHETIC_V15_AUDIO_TEST
    ),
    V15_USER_IMAGE_URL_CASE,
)

V15_ERROR_CASES: tuple[PublicChatErrorCase, ...] = (
    PublicChatErrorCase(
        case_id="chat-v15-policy-high-forbidden",
        recipe=_POLICY_HIGH,
        configuration=SYNTHETIC_V15_REASONING_NONE_ONLY_TEST,
        expected_exception=InvalidRequestException,
        message_pattern=r"should be one of",
    ),
    PublicChatErrorCase(
        case_id="chat-v15-no-image-user-image-rejected",
        recipe=_USER_IMAGE_URL,
        configuration=SYNTHETIC_V15_NO_SETTINGS_TEST,
        expected_exception=InvalidUserMessageException,
        message_pattern=r"Image chunks in user message are not supported",
    ),
    PublicChatErrorCase(
        case_id="chat-v15-no-image-tool-image-rejected",
        recipe=_TOOL_IMAGE_URL,
        configuration=SYNTHETIC_V15_AUDIO_TEST,
        expected_exception=InvalidToolMessageException,
        message_pattern=r"Image chunks in tool message are not supported",
    ),
    PublicChatErrorCase(
        case_id="chat-v15-no-audio-user-audio-rejected",
        recipe=_USER_AUDIO,
        configuration=SYNTHETIC_V15_NO_SETTINGS_TEST,
        expected_exception=InvalidUserMessageException,
        message_pattern=r"Audio chunks in user message are not supported",
    ),
    PublicChatErrorCase(
        case_id="chat-v15-no-audio-system-audio-rejected",
        recipe=_SYSTEM_AUDIO,
        configuration=SYNTHETIC_V15_NO_SETTINGS_TEST,
        expected_exception=InvalidSystemPromptException,
        message_pattern=r"Audio chunks in system message are not supported",
    ),
    PublicChatErrorCase(
        case_id="chat-v15-no-audio-tool-audio-rejected",
        recipe=_TOOL_AUDIO,
        configuration=SYNTHETIC_V15_NO_SETTINGS_TEST,
        expected_exception=InvalidToolMessageException,
        message_pattern=r"Audio chunks in tool message are not supported",
    ),
    PublicChatErrorCase(
        case_id="chat-v15-no-think-assistant-think-rejected",
        recipe=ASSISTANT_THINK,
        configuration=SYNTHETIC_V15_AUDIO_TEST,
        expected_exception=InvalidAssistantMessageException,
        message_pattern=r"Thinking chunks in assistant message are not supported",
    ),
)
