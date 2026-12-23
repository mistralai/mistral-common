import warnings
from collections.abc import Callable
from copy import deepcopy
from typing import Any

import pytest
from PIL import Image
from pydantic import BaseModel, ValidationError

from mistral_common.exceptions import (
    InvalidAssistantMessageException,
    InvalidRequestException,
    InvalidSystemPromptException,
    InvalidToolMessageException,
    InvalidUserMessageException,
    MistralCommonException,
)
from mistral_common.protocol.instruct.chunk import ImageChunk, ImageURL, ImageURLChunk, TextChunk, ThinkChunk
from mistral_common.protocol.instruct.messages import (
    AssistantMessage,
    BaseMessage,
    ChatMessage,
    FinetuningAssistantMessage,
    ReasoningFieldFormat,
    Roles,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.tool_calls import FunctionCall, ToolCall
from tests.fixtures.chunks import get_content_chunks


def _construct_message_for_role(role: str, content: list[Any]) -> BaseMessage:
    match role:
        case "assistant":
            return AssistantMessage(role=Roles.assistant, content=content)
        case "system":
            return SystemMessage(role=Roles.system, content=content)
        case "user":
            return UserMessage(role=Roles.user, content=content)
        case "tool":
            return ToolMessage(role=Roles.tool, content=content, tool_call_id="c1")
        case _:
            raise ValueError(f"Unsupported role: {role}")


def test_user_preserves_compound_multimodal_content() -> None:
    content = get_content_chunks(("text", "image", "image_url", "audio", "audio_url"))
    expected_content = tuple(content)

    message = UserMessage(content=content)

    assert message.model_dump(exclude={"content"}) == {"role": "user"}
    assert isinstance(message.content, list)
    assert tuple(message.content) == expected_content


def test_assistant_preserves_text_and_thinking_content() -> None:
    content = get_content_chunks(("text", "think"))
    expected_content = tuple(content)

    message = AssistantMessage(content=content)

    assert message.model_dump(exclude={"content"}) == {"role": "assistant", "tool_calls": None, "prefix": False}
    assert isinstance(message.content, list)
    assert tuple(message.content) == expected_content


def test_system_preserves_text_audio_and_thinking_content() -> None:
    content = get_content_chunks(("text", "audio", "think"))
    expected_content = tuple(content)

    message = SystemMessage(content=content)

    assert message.model_dump(exclude={"content"}) == {"role": "system"}
    assert isinstance(message.content, list)
    assert tuple(message.content) == expected_content


def test_tool_preserves_non_thinking_content() -> None:
    content = get_content_chunks(("text", "image", "image_url", "audio", "audio_url"))
    expected_content = tuple(content)

    message = ToolMessage(content=content, tool_call_id="c1")

    assert message.model_dump(exclude={"content"}) == {"role": "tool", "tool_call_id": "c1", "name": None}
    assert isinstance(message.content, list)
    assert tuple(message.content) == expected_content


def test_tool_message_from_openai_rejects_missing_tool_call_id() -> None:
    with pytest.raises(InvalidToolMessageException, match="tool_call_id must be provided for tool messages.") as exc:
        ToolMessage.from_openai({"role": "tool", "content": "sunny"})

    assert not isinstance(exc.value, InvalidRequestException)


def test_tool_message_from_openai_accepts_explicit_none_tool_call_id() -> None:
    message = ToolMessage.from_openai({"role": "tool", "content": "sunny", "tool_call_id": None})

    assert message == ToolMessage(content="sunny")


def test_tool_message_to_openai_rejects_missing_tool_call_id() -> None:
    with pytest.raises(InvalidToolMessageException, match="tool_call_id must be provided for tool messages.") as exc:
        ToolMessage(content="sunny").to_openai()

    assert not isinstance(exc.value, InvalidRequestException)


@pytest.mark.parametrize(
    ("message_cls", "openai_message", "expected_exc"),
    [
        pytest.param(UserMessage, {"role": "user"}, InvalidUserMessageException, id="user"),
        pytest.param(SystemMessage, {"role": "system"}, InvalidSystemPromptException, id="system"),
        pytest.param(ToolMessage, {"role": "tool", "tool_call_id": "c1"}, InvalidToolMessageException, id="tool"),
    ],
)
def test_message_from_openai_rejects_missing_content(
    message_cls: type[UserMessage | SystemMessage | ToolMessage],
    openai_message: dict[str, Any],
    expected_exc: type[MistralCommonException],
) -> None:
    role = openai_message["role"]
    with pytest.raises(expected_exc, match=f"content must be provided for {role} messages.") as exc:
        message_cls.from_openai(openai_message)

    assert not isinstance(exc.value, InvalidRequestException)


@pytest.mark.parametrize(
    ("message_cls", "openai_message", "expected_exc"),
    [
        pytest.param(UserMessage, {"role": "user", "content": 123}, InvalidUserMessageException, id="user"),
        pytest.param(SystemMessage, {"role": "system", "content": 123}, InvalidSystemPromptException, id="system"),
        pytest.param(
            AssistantMessage, {"role": "assistant", "content": 123}, InvalidAssistantMessageException, id="assistant"
        ),
        pytest.param(
            ToolMessage,
            {"role": "tool", "tool_call_id": "c1", "content": 123},
            InvalidToolMessageException,
            id="tool",
        ),
    ],
)
def test_message_from_openai_rejects_unsupported_content_type(
    message_cls: type[UserMessage | SystemMessage | AssistantMessage | ToolMessage],
    openai_message: dict[str, Any],
    expected_exc: type[MistralCommonException],
) -> None:
    with pytest.raises(expected_exc, match=r"^Unknown content type: int$") as exc:
        message_cls.from_openai(openai_message)

    assert not isinstance(exc.value, InvalidRequestException)


@pytest.mark.parametrize(
    ("role", "chunk_name", "chunk_type"),
    [
        pytest.param("assistant", "image", "ImageChunk", id="assistant-image"),
        pytest.param("assistant", "image_url", "ImageURLChunk", id="assistant-image-url"),
        pytest.param("assistant", "audio", "AudioChunk", id="assistant-audio"),
        pytest.param("assistant", "audio_url", "AudioURLChunk", id="assistant-audio-url"),
        pytest.param("system", "image", "ImageChunk", id="system-image"),
        pytest.param("system", "image_url", "ImageURLChunk", id="system-image-url"),
        pytest.param("system", "audio_url", "AudioURLChunk", id="system-audio-url"),
        pytest.param("user", "think", "ThinkChunk", id="user-think"),
        pytest.param("tool", "think", "ThinkChunk", id="tool-think"),
    ],
)
def test_message_rejects_forbidden_chunk_for_role(
    role: str,
    chunk_name: str,
    chunk_type: str,
) -> None:
    with pytest.raises(ValidationError, match=rf"{chunk_type} cannot be used in {role} message\."):
        _construct_message_for_role(role=role, content=get_content_chunks((chunk_name,)))


@pytest.mark.parametrize(
    ("openai_message", "message", "export_thinking_chunks"),
    [
        pytest.param(
            {"role": "user", "content": "Hello"},
            UserMessage(content="Hello"),
            False,
            id="user-text",
        ),
        pytest.param(
            {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
            UserMessage(content=[TextChunk(text="Hello")]),
            False,
            id="user-text-chunk",
        ),
        pytest.param(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://upload.wikimedia.org/wikipedia/commons/d/da/2015_Kaczka_krzy%C5%BCowka_w_wodzie_%28samiec%29.jpg",
                            "detail": "auto",
                        },
                    },
                ],
            },
            UserMessage(
                content=[
                    TextChunk(text="Describe this image"),
                    ImageURLChunk(
                        image_url=ImageURL(
                            url="https://upload.wikimedia.org/wikipedia/commons/d/da/2015_Kaczka_krzy%C5%BCowka_w_wodzie_%28samiec%29.jpg",
                            detail="auto",
                        )
                    ),
                ]
            ),
            False,
            id="user-image-url-detail-order",
        ),
        pytest.param(
            {"role": "assistant", "content": "Hi"},
            AssistantMessage(content="Hi"),
            False,
            id="assistant-text",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Hello", "closed": True},
                    {"type": "thinking", "thinking": "Hello", "closed": False},
                    {"type": "text", "text": "Hi"},
                ],
            },
            AssistantMessage(
                content=[
                    ThinkChunk(thinking="Hello", closed=True),
                    ThinkChunk(thinking="Hello", closed=False),
                    TextChunk(text="Hi"),
                ]
            ),
            True,
            id="assistant-thinking-and-text",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": "Hi",
                "tool_calls": [
                    {
                        "id": "VvvODy9mT",
                        "type": "function",
                        "function": {
                            "name": "get_current_weather",
                            "arguments": '{"location": "Paris, France", "format": "celsius"}',
                        },
                    }
                ],
            },
            AssistantMessage(
                content="Hi",
                tool_calls=[
                    ToolCall(
                        id="VvvODy9mT",
                        function=FunctionCall(
                            name="get_current_weather",
                            arguments='{"location": "Paris, France", "format": "celsius"}',
                        ),
                    )
                ],
            ),
            False,
            id="assistant-tool-call",
        ),
        pytest.param(
            {"role": "tool", "content": "22", "tool_call_id": "VvvODy9mT"},
            ToolMessage(tool_call_id="VvvODy9mT", content="22"),
            False,
            id="tool-text",
        ),
        pytest.param(
            {
                "role": "tool",
                "content": [{"type": "text", "text": "22"}, {"type": "text", "text": "23"}],
                "tool_call_id": "VvvODy9mT",
            },
            ToolMessage(
                tool_call_id="VvvODy9mT",
                content=[TextChunk(text="22"), TextChunk(text="23")],
            ),
            False,
            id="tool-text-chunks",
        ),
        pytest.param(
            {"role": "system", "content": "You are a helpful assistant."},
            SystemMessage(content="You are a helpful assistant."),
            False,
            id="system-text",
        ),
        pytest.param(
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "You are a helpful assistant."},
                    {"type": "thinking", "thinking": "Hello", "closed": False},
                ],
            },
            SystemMessage(
                content=[TextChunk(text="You are a helpful assistant."), ThinkChunk(thinking="Hello", closed=False)]
            ),
            False,
            id="system-text-and-thinking",
        ),
    ],
)
def test_openai_message_round_trip(
    openai_message: dict[str, Any], message: ChatMessage, export_thinking_chunks: bool
) -> None:
    assert type(message).from_openai(deepcopy(openai_message)) == message

    if export_thinking_chunks:
        assert isinstance(message, AssistantMessage)
        exported = deepcopy(message).to_openai(reasoning_field_format=ReasoningFieldFormat.thinking_chunks)
    else:
        exported = deepcopy(message).to_openai()
    assert exported == openai_message


@pytest.mark.parametrize("image_prefix", ["", "data:image/png;base64,"], ids=["base64", "data-url"])
def test_from_openai_imports_image_chunk_dump(image_prefix: str) -> None:
    image = Image.new(mode="RGB", size=(2, 1))
    image.putpixel((0, 0), (255, 0, 0))
    image.putpixel((1, 0), (0, 0, 255))
    image_chunk = ImageChunk(image=image).model_dump()
    openai_image_chunk = {**image_chunk, "image": image_prefix + image_chunk["image"]}

    message = UserMessage.from_openai(
        {"role": "user", "content": [{"type": "text", "text": "Before"}, openai_image_chunk]}
    )

    assert isinstance(message.content, list)
    assert message.content[0] == TextChunk(text="Before")
    imported_chunk = message.content[1]
    assert isinstance(imported_chunk, ImageChunk)
    assert imported_chunk.image.size == (2, 1)
    assert [imported_chunk.image.getpixel((0, 0)), imported_chunk.image.getpixel((1, 0))] == [
        (255, 0, 0),
        (0, 0, 255),
    ]
    assert imported_chunk.model_dump() == image_chunk


@pytest.mark.parametrize(
    ("openai_image_chunk", "error"),
    [
        pytest.param({"type": "image"}, r"image\n  Field required", id="missing-image"),
        pytest.param(
            {"type": "image", "image": "data:image/png;base64"},
            r"Invalid base64 data URL: expected the form",
            id="malformed-data-url",
        ),
    ],
)
def test_from_openai_rejects_malformed_image_chunk(openai_image_chunk: dict[str, Any], error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        UserMessage.from_openai({"role": "user", "content": [openai_image_chunk]})


def test_image_message_export_import_canonicalizes_image_chunk_to_image_url_chunk() -> None:
    image = Image.new(mode="RGB", size=(2, 1))
    image.putpixel((0, 0), (255, 0, 0))
    image.putpixel((1, 0), (0, 0, 255))
    message = UserMessage(content=[TextChunk(text="Before"), ImageChunk(image=image), TextChunk(text="After")])
    image_data_url = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAAD0lEQVR4nGP4z8DAwPAfAAcAAf9+CLHQAAAAAElFTkSuQmCC"
    )
    expected_openai_message = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Before"},
            {"type": "image_url", "image_url": {"url": image_data_url}},
            {"type": "text", "text": "After"},
        ],
    }
    expected_reconstructed_message = UserMessage(
        content=[
            TextChunk(text="Before"),
            ImageURLChunk(image_url=ImageURL(url=image_data_url)),
            TextChunk(text="After"),
        ]
    )

    openai_message = message.to_openai()

    assert openai_message == expected_openai_message
    assert UserMessage.from_openai(deepcopy(openai_message)) == expected_reconstructed_message


def test_finetuning_assistant_message_openai_round_trip_omits_weight() -> None:
    message = FinetuningAssistantMessage(content="Weighted response", weight=0.25)
    expected_openai_message = {"role": "assistant", "content": "Weighted response"}
    expected_reconstructed_message = FinetuningAssistantMessage(content="Weighted response", weight=None)

    openai_message = message.to_openai()

    assert openai_message == expected_openai_message
    assert FinetuningAssistantMessage.from_openai(deepcopy(openai_message)) == expected_reconstructed_message


@pytest.mark.parametrize(
    ("openai_message", "expected"),
    [
        pytest.param(
            {"role": "assistant", "content": "Hi", "reasoning": "Let me think..."},
            AssistantMessage(content=[ThinkChunk(thinking="Let me think...", closed=True), TextChunk(text="Hi")]),
            id="reasoning-before-string-content",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": None,
                "reasoning": "Thinking aloud",
                "reasoning_content": "Thinking aloud",
            },
            AssistantMessage(content=[ThinkChunk(thinking="Thinking aloud", closed=True)]),
            id="matching-reasoning-fields-without-content",
        ),
        pytest.param(
            {"role": "assistant", "reasoning": "Thinking aloud"},
            AssistantMessage(content=[ThinkChunk(thinking="Thinking aloud", closed=True)]),
            id="reasoning-without-content",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Hello"}],
                "reasoning": "Deep thought",
            },
            AssistantMessage(content=[ThinkChunk(thinking="Deep thought", closed=True), TextChunk(text="Hello")]),
            id="reasoning-before-text-chunk",
        ),
        pytest.param(
            {"role": "assistant", "content": "Hi", "reasoning_content": "Only reasoning"},
            AssistantMessage(content=[ThinkChunk(thinking="Only reasoning", closed=True), TextChunk(text="Hi")]),
            id="reasoning-content-before-string-content",
        ),
        pytest.param(
            {"role": "assistant", "content": "Hi", "reasoning": ""},
            AssistantMessage(content="Hi"),
            id="empty-reasoning-is-dropped",
        ),
        pytest.param(
            {"role": "assistant", "content": "Hi", "reasoning_content": ""},
            AssistantMessage(content="Hi"),
            id="empty-reasoning-content-is-dropped",
        ),
    ],
)
def test_from_openai_reasoning_in_assistant_message(openai_message: dict[str, Any], expected: AssistantMessage) -> None:
    assert AssistantMessage.from_openai(deepcopy(openai_message)) == expected


def test_from_openai_rejects_differing_reasoning_fields() -> None:
    openai_message = {"role": "assistant", "content": "Hi", "reasoning": "Primary", "reasoning_content": "Fallback"}

    with pytest.raises(
        InvalidAssistantMessageException, match=r"`reasoning_content` and `reasoning` should be equal"
    ) as exc:
        AssistantMessage.from_openai(openai_message)

    assert not isinstance(exc.value, InvalidRequestException)


def test_assistant_message_from_openai_rejects_non_list_tool_calls() -> None:
    openai_message: dict[str, Any] = {"role": "assistant", "content": "Hi", "tool_calls": {"name": "secret"}}

    with pytest.raises(InvalidAssistantMessageException, match=r"^tool_calls must be a list, got dict\.$") as exc:
        AssistantMessage.from_openai(openai_message)

    assert not isinstance(exc.value, InvalidRequestException)
    assert "secret" not in str(exc.value)


def test_assistant_message_to_openai_rejects_unsupported_reasoning_field_format() -> None:
    message = AssistantMessage(content=[ThinkChunk(thinking="secret"), TextChunk(text="Hi")])

    with pytest.raises(
        InvalidAssistantMessageException, match=r"^Unsupported reasoning_field_format\. Expected one of: "
    ) as exc:
        message.to_openai(reasoning_field_format="secret_format")  # type: ignore[arg-type]

    assert not isinstance(exc.value, InvalidRequestException)
    assert "secret_format" not in str(exc.value)


@pytest.mark.parametrize(
    "openai_message",
    [
        pytest.param(
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "hmm", "closed": True}, {"type": "text", "text": "Hi"}],
                "reasoning": "also thinking",
            },
            id="reasoning-with-thinking-and-text-chunks",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "hmm", "closed": True}],
                "reasoning_content": "also thinking",
            },
            id="reasoning-content-with-thinking-chunk",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "hmm", "closed": True}],
                "reasoning": "also thinking",
                "reasoning_content": "also thinking",
            },
            id="both-reasoning-fields-with-thinking-chunk",
        ),
    ],
)
def test_from_openai_rejects_thinking_chunks_with_reasoning_fields(openai_message: dict[str, Any]) -> None:
    with pytest.raises(InvalidAssistantMessageException):
        AssistantMessage.from_openai(deepcopy(openai_message))


def test_non_leading_think_chunks_are_allowed_at_construction() -> None:
    message = AssistantMessage(
        content=[
            ThinkChunk(thinking="First", closed=True),
            TextChunk(text="Reply"),
            ThinkChunk(thinking="Third", closed=False),
        ]
    )

    assert message == AssistantMessage(
        content=[
            ThinkChunk(thinking="First", closed=True),
            TextChunk(text="Reply"),
            ThinkChunk(thinking="Third", closed=False),
        ]
    )


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(
            [ThinkChunk(thinking="First", closed=True), TextChunk(text="Reply"), ThinkChunk(thinking="Third")],
            id="think-after-text",
        ),
        pytest.param(
            [TextChunk(text="Reply"), ThinkChunk(thinking="After", closed=True)],
            id="think-after-only-text",
        ),
        pytest.param(
            [TextChunk(text="A"), TextChunk(text="B"), ThinkChunk(thinking="End", closed=True)],
            id="think-after-multiple-text-chunks",
        ),
    ],
)
@pytest.mark.parametrize("reasoning_field_format", [None, *ReasoningFieldFormat])
def test_non_leading_think_chunks_are_rejected_by_to_openai(
    content: list[Any], reasoning_field_format: ReasoningFieldFormat | None
) -> None:
    message = AssistantMessage(content=deepcopy(content))

    with pytest.raises(InvalidAssistantMessageException, match="to_openai does not support interleaved thinking"):
        message.to_openai(reasoning_field_format=reasoning_field_format)


@pytest.mark.parametrize(
    ("message", "reasoning_field_format", "expected"),
    [
        pytest.param(
            AssistantMessage(content=[ThinkChunk(thinking="Deep thought", closed=True), TextChunk(text="Answer")]),
            ReasoningFieldFormat.thinking_chunks,
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Deep thought", "closed": True},
                    {"type": "text", "text": "Answer"},
                ],
            },
            id="thinking-chunks-inline",
        ),
        pytest.param(
            AssistantMessage(
                content=[
                    ThinkChunk(thinking="First", closed=True),
                    ThinkChunk(thinking="Second", closed=False),
                    TextChunk(text="Reply"),
                ]
            ),
            ReasoningFieldFormat.thinking_chunks,
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "First", "closed": True},
                    {"type": "thinking", "thinking": "Second", "closed": False},
                    {"type": "text", "text": "Reply"},
                ],
            },
            id="thinking-chunks-preserve-order-and-closure",
        ),
        pytest.param(
            AssistantMessage(content=[ThinkChunk(thinking="Let me think", closed=True), TextChunk(text="Done")]),
            ReasoningFieldFormat.reasoning,
            {"role": "assistant", "reasoning": "Let me think", "content": "Done"},
            id="reasoning-single-leading-chunk",
        ),
        pytest.param(
            AssistantMessage(content=[ThinkChunk(thinking="Pondering", closed=True), TextChunk(text="Result")]),
            ReasoningFieldFormat.reasoning_content,
            {"role": "assistant", "reasoning_content": "Pondering", "content": "Result"},
            id="reasoning-content-single-leading-chunk",
        ),
        pytest.param(
            AssistantMessage(
                content=[
                    ThinkChunk(thinking="Part 1", closed=True),
                    ThinkChunk(thinking="Part 2", closed=True),
                    TextChunk(text="Final"),
                ]
            ),
            ReasoningFieldFormat.reasoning,
            {"role": "assistant", "reasoning": "Part 1\nPart 2", "content": "Final"},
            id="reasoning-joins-leading-chunks",
        ),
        pytest.param(
            AssistantMessage(content=[ThinkChunk(thinking="Just thinking", closed=True)]),
            ReasoningFieldFormat.thinking_chunks,
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "Just thinking", "closed": True}]},
            id="thinking-chunks-without-text",
        ),
        pytest.param(
            AssistantMessage(content=[ThinkChunk(thinking="Only reasoning", closed=True)]),
            ReasoningFieldFormat.reasoning,
            {"role": "assistant", "reasoning": "Only reasoning"},
            id="reasoning-without-text",
        ),
        pytest.param(
            AssistantMessage(
                content=[
                    ThinkChunk(thinking="Think", closed=True),
                    TextChunk(text="A"),
                    TextChunk(text="B"),
                ]
            ),
            ReasoningFieldFormat.reasoning,
            {
                "role": "assistant",
                "reasoning": "Think",
                "content": [{"type": "text", "text": "A"}, {"type": "text", "text": "B"}],
            },
            id="reasoning-with-multiple-text-chunks",
        ),
        pytest.param(
            AssistantMessage(content="Simple text"),
            ReasoningFieldFormat.reasoning,
            {"role": "assistant", "content": "Simple text"},
            id="string-content-unchanged",
        ),
        pytest.param(
            AssistantMessage(content=None),
            ReasoningFieldFormat.thinking_chunks,
            {"role": "assistant"},
            id="none-content-unchanged",
        ),
    ],
)
def test_to_openai_converts_thinking_format(
    message: AssistantMessage,
    reasoning_field_format: ReasoningFieldFormat,
    expected: dict[str, Any],
) -> None:
    assert deepcopy(message).to_openai(reasoning_field_format=reasoning_field_format) == expected


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        pytest.param(
            [ThinkChunk(thinking="Hmm", closed=True), TextChunk(text="Answer")],
            {"role": "assistant", "reasoning": "Hmm", "content": "Answer"},
            id="think-and-text",
        ),
        pytest.param([TextChunk(text="Answer")], {"role": "assistant", "content": "Answer"}, id="single-text-chunk"),
        pytest.param([], {"role": "assistant"}, id="empty-list"),
    ],
)
def test_to_openai_defaults_to_reasoning_format(content: list[Any], expected: dict[str, Any]) -> None:
    message = AssistantMessage(content=content)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = deepcopy(message).to_openai()

    assert result == expected
    assert result == deepcopy(message).to_openai(reasoning_field_format=ReasoningFieldFormat.reasoning)


def test_to_openai_does_not_warn_without_think_chunks() -> None:
    message = AssistantMessage(content="Plain text")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = message.to_openai()

    assert result == {"role": "assistant", "content": "Plain text"}


@pytest.mark.parametrize(
    "content",
    [
        pytest.param([ThinkChunk(thinking="Still thinking", closed=False)], id="single-open"),
        pytest.param(
            [ThinkChunk(thinking="Done", closed=True), ThinkChunk(thinking="Still thinking", closed=False)],
            id="closed-then-open",
        ),
    ],
)
@pytest.mark.parametrize(
    "reasoning_field_format",
    [None, ReasoningFieldFormat.reasoning, ReasoningFieldFormat.reasoning_content],
)
def test_to_openai_rejects_open_think_chunk_in_flat_reasoning_format(
    content: list[Any],
    reasoning_field_format: ReasoningFieldFormat | None,
) -> None:
    message = AssistantMessage(content=content, prefix=True)
    with pytest.raises(InvalidAssistantMessageException, match="closed=False"):
        message.to_openai(reasoning_field_format=reasoning_field_format)


def test_to_openai_round_trip_preserves_open_think_chunk_with_thinking_chunks() -> None:
    message = AssistantMessage(content=[ThinkChunk(thinking="Still thinking", closed=False)], prefix=True)
    exported = message.to_openai(reasoning_field_format=ReasoningFieldFormat.thinking_chunks)
    rebuilt = AssistantMessage.from_openai(exported)
    assert rebuilt.content == [ThinkChunk(thinking="Still thinking", closed=False)]


def test_to_openai_does_not_warn_with_none_content() -> None:
    message = AssistantMessage(content=None)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = message.to_openai()

    assert result == {"role": "assistant"}


@pytest.mark.parametrize(
    ("openai_message", "expected"),
    [
        pytest.param(
            {"role": "user", "content": "Hello", "name": "user1"},
            UserMessage(content="Hello"),
            id="user-text-message-name",
        ),
        pytest.param(
            {"role": "user", "content": [{"type": "text", "text": "Hello"}], "name": "user1"},
            UserMessage(content=[TextChunk(text="Hello")]),
            id="user-chunked-message-name",
        ),
        pytest.param(
            {"role": "system", "content": "Be helpful", "name": "sys"},
            SystemMessage(content="Be helpful"),
            id="system-message-name",
        ),
        pytest.param(
            {"role": "tool", "content": "42", "tool_call_id": "c1", "extra": "ignored"},
            ToolMessage(content="42", tool_call_id="c1"),
            id="tool-message-extra-field",
        ),
        pytest.param(
            {"role": "assistant", "content": "Hi", "refusal": None, "audio": None},
            AssistantMessage(content="Hi"),
            id="assistant-message-openai-fields",
        ),
    ],
)
def test_message_from_openai_drops_unknown_fields(openai_message: dict[str, Any], expected: BaseMessage) -> None:
    message_type = expected.__class__

    assert message_type.from_openai(openai_message) == expected


@pytest.mark.parametrize(
    ("constructor", "field"),
    [
        pytest.param(
            lambda: UserMessage(content="Hello", name="user1"),  # type: ignore[call-arg]
            "name",
            id="user-message-name-rejected",
        ),
        pytest.param(
            lambda: SystemMessage(content="Be helpful", name="sys"),  # type: ignore[call-arg]
            "name",
            id="system-message-name-rejected",
        ),
    ],
)
def test_direct_construction_rejects_openai_extra_fields(constructor: Callable[[], BaseModel], field: str) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted") as error:
        constructor()

    assert error.value.errors()[0]["type"] == "extra_forbidden"
    assert error.value.errors()[0]["loc"] == (field,)
