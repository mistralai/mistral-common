from types import MappingProxyType
from typing import Any

import pytest
from openai.types.chat import ChatCompletionMessage

from mistral_common.exceptions import (
    InvalidMessageStructureException,
    InvalidRequestException,
    InvalidSystemPromptException,
)
from mistral_common.protocol.instruct.chunk import TextChunk
from mistral_common.protocol.instruct.converters import convert_openai_messages
from mistral_common.protocol.instruct.messages import AssistantMessage, SystemMessage, ToolMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import FunctionCall, ToolCall


def test_convert_openai_messages_developer_role_maps_to_system_without_mutating_input() -> None:
    openai_message: dict[str, Any] = {"role": "developer", "content": "You are a helpful assistant."}

    messages = convert_openai_messages([openai_message])

    assert messages == [SystemMessage(content="You are a helpful assistant.")]
    assert openai_message == {"role": "developer", "content": "You are a helpful assistant."}


def test_convert_openai_messages_rejects_developer_message_without_content() -> None:
    with pytest.raises(InvalidSystemPromptException, match="content must be provided for system messages.") as exc:
        convert_openai_messages([{"role": "developer"}])

    assert not isinstance(exc.value, InvalidRequestException)


def test_convert_openai_messages_rejects_unknown_role() -> None:
    with pytest.raises(
        InvalidMessageStructureException,
        match=r"^Unknown message role\. Expected one of: system, developer, user, assistant, tool\.$",
    ) as exc:
        convert_openai_messages([{"role": "secret_role", "content": "hi"}])

    assert not isinstance(exc.value, InvalidRequestException)
    assert "secret_role" not in str(exc.value)


def test_from_openai_chat_completion_request_with_developer_role() -> None:
    openai_messages: list[dict[str, Any]] = [
        {"role": "developer", "content": "You are a concise coding assistant."},
        {"role": "user", "content": "How do I reverse a list in Python?"},
        {"role": "assistant", "content": "Use slicing: `lst[::-1]`."},
        {"role": "user", "content": "And in place?"},
    ]

    request = ChatCompletionRequest.from_openai(
        messages=openai_messages,
        model="gpt-5",
        temperature=0.2,
        max_tokens=256,
    )

    assert request.messages == [
        SystemMessage(content="You are a concise coding assistant."),
        UserMessage(content="How do I reverse a list in Python?"),
        AssistantMessage(content="Use slicing: `lst[::-1]`."),
        UserMessage(content="And in place?"),
    ]
    assert request.temperature == 0.2
    assert request.max_tokens == 256


@pytest.mark.parametrize(
    "message",
    [{"role": "user"}, {"role": "system"}, {"role": "assistant"}, {"role": "tool", "tool_call_id": "123456789"}],
    ids=["user", "system", "assistant", "tool"],
)
@pytest.mark.parametrize("chunk", ["hi", None, ["hi"]], ids=["str", "none", "list"])
def test_from_openai_chat_completion_request_rejects_non_object_content_chunk(
    message: dict[str, str], chunk: Any
) -> None:
    with pytest.raises(InvalidRequestException, match=r"^Content chunk must be a mapping, got "):
        ChatCompletionRequest.from_openai(messages=[{**message, "content": [chunk]}])


def test_from_openai_chat_completion_request_accepts_mapping_content_chunk() -> None:
    chunk: Any = MappingProxyType({"type": "text", "text": "hi"})

    request = ChatCompletionRequest.from_openai(messages=[{"role": "user", "content": [chunk]}])

    assert request.messages == [UserMessage(content=[TextChunk(text="hi")])]


def test_from_openai_chat_completion_request_accepts_client_message() -> None:
    reply = ChatCompletionMessage.model_validate(
        {
            "role": "assistant",
            "content": None,
            "refusal": None,
            "tool_calls": [
                {"id": "VvvODy9mT", "type": "function", "function": {"name": "get_time", "arguments": "{}"}},
            ],
        }
    )

    request = ChatCompletionRequest.from_openai(
        messages=[
            {"role": "user", "content": "What time is it?"},
            reply,
            {"role": "tool", "tool_call_id": "VvvODy9mT", "content": "12:00"},
        ]
    )

    assert request.messages == [
        UserMessage(content="What time is it?"),
        AssistantMessage(
            tool_calls=[ToolCall(id="VvvODy9mT", function=FunctionCall(name="get_time", arguments="{}"))],
        ),
        ToolMessage(content="12:00", tool_call_id="VvvODy9mT"),
    ]
