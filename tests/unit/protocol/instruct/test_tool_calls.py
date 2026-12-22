import json
from copy import deepcopy
from typing import Any

import pytest
from openai.types.chat.chat_completion_message_tool_call_param import (
    ChatCompletionMessageToolCallParam as OpenAIToolCall,
)
from openai.types.chat.chat_completion_tool_param import ChatCompletionToolParam as OpenAITool
from pydantic import TypeAdapter, ValidationError

from mistral_common.protocol.instruct.messages import AssistantMessage, ChatMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall, ToolChoiceEnum


@pytest.mark.parametrize(
    ("openai_function", "expected"),
    [
        pytest.param(
            {"name": "do_nothing", "unknown_field": "ignored"},
            Function(name="do_nothing", description="", parameters={}),
            id="missing-description-and-parameters",
        ),
        pytest.param(
            {"name": "do_nothing", "description": None, "parameters": None},
            Function(name="do_nothing", description="", parameters={}),
            id="null-description-and-parameters",
        ),
        pytest.param(
            {"name": "get_weather", "parameters": {"type": "object"}, "strict": None},
            Function(name="get_weather", parameters={"type": "object"}),
            id="null-strict-uses-default",
        ),
    ],
)
def test_function_from_openai_defaults_missing_or_null_fields(
    openai_function: dict[str, Any], expected: Function
) -> None:
    assert Function.from_openai(openai_function) == expected


def test_function_from_openai_rejects_invalid_recognized_parameters() -> None:
    with pytest.raises(ValidationError, match="parameters"):
        Function.from_openai({"name": "run", "parameters": "not an object"})


def test_tool_round_trip() -> None:
    tool = Tool(
        function=Function(
            name="get_current_weather",
            description="Get the current weather",
            parameters={
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state, e.g. San Francisco, CA",
                    },
                    "format": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "The temperature unit to use. Infer this from the user's location.",
                    },
                },
                "required": ["location", "format"],
            },
            strict=True,
        )
    )
    expected_openai = {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get the current weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state, e.g. San Francisco, CA",
                    },
                    "format": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "The temperature unit to use. Infer this from the user's location.",
                    },
                },
                "required": ["location", "format"],
            },
            "strict": True,
        },
    }

    assert tool.to_openai() == expected_openai
    assert Tool.from_openai(tool.to_openai()) == tool
    assert Tool.from_openai(OpenAITool(**expected_openai)) == tool  # type: ignore[typeddict-item]


def test_tool_from_openai_defaults_fields_and_does_not_mutate_input() -> None:
    openai_tool: dict[str, Any] = {
        "type": "function",
        "function": {"name": "do_nothing", "unknown_field": "ignored"},
        "extra_openai_field": True,
    }
    original_openai_tool = deepcopy(openai_tool)

    tool = Tool.from_openai(openai_tool)

    assert tool == Tool(function=Function(name="do_nothing", description="", parameters={}))
    assert openai_tool == original_openai_tool


def test_tool_from_openai_null_strict_uses_default() -> None:
    openai_tool: dict[str, Any] = {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object"}, "strict": None},
    }

    assert Tool.from_openai(openai_tool) == Tool(function=Function(name="get_weather", parameters={"type": "object"}))


def test_tool_call_round_trip() -> None:
    tool_call = ToolCall(
        id="VvvODy9mT",
        function=FunctionCall(
            name="get_current_weather",
            arguments='{"location": "Paris, France", "format": "celsius"}',
        ),
    )
    expected_openai = {
        "id": "VvvODy9mT",
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "arguments": '{"location": "Paris, France", "format": "celsius"}',
        },
    }

    assert tool_call.to_openai() == expected_openai
    assert ToolCall.from_openai(tool_call.to_openai()) == tool_call
    assert ToolCall.from_openai(OpenAIToolCall(**expected_openai)) == tool_call  # type: ignore[typeddict-item]


@pytest.mark.parametrize(
    ("openai_tool_call", "expected"),
    [
        pytest.param(
            {
                "id": "call_123",
                "index": 0,
                "type": "function",
                "function": {"name": "foo", "arguments": "{}"},
            },
            ToolCall(id="call_123", function=FunctionCall(name="foo", arguments="{}")),
            id="tool-call-index",
        ),
    ],
)
def test_tool_call_from_openai_ignores_index(openai_tool_call: dict[str, Any], expected: ToolCall) -> None:
    assert ToolCall.from_openai(openai_tool_call) == expected


@pytest.mark.parametrize(
    "openai_tool_call",
    [
        pytest.param(
            {"id": "c1", "function": {"name": "f"}},
            id="missing-nested-arguments",
        ),
        pytest.param(
            {"id": "c1", "function": {"name": "f", "arguments": []}},
            id="invalid-nested-arguments",
        ),
    ],
)
def test_tool_call_from_openai_rejects_invalid_nested_function_call(openai_tool_call: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="function"):
        ToolCall.from_openai(openai_tool_call)


def test_tool_choice_enum_coerces_any_and_excludes_it_from_members_and_schema() -> None:
    assert [member.value for member in ToolChoiceEnum] == ["auto", "none", "required"]
    assert not hasattr(ToolChoiceEnum, "any")

    assert ToolChoiceEnum("any") is ToolChoiceEnum.required
    with pytest.raises(ValueError, match="not a valid ToolChoiceEnum"):
        ToolChoiceEnum("invalid")

    adapter = TypeAdapter(ToolChoiceEnum)
    assert adapter.validate_python("any") is ToolChoiceEnum.required
    assert adapter.validate_json('"any"') is ToolChoiceEnum.required
    with pytest.raises(ValidationError):
        adapter.validate_python("invalid")
    assert adapter.json_schema()["enum"] == ["auto", "none", "required"]


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        pytest.param('{"x": "\\ud800"}', '{"x": "\\ud800"}', id="escaped-surrogate-string"),
        pytest.param({"x": "\ud800"}, '{"x": "\\ud800"}', id="dict-with-lone-surrogate"),
    ],
)
def test_function_call_keeps_lone_surrogate_arguments_serializable(
    arguments: str | dict[str, Any], expected: str
) -> None:
    r"""Assert lone surrogate escapes keep their ASCII escapes, so every serialization path works."""
    function_call = FunctionCall.model_validate({"name": "f", "arguments": arguments})
    assert function_call.arguments == expected
    assert function_call.arguments.encode("utf-8") == b'{"x": "\\ud800"}'
    assert json.loads(function_call.model_dump_json())["arguments"] == expected

    tool_call = ToolCall(id="abc123456", function=function_call)
    assert tool_call.to_openai()["function"]["arguments"] == expected
    messages: list[ChatMessage] = [UserMessage(content="hi"), AssistantMessage(tool_calls=[tool_call])]
    request = ChatCompletionRequest(messages=messages, model="mistral")
    dumped = json.loads(request.model_dump_json())
    assert dumped["messages"][1]["tool_calls"][0]["function"]["arguments"] == expected
