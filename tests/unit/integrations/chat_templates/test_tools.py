import re
from typing import Any

import pytest

from mistral_common.exceptions import InvalidMessageStructureException
from mistral_common.protocol.instruct.messages import AssistantMessage, SystemMessage, ToolMessage, UserMessage
from mistral_common.protocol.instruct.normalize import get_normalizer
from mistral_common.protocol.instruct.tool_calls import FunctionCall, ToolCall
from mistral_common.protocol.instruct.validator import MistralRequestValidator, ValidationMode, get_validator
from mistral_common.tokens.tokenizers.base import SpecialTokens, TokenizerVersion
from tests.integration.chat_recipes import (
    build_aggregated_tool_calls_request,
    build_conversation_request,
    build_function_tool,
    build_tool_call_request,
    build_tool_results_request,
)
from tests.utils.chat_templates.configs import ALL_CONFIGS, TestConfig, format_config_id
from tests.utils.chat_templates.helpers import (
    build_render_args,
    build_template_config,
    build_test_template,
    load_golden_template,
    render_template,
)

_ADD_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
}
_SEARCH_PARAMETERS: dict[str, Any] = {"type": "object", "properties": {"q": {"type": "string"}}}
_WEATHER_PARAMETERS: dict[str, Any] = {"type": "object", "properties": {"city": {"type": "string"}}}


def _tool_call(call_id: str) -> ToolCall:
    return ToolCall(id=call_id, function=FunctionCall(name="add", arguments="{}"))


def _get_validator(version: TokenizerVersion, mode: ValidationMode) -> MistralRequestValidator:
    return get_validator(
        version=version,
        mode=mode,
        image_config=None,
        audio_config=None,
        special_tokens=frozenset(SpecialTokens),
    )


class TestToolRoleSupport:
    def test_v1_tool_role_rejected(self) -> None:
        template = build_test_template(TestConfig(version=TokenizerVersion.v1))
        request = build_conversation_request(
            messages=[
                UserMessage(content="Hello"),
                AssistantMessage(content="Hi"),
                ToolMessage(content="result", tool_call_id="x"),
            ]
        )

        with pytest.raises(ValueError, match="Unexpected role 'tool' after role 'assistant'"):
            render_template(template, **build_render_args(request))

    @pytest.mark.parametrize(
        ("version", "spm"),
        [
            (TokenizerVersion.v2, False),
            (TokenizerVersion.v2, True),
            (TokenizerVersion.v3, False),
            (TokenizerVersion.v3, True),
            (TokenizerVersion.v7, False),
            (TokenizerVersion.v7, True),
            (TokenizerVersion.v11, False),
            (TokenizerVersion.v13, False),
            (TokenizerVersion.v15, False),
        ],
    )
    def test_user_after_tool_accepted(self, version: TokenizerVersion, spm: bool) -> None:
        template = build_test_template(TestConfig(version=version, spm=spm))
        request = build_tool_call_request(
            tool_name="search",
            call_id="aaaaaaaaa",
            arguments='{"q": "info"}',
            result_content="result1",
            result_name="search",
            assistant_content="",
            user_content="Search for info",
            follow_up=("Now refine", "Here is the refined answer"),
            tools=[build_function_tool(name="search", description="", parameters=_SEARCH_PARAMETERS)],
        )

        output = render_template(template, **build_render_args(request))
        assert "Now refine" in output
        assert "Here is the refined answer" in output

    @pytest.mark.parametrize(
        ("version", "spm"),
        [
            (TokenizerVersion.v7, False),
            (TokenizerVersion.v7, True),
            (TokenizerVersion.v13, False),
        ],
    )
    def test_user_after_tool_static_matches_dynamic(self, version: TokenizerVersion, spm: bool) -> None:
        config = TestConfig(version=version, spm=spm)
        static_template = load_golden_template(build_template_config(config))
        dynamic_template = build_test_template(config)
        request = build_tool_call_request(
            tool_name="search",
            call_id="aaaaaaaaa",
            arguments='{"q": "info"}',
            result_content="result1",
            result_name="search",
            assistant_content="",
            user_content="Search for info",
            follow_up=("Now refine", "Here is the refined answer"),
            tools=[build_function_tool(name="search", description="", parameters=_SEARCH_PARAMETERS)],
        )

        static_output = render_template(static_template, **build_render_args(request))
        dynamic_output = render_template(dynamic_template, **build_render_args(request))

        assert static_output == dynamic_output, (
            f"Output mismatch for version={version}, spm={spm}\n\n"
            f"Static output: {static_output}\n"
            f"Dynamic output: {dynamic_output}"
        )

    @pytest.mark.parametrize("version", [TokenizerVersion.v3, TokenizerVersion.v7, TokenizerVersion.v11])
    def test_pre_v13_preserves_tool_result_order(self, version: TokenizerVersion) -> None:
        # v3/v7/v11 render tool call IDs on each tool result and do not reorder tool results
        # (v1 rejects tool messages; v2 rejects multiple tool results per assistant turn).
        request = build_conversation_request(
            messages=[
                UserMessage(content="Add 2+2 and 3+3"),
                AssistantMessage(
                    content=None,
                    tool_calls=[
                        ToolCall(id=call_id, function=FunctionCall(name="add", arguments="{}"))
                        for call_id in ("abc123def", "bcd234efg")
                    ],
                ),
                ToolMessage(content="result_second", tool_call_id="bcd234efg"),
                ToolMessage(content="result_first", tool_call_id="abc123def"),
            ],
            tools=[build_function_tool(name="add", description=None, parameters=_ADD_PARAMETERS)],
        )

        _get_validator(version, ValidationMode.test).validate_messages(request.messages)
        output = render_template(build_test_template(TestConfig(version=version)), **build_render_args(request))
        assert output.index("result_second") < output.index("result_first")


_V2_V3_CONFIGS = [
    (TokenizerVersion.v2, False),
    (TokenizerVersion.v2, True),
    (TokenizerVersion.v3, False),
    (TokenizerVersion.v3, True),
]

_V2_V3_TOOL_RESULT_CASES = [
    pytest.param("", '"content": {}', id="empty_string"),
    pytest.param("true", '"content": true', id="json_true"),
    pytest.param("false", '"content": false', id="json_false"),
    pytest.param("null", '"content": null', id="json_null"),
    pytest.param("0", '"content": 0', id="zero"),
    pytest.param("4", '"content": 4', id="integer"),
    pytest.param("-4", '"content": -4', id="negative_integer"),
    pytest.param("3.14", '"content": 3.14', id="float"),
    pytest.param("-3.14", '"content": -3.14', id="negative_float"),
    pytest.param("0.0", '"content": 0.0', id="float_zero"),
    pytest.param("-0.0", '"content": -0.0', id="negative_float_zero"),
    pytest.param("nan", '"content": "nan"', id="nan_stays_string"),
    pytest.param("NaN", '"content": "NaN"', id="NaN_stays_string"),
    pytest.param("inf", '"content": "inf"', id="inf_stays_string"),
    pytest.param("-inf", '"content": "-inf"', id="neg_inf_stays_string"),
    pytest.param("True", '"content": "True"', id="python_True_stays_string"),
    pytest.param("False", '"content": "False"', id="python_False_stays_string"),
    pytest.param("None", '"content": "None"', id="python_None_stays_string"),
    pytest.param("hello", '"content": "hello"', id="plain_string"),
    # Known limitations of generated v2/v3 Jinja templates: objects, arrays,
    # JSON-quoted strings, and non-canonical numbers remain quoted strings.
    pytest.param('{"ok": true}', '"content": "{\\"ok\\": true}"', id="json_object_stays_string"),
    pytest.param("[1, 2]", '"content": "[1, 2]"', id="json_array_stays_string"),
    pytest.param('"hi"', '"content": "\\"hi\\""', id="json_quoted_string_stays_string"),
    pytest.param("1e3", '"content": "1e3"', id="scientific_notation_stays_string"),
    pytest.param("1.50", '"content": "1.50"', id="trailing_zero_float_stays_string"),
    pytest.param(" 4 ", '"content": " 4 "', id="padded_int_stays_string"),
    pytest.param("-0", '"content": "-0"', id="negative_zero_int_stays_string"),
]


class TestV2V3ToolResultLiteralParsing:
    @pytest.mark.parametrize(("version", "spm"), _V2_V3_CONFIGS)
    @pytest.mark.parametrize(("content", "expected"), _V2_V3_TOOL_RESULT_CASES)
    def test_tool_result_literal_parsing(
        self,
        version: TokenizerVersion,
        spm: bool,
        content: str,
        expected: str,
    ) -> None:
        template = build_test_template(TestConfig(version=version, spm=spm))
        request = build_tool_call_request(
            tool_name="check",
            call_id="abc123def",
            arguments="{}",
            result_content=content,
            result_name="check",
            assistant_content="",
            user_content="Check status",
            terminal_content="Done",
            tools=[build_function_tool(name="check", description=None, parameters={})],
        )

        output = render_template(template, **build_render_args(request))
        assert expected in output

    @pytest.mark.parametrize(("version", "spm"), _V2_V3_CONFIGS)
    @pytest.mark.parametrize(
        ("raw_content", "expected"),
        [
            pytest.param(None, '"content": "None"', id="none"),
            pytest.param(True, '"content": "True"', id="bool_true"),
            pytest.param(4, '"content": "4"', id="raw_int"),
        ],
    )
    def test_non_string_tool_result_rendered_as_string(
        self,
        version: TokenizerVersion,
        spm: bool,
        raw_content: Any,
        expected: str,
    ) -> None:
        template = build_test_template(TestConfig(version=version, spm=spm))
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": "Check status"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "abc123def",
                        "type": "function",
                        "function": {"name": "check", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "abc123def", "name": "check", "content": raw_content},
            {"role": "assistant", "content": "Done"},
        ]

        output = render_template(
            template,
            messages,
            tools=[{"type": "function", "function": {"name": "check", "parameters": {}}}],
        )
        assert expected in output


class TestV2ToolResultParsing:
    @pytest.fixture()
    def v2_template(self) -> str:
        return build_test_template(TestConfig(version=TokenizerVersion.v2))

    @pytest.mark.parametrize(
        ("tool_name", "user_content", "arguments", "parameters", "content", "assistant_content", "expected"),
        [
            pytest.param(
                "add",
                "What is 2+2?",
                '{"a": 2, "b": 2}',
                _ADD_PARAMETERS,
                "4",
                "4",
                '"content": 4',
                id="integer",
            ),
            pytest.param(
                "pi",
                "What is pi?",
                "{}",
                {},
                "3.14",
                "Pi is 3.14",
                '"content": 3.14',
                id="float",
            ),
        ],
    )
    def test_numeric_tool_result(
        self,
        v2_template: str,
        tool_name: str,
        user_content: str,
        arguments: str,
        parameters: dict[str, Any],
        content: str,
        assistant_content: str,
        expected: str,
    ) -> None:
        request = build_tool_call_request(
            tool_name=tool_name,
            call_id="abc123def",
            arguments=arguments,
            result_content=content,
            result_name=tool_name,
            assistant_content="",
            user_content=user_content,
            terminal_content=assistant_content,
            tools=[build_function_tool(name=tool_name, description=None, parameters=parameters)],
        )

        output = render_template(v2_template, **build_render_args(request))
        assert expected in output

    def test_v2_tool_message_missing_name_raises(self, v2_template: str) -> None:
        request = build_tool_call_request(
            tool_name="add",
            call_id="abc123def",
            arguments='{"a": 2, "b": 2}',
            result_content="4",
            result_name=None,
            assistant_content="",
            user_content="Add 2+2",
            terminal_content="4",
            tools=[build_function_tool(name="add", description=None, parameters=_ADD_PARAMETERS)],
        )
        # Render the raw OpenAI conversion: build_render_args would re-add the
        # name from the tool call, defeating the missing-name claim.
        openai = request.to_openai()

        with pytest.raises(ValueError, match="Tool message must have a name"):
            render_template(v2_template, messages=openai["messages"], tools=openai["tools"])

    @pytest.mark.parametrize("spm", [False, True])
    def test_parallel_tool_results_rejected(self, spm: bool) -> None:
        template = build_test_template(TestConfig(version=TokenizerVersion.v2, spm=spm))
        request = build_tool_results_request(
            call_count=2,
            terminal_assistant=False,
            tools=[
                build_function_tool(name="tool_1", description=None, parameters={}),
                build_function_tool(name="tool_2", description=None, parameters={}),
            ],
        )

        with pytest.raises(ValueError, match=r"v2 does not support multiple tool results for one assistant turn"):
            render_template(template, **build_render_args(request))


class TestV3ToolResultParsing:
    @pytest.fixture()
    def v3_template(self) -> str:
        return build_test_template(TestConfig(version=TokenizerVersion.v3))

    @pytest.mark.parametrize(
        ("tool_name", "user_content", "arguments", "content", "assistant_content", "expected"),
        [
            pytest.param("add", "What is 2+2?", '{"a": 2, "b": 2}', "4", "4", '"content": 4', id="integer"),
            pytest.param("pi", "What is pi?", "{}", "3.14", "3.14", '"content": 3.14', id="float"),
        ],
    )
    def test_numeric_tool_result(
        self,
        v3_template: str,
        tool_name: str,
        user_content: str,
        arguments: str,
        content: str,
        assistant_content: str,
        expected: str,
    ) -> None:
        request = build_tool_call_request(
            tool_name=tool_name,
            call_id="abc123def",
            arguments=arguments,
            result_content=content,
            result_name=tool_name,
            assistant_content="",
            user_content=user_content,
            terminal_content=assistant_content,
            tools=[build_function_tool(name=tool_name, description=None, parameters={})],
        )

        output = render_template(v3_template, **build_render_args(request))
        assert expected in output

    @pytest.mark.parametrize("tool_call_id", [None, "short"])
    def test_invalid_call_id(self, v3_template: str, tool_call_id: str | None) -> None:
        if tool_call_id is None:
            # ToolMessage.to_openai requires a tool_call_id, so the missing-id
            # claim is exercised on the raw OpenAI dict the template receives.
            messages: list[dict[str, Any]] = [
                {"role": "user", "content": "Hello"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "abc123def",
                            "type": "function",
                            "function": {"name": "greet", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "content": "hi", "name": "greet"},
                {"role": "assistant", "content": "hi"},
            ]
        else:
            request = build_conversation_request(
                messages=[
                    UserMessage(content="Hello"),
                    AssistantMessage(
                        content="",
                        tool_calls=[ToolCall(id="abc123def", function=FunctionCall(name="greet", arguments="{}"))],
                    ),
                    ToolMessage(content="hi", name="greet", tool_call_id=tool_call_id),
                    AssistantMessage(content="hi"),
                ],
                tools=[build_function_tool(name="greet", description=None, parameters={})],
            )
            messages = build_render_args(request)["messages"]

        with pytest.raises(ValueError, match="call_id or tool_call_id"):
            render_template(
                v3_template,
                messages,
                tools=[{"type": "function", "function": {"name": "greet", "parameters": {}}}],
            )


class TestV7ToolCalls:
    def test_v7_content_and_tool_calls_accepted(self) -> None:
        template = build_test_template(TestConfig(version=TokenizerVersion.v7))
        request = build_tool_call_request(
            tool_name="get_weather",
            call_id="abc123def",
            arguments='{"city": "Paris"}',
            result_content="Sunny, 25C",
            result_name="get_weather",
            assistant_content="Let me check the weather for you.",
            user_content="What's the weather?",
            terminal_content="It's sunny and 25C in Paris.",
            tools=[build_function_tool(name="get_weather", description=None, parameters=_WEATHER_PARAMETERS)],
        )

        output = render_template(template, **build_render_args(request))
        assert "Let me check the weather for you." in output
        assert "[TOOL_CALLS]" in output

    @pytest.mark.parametrize("image", [False, True])
    @pytest.mark.parametrize(("content", "expected"), [("", ""), ("Sunny", " Sunny"), (" ", "  ")])
    def test_v7_spm_tool_result_space_only_before_content(self, image: bool, content: str, expected: str) -> None:
        template = build_test_template(TestConfig(version=TokenizerVersion.v7, spm=True, image=image))
        request = build_tool_call_request(
            tool_name="get_weather",
            call_id="abc123def",
            arguments="{}",
            result_content=content,
        )

        output = render_template(template, **build_render_args(request))
        assert output.endswith(f"[TOOL_RESULTS] abc123def[TOOL_CONTENT]{expected}[/TOOL_RESULTS]")

    @pytest.mark.parametrize(
        ("version", "spm"),
        [
            (TokenizerVersion.v7, False),
            (TokenizerVersion.v7, True),
            (TokenizerVersion.v13, False),
            (TokenizerVersion.v15, False),
        ],
    )
    def test_aggregation_consecutive_assistants_both_tool_calls(self, version: TokenizerVersion, spm: bool) -> None:
        template = build_test_template(TestConfig(version=version, spm=spm))
        request = build_aggregated_tool_calls_request(
            tools=[build_function_tool(name="get_weather", description="", parameters=_WEATHER_PARAMETERS)]
        )

        output = render_template(template, **build_render_args(request))

        # Both assistant messages should be merged: content joined with \n\n
        assert "Checking Paris.\n\nAnd London." in output
        # Both tool calls should be present in the output
        assert '"city": "Paris"' in output
        assert '"city": "London"' in output

    @pytest.mark.parametrize(
        ("version", "spm"),
        [
            (TokenizerVersion.v7, False),
            (TokenizerVersion.v13, False),
            (TokenizerVersion.v15, False),
        ],
    )
    def test_tool_call_empty_string_arguments_defaults_to_empty_object(
        self, version: TokenizerVersion, spm: bool
    ) -> None:
        template = build_test_template(TestConfig(version=version, spm=spm))
        request = build_tool_call_request(
            tool_name="greet",
            call_id="abc123def",
            arguments="",
            result_content="hi",
            result_name="greet",
            assistant_content="",
            terminal_content="Done",
            tools=[build_function_tool(name="greet", description=None, parameters={})],
        )

        output = render_template(template, **build_render_args(request))
        assert "{}" in output
        assert "greet" in output

    @pytest.mark.parametrize("config", [c for c in ALL_CONFIGS if c.version.has_tools], ids=format_config_id)
    def test_tool_call_null_arguments_render_like_empty_object(self, config: TestConfig) -> None:
        template = build_test_template(config=config)

        def render(arguments: str | None) -> str:
            tool_call = {
                "id": "abc123def",
                "type": "function",
                "function": {"name": "greet", "arguments": arguments},
            }
            return render_template(
                template=template,
                messages=[
                    {"role": "user", "content": "Say hi"},
                    {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                    {"role": "tool", "tool_call_id": "abc123def", "name": "greet", "content": "hi"},
                ],
            )

        output = render(arguments=None)
        assert "greet" in output
        assert output == render(arguments="{}")

    @pytest.mark.parametrize(
        ("version", "spm"),
        [
            (TokenizerVersion.v2, False),
            (TokenizerVersion.v2, True),
            (TokenizerVersion.v3, False),
            (TokenizerVersion.v3, True),
            (TokenizerVersion.v7, False),
            (TokenizerVersion.v7, True),
            (TokenizerVersion.v11, False),
            (TokenizerVersion.v13, False),
            (TokenizerVersion.v15, False),
        ],
    )
    @pytest.mark.parametrize("arguments", [None, "", {}])
    def test_tool_call_null_and_empty_arguments_render_as_empty_object(
        self,
        version: TokenizerVersion,
        spm: bool,
        arguments: str | dict[str, object] | None,
    ) -> None:
        template = build_test_template(config=TestConfig(version=version, spm=spm))
        tools = [{"type": "function", "function": {"name": "greet", "parameters": {"type": "object"}}}]

        def _messages(args: str | dict[str, object] | None) -> list[dict[str, Any]]:
            return [
                {"role": "user", "content": "Say hi"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "abc123def", "type": "function", "function": {"name": "greet", "arguments": args}}
                    ],
                },
                {"role": "tool", "tool_call_id": "abc123def", "name": "greet", "content": "hi"},
            ]

        expected = render_template(template=template, messages=_messages(args="{}"), tools=tools)
        actual = render_template(template=template, messages=_messages(args=arguments), tools=tools)
        assert actual == expected
        assert "null" not in actual


class TestV11ToolCalls:
    def test_v11_tool_call_uses_call_id_token(self) -> None:
        template = build_test_template(TestConfig(version=TokenizerVersion.v11))
        request = build_tool_call_request(
            tool_name="get_weather",
            call_id="abc123def",
            arguments='{"city": "Paris"}',
            result_content="Sunny",
            result_name=None,
            user_content="Weather?",
            terminal_content="Sunny in Paris.",
            tools=[build_function_tool(name="get_weather", description=None, parameters=_WEATHER_PARAMETERS)],
        )

        output = render_template(template, **build_render_args(request))
        assert "[TOOL_CALLS]get_weather[CALL_ID]abc123def[ARGS]" in output
        assert '"city": "Paris"' in output

    @pytest.mark.parametrize(
        ("version", "spm"),
        [
            (TokenizerVersion.v3, False),
            (TokenizerVersion.v7, False),
            (TokenizerVersion.v11, False),
        ],
    )
    def test_tool_result_call_id_alias(self, version: TokenizerVersion, spm: bool) -> None:
        # The `call_id` alias is a raw-dict template feature; the request model
        # only carries `tool_call_id`, so this case renders the OpenAI dict directly.
        template = build_test_template(TestConfig(version=version, spm=spm))
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": "Add 2+2"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "abc123def",
                        "type": "function",
                        "function": {"name": "add", "arguments": '{"a": 2, "b": 2}'},
                    }
                ],
            },
            {"role": "tool", "content": "4", "call_id": "abc123def", "name": "add"},
            {"role": "assistant", "content": "4"},
        ]

        output = render_template(
            template,
            messages,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "add",
                        "parameters": _ADD_PARAMETERS,
                    },
                }
            ],
        )
        assert "abc123def" in output
        assert "[TOOL_RESULTS]" in output

    def test_v11_tool_result_without_id_raises(self) -> None:
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": "Add 2+2"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "abc123def", "type": "function", "function": {"name": "add", "arguments": "{}"}}],
            },
            {"role": "tool", "content": "4"},
        ]
        tools = [{"type": "function", "function": {"name": "add", "parameters": _ADD_PARAMETERS}}]
        with pytest.raises(
            ValueError, match=re.escape("Tool message must have a call_id or tool_call_id of 9 characters or numbers.")
        ):
            render_template(build_test_template(TestConfig(version=TokenizerVersion.v11)), messages, tools=tools)


class TestPreV13ToolCallCountValidation:
    @pytest.mark.parametrize(
        "version", [TokenizerVersion.v2, TokenizerVersion.v3, TokenizerVersion.v7, TokenizerVersion.v11]
    )
    @pytest.mark.parametrize("intervening_user", [False, True], ids=["next_assistant", "user_then_assistant"])
    def test_missing_tool_result_raises_when_assistant_starts(
        self, version: TokenizerVersion, intervening_user: bool
    ) -> None:
        messages = [
            UserMessage(content="Add 2+2 and 3+3"),
            AssistantMessage(
                content=None,
                tool_calls=[
                    ToolCall(id=call_id, function=FunctionCall(name="add", arguments="{}"))
                    for call_id in ("call0001a", "call0002a")
                ],
            ),
            ToolMessage(content="6", tool_call_id="call0002a"),
        ]
        if intervening_user:
            messages.append(UserMessage(content="And the other one?"))
        messages.append(AssistantMessage(content="The answer is 6."))
        messages.append(UserMessage(content="Thanks"))
        request = build_conversation_request(
            messages=messages,
            tools=[build_function_tool(name="add", description=None, parameters=_ADD_PARAMETERS)],
        )

        with pytest.raises(
            InvalidMessageStructureException, match="Not the same number of function calls and responses"
        ):
            _get_validator(version, ValidationMode.test).validate_messages(request.messages)
        with pytest.raises(ValueError, match="Not the same number of function calls and responses"):
            render_template(build_test_template(TestConfig(version=version)), **build_render_args(request))

    @pytest.mark.parametrize(
        "version", [TokenizerVersion.v2, TokenizerVersion.v3, TokenizerVersion.v7, TokenizerVersion.v11]
    )
    @pytest.mark.parametrize(
        ("tool_call_count", "tool_result_count"),
        [(1, 2), (0, 1)],
        ids=["more_results_than_calls", "result_without_call"],
    )
    def test_extra_tool_result_raises_when_assistant_starts(
        self, version: TokenizerVersion, tool_call_count: int, tool_result_count: int
    ) -> None:
        tool_call_ids = ("call0001a", "call0002a")[:tool_call_count]
        tool_result_ids = ("call0001a", "call0002a")[:tool_result_count]
        messages = [
            UserMessage(content="Add 2+2"),
            AssistantMessage(
                content="I don't need a tool." if tool_call_count == 0 else None,
                tool_calls=(
                    [
                        ToolCall(id=call_id, function=FunctionCall(name="add", arguments="{}"))
                        for call_id in tool_call_ids
                    ]
                    if tool_call_ids
                    else None
                ),
            ),
            *(ToolMessage(content="4", tool_call_id=call_id) for call_id in tool_result_ids),
            AssistantMessage(content="Done"),
            UserMessage(content="Thanks"),
        ]
        request = build_conversation_request(
            messages=messages,
            tools=[build_function_tool(name="add", description=None, parameters=_ADD_PARAMETERS)],
        )

        with pytest.raises(
            InvalidMessageStructureException, match="Not the same number of function calls and responses"
        ):
            _get_validator(version, ValidationMode.test).validate_messages(request.messages)
        with pytest.raises(ValueError, match="Not the same number of function calls and responses"):
            render_template(build_test_template(TestConfig(version=version)), **build_render_args(request))

    @pytest.mark.parametrize(
        "version", [TokenizerVersion.v2, TokenizerVersion.v3, TokenizerVersion.v7, TokenizerVersion.v11]
    )
    def test_trailing_missing_tool_result_allowed(self, version: TokenizerVersion) -> None:
        request = build_conversation_request(
            messages=[
                UserMessage(content="Add 2+2 and 3+3"),
                AssistantMessage(
                    content=None,
                    tool_calls=[
                        ToolCall(id=call_id, function=FunctionCall(name="add", arguments="{}"))
                        for call_id in ("call0001a", "call0002a")
                    ],
                ),
                ToolMessage(content="6", tool_call_id="call0002a"),
            ],
            tools=[build_function_tool(name="add", description=None, parameters=_ADD_PARAMETERS)],
        )

        _get_validator(version, ValidationMode.test).validate_messages(request.messages)
        output = render_template(build_test_template(TestConfig(version=version)), **build_render_args(request))
        assert "[TOOL_RESULTS]" in output
        assert "6" in output


class TestV13PlusToolCalls:
    @pytest.mark.parametrize("version", [TokenizerVersion.v13, TokenizerVersion.v15])
    def test_v13_v15_accept_short_tool_call_id(self, version: TokenizerVersion) -> None:
        template = build_test_template(TestConfig(version=version))
        request = build_tool_call_request(
            tool_name="greet",
            call_id="x",
            arguments="{}",
            result_content="hi",
            result_name="greet",
            terminal_content="Done",
            tools=[build_function_tool(name="greet", description=None, parameters={})],
        )

        output = render_template(template, **build_render_args(request))
        assert "greet" in output
        assert "Done" in output

    @pytest.mark.parametrize("version", [TokenizerVersion.v13, TokenizerVersion.v15])
    @pytest.mark.parametrize(
        ("result_ids", "error"),
        [
            (["call0001a", "call0003a"], "Unexpected tool call id in tool results"),
            (["call0001a", "call0001a"], "Duplicate tool call id in tool results"),
        ],
    )
    def test_unmatched_tool_result_raises(self, version: TokenizerVersion, result_ids: list[str], error: str) -> None:
        # Tool results must answer distinct tool calls of the preceding assistant message, like in the validator.
        request = build_conversation_request(
            messages=[
                UserMessage(content="Add 2+2 and 3+3"),
                AssistantMessage(
                    content=None,
                    tool_calls=[
                        ToolCall(id=call_id, function=FunctionCall(name="add", arguments="{}"))
                        for call_id in ("call0001a", "call0002a")
                    ],
                ),
                *(ToolMessage(content="4", tool_call_id=result_id) for result_id in result_ids),
            ],
            tools=[build_function_tool(name="add", description=None, parameters=_ADD_PARAMETERS)],
        )

        with pytest.raises(InvalidMessageStructureException, match=error):
            _get_validator(version, ValidationMode.test).validate_messages(request.messages)
        with pytest.raises(ValueError, match=error):
            render_template(build_test_template(TestConfig(version=version)), **build_render_args(request))

    @staticmethod
    def _render_raw_tool_results(version: TokenizerVersion, results: list[dict[str, Any]]) -> str:
        # Raw dicts, as the request model has no `call_id` alias and no tool message without an ID.
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": "Add 2+2 and 3+3"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": call_id, "type": "function", "function": {"name": "add", "arguments": "{}"}}
                    for call_id in ("abc123def", "bcd234efg")
                ],
            },
            *({"role": "tool", **result} for result in results),
        ]
        tools = [{"type": "function", "function": {"name": "add", "parameters": _ADD_PARAMETERS}}]
        return render_template(build_test_template(TestConfig(version=version)), messages, tools=tools)

    @pytest.mark.parametrize("version", [TokenizerVersion.v13, TokenizerVersion.v15])
    def test_null_tool_call_id_uses_call_id_alias(self, version: TokenizerVersion) -> None:
        output = self._render_raw_tool_results(
            version,
            [
                {"content": "6", "tool_call_id": "bcd234efg"},
                {"content": "4", "tool_call_id": None, "call_id": "abc123def"},
            ],
        )
        assert output.index("4[/TOOL_RESULTS]") < output.index("6[/TOOL_RESULTS]")

    @pytest.mark.parametrize("version", [TokenizerVersion.v13, TokenizerVersion.v15])
    def test_v13_plus_tool_results_sorted_by_tool_call_id(self, version: TokenizerVersion) -> None:
        # From v13 no ID is rendered, so results are sorted by `tool_call_id`, the request model's field.
        output = self._render_raw_tool_results(
            version,
            [
                {"content": "6", "call_id": "abc123def", "tool_call_id": "bcd234efg"},
                {"content": "4", "call_id": "bcd234efg", "tool_call_id": "abc123def"},
            ],
        )
        assert output.index("4[/TOOL_RESULTS]") < output.index("6[/TOOL_RESULTS]")

    @pytest.mark.parametrize("version", [TokenizerVersion.v13, TokenizerVersion.v15])
    def test_tool_results_sorted_case_sensitively(self, version: TokenizerVersion) -> None:
        # Tool call IDs differing only in case must remain distinct when sorting (Jinja's default sort is
        # case-insensitive, which would interleave them).
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": "Add 2+2 and 3+3"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": call_id, "type": "function", "function": {"name": "add", "arguments": "{}"}}
                    for call_id in ("abc123456", "ABC123456")
                ],
            },
            {"role": "tool", "tool_call_id": "ABC123456", "content": "second"},
            {"role": "tool", "tool_call_id": "abc123456", "content": "first"},
        ]
        tools = [{"type": "function", "function": {"name": "add", "parameters": _ADD_PARAMETERS}}]
        output = render_template(build_test_template(TestConfig(version=version)), messages, tools=tools)
        assert output.index("first[/TOOL_RESULTS]") < output.index("second[/TOOL_RESULTS]")

    @pytest.mark.parametrize(
        ("version", "result", "error"),
        [
            (TokenizerVersion.v13, {}, "Tool message must have a call_id or tool_call_id."),
            (TokenizerVersion.v13, {"tool_call_id": None}, "Tool message must have a call_id or tool_call_id."),
            (TokenizerVersion.v13, {"tool_call_id": ""}, "Tool message must have a call_id or tool_call_id."),
            (TokenizerVersion.v15, {}, "Tool message must have a call_id or tool_call_id."),
        ],
    )
    def test_tool_result_without_id_raises(self, version: TokenizerVersion, result: dict[str, Any], error: str) -> None:
        with pytest.raises(ValueError, match=re.escape(error)):
            self._render_raw_tool_results(version, [{"content": "4", **result}])

    @pytest.mark.parametrize("version", [TokenizerVersion.v13, TokenizerVersion.v15])
    @pytest.mark.parametrize(
        "messages",
        [
            pytest.param(
                [
                    UserMessage(content="Add 2+2 and 3+3"),
                    AssistantMessage(
                        content=None,
                        tool_calls=[_tool_call(call_id="call0001a"), _tool_call(call_id="call0002a")],
                    ),
                    ToolMessage(content="4", tool_call_id="call0001a"),
                    AssistantMessage(content="Done"),
                ],
                id="partial_first_then_assistant",
            ),
            pytest.param(
                [
                    UserMessage(content="Add 2+2 and 3+3"),
                    AssistantMessage(
                        content=None,
                        tool_calls=[_tool_call(call_id="call0001a"), _tool_call(call_id="call0002a")],
                    ),
                    ToolMessage(content="6", tool_call_id="call0002a"),
                    AssistantMessage(content="Done"),
                ],
                id="partial_second_then_assistant",
            ),
            pytest.param(
                [
                    UserMessage(content="Add 2+2 and 3+3"),
                    AssistantMessage(
                        content=None,
                        tool_calls=[_tool_call(call_id="call0001a"), _tool_call(call_id="call0002a")],
                    ),
                    ToolMessage(content="4", tool_call_id="call0001a"),
                    UserMessage(content="Keep going"),
                    AssistantMessage(content="Done"),
                ],
                id="partial_then_user_then_assistant",
            ),
            pytest.param(
                [
                    UserMessage(content="Add 2+2"),
                    AssistantMessage(content=None, tool_calls=[_tool_call(call_id="call0001a")]),
                    UserMessage(content="Never mind"),
                    AssistantMessage(content="Okay"),
                ],
                id="zero_results_then_user_then_assistant",
            ),
            pytest.param(
                [
                    UserMessage(content="Add 2+2"),
                    AssistantMessage(content=None, tool_calls=[_tool_call(call_id="call0001a")]),
                    UserMessage(content="Never mind"),
                    SystemMessage(content="Be concise"),
                    AssistantMessage(content="Okay"),
                ],
                id="zero_results_then_user_system_assistant",
            ),
            pytest.param(
                [
                    UserMessage(content="Add 2+2 and 3+3"),
                    AssistantMessage(content=None, tool_calls=[_tool_call(call_id="call0001a")]),
                    AssistantMessage(content=None, tool_calls=[_tool_call(call_id="call0002a")]),
                    ToolMessage(content="4", tool_call_id="call0001a"),
                    AssistantMessage(content="Done"),
                ],
                id="consecutive_assistants_partial_results_then_assistant",
            ),
            pytest.param(
                [
                    UserMessage(content="Round 1"),
                    AssistantMessage(content=None, tool_calls=[_tool_call(call_id="call0001a")]),
                    ToolMessage(content="4", tool_call_id="call0001a"),
                    AssistantMessage(
                        content=None,
                        tool_calls=[_tool_call(call_id="call0002a"), _tool_call(call_id="call0003a")],
                    ),
                    ToolMessage(content="6", tool_call_id="call0002a"),
                    AssistantMessage(content="Done"),
                ],
                id="second_round_missing_result_then_assistant",
            ),
        ],
    )
    def test_missing_tool_results_before_next_assistant_raises(
        self, version: TokenizerVersion, messages: list[Any]
    ) -> None:
        request = build_conversation_request(
            messages=messages,
            tools=[build_function_tool(name="add", description=None, parameters=_ADD_PARAMETERS)],
        )
        normalized = get_normalizer(version=version)._aggregate_messages(request.messages)
        error = "Not the same number of function calls and responses"

        with pytest.raises(InvalidMessageStructureException, match=re.escape(error)):
            _get_validator(version=version, mode=ValidationMode.agnostic).validate_messages(normalized)
        with pytest.raises(ValueError, match=re.escape(error)):
            render_template(build_test_template(TestConfig(version=version)), **build_render_args(request))

    @pytest.mark.parametrize("version", [TokenizerVersion.v13, TokenizerVersion.v15])
    @pytest.mark.parametrize(
        "messages",
        [
            pytest.param(
                [
                    UserMessage(content="Add 2+2 and 3+3"),
                    AssistantMessage(
                        content=None,
                        tool_calls=[_tool_call(call_id="call0001a"), _tool_call(call_id="call0002a")],
                    ),
                ],
                id="trailing_zero_results",
            ),
            pytest.param(
                [
                    UserMessage(content="Add 2+2 and 3+3"),
                    AssistantMessage(
                        content=None,
                        tool_calls=[_tool_call(call_id="call0001a"), _tool_call(call_id="call0002a")],
                    ),
                    ToolMessage(content="4", tool_call_id="call0001a"),
                ],
                id="trailing_partial_results",
            ),
            pytest.param(
                [
                    UserMessage(content="Add 2+2"),
                    AssistantMessage(content=None, tool_calls=[_tool_call(call_id="call0001a")]),
                    UserMessage(content="Follow up"),
                ],
                id="trailing_zero_results_then_user",
            ),
            pytest.param(
                [
                    UserMessage(content="Add 2+2 and 3+3"),
                    AssistantMessage(
                        content=None,
                        tool_calls=[_tool_call(call_id="call0001a"), _tool_call(call_id="call0002a")],
                    ),
                    ToolMessage(content="6", tool_call_id="call0002a"),
                    UserMessage(content="Follow up"),
                ],
                id="trailing_partial_results_then_user",
            ),
        ],
    )
    def test_trailing_unanswered_tool_calls_preserved(self, version: TokenizerVersion, messages: list[Any]) -> None:
        # Matches ValidationMode.agnostic: unanswered tool calls at conversation end are allowed when no
        # subsequent assistant turn follows (test/finetuning apply additional _validate_last_message rules).
        request = build_conversation_request(
            messages=messages,
            tools=[build_function_tool(name="add", description=None, parameters=_ADD_PARAMETERS)],
        )
        normalized = get_normalizer(version=version)._aggregate_messages(request.messages)

        _get_validator(version=version, mode=ValidationMode.agnostic).validate_messages(normalized)
        output = render_template(build_test_template(TestConfig(version=version)), **build_render_args(request))
        assert "[TOOL_CALLS]" in output

    @pytest.mark.parametrize("version", [TokenizerVersion.v13, TokenizerVersion.v15])
    def test_multi_round_tool_calls_with_reused_id_and_empty_tool_calls(self, version: TokenizerVersion) -> None:
        request = build_conversation_request(
            messages=[
                UserMessage(content="Round 1"),
                AssistantMessage(content=None, tool_calls=[_tool_call(call_id="call0001a")]),
                ToolMessage(content="r1", tool_call_id="call0001a"),
                AssistantMessage(
                    content=None,
                    tool_calls=[_tool_call(call_id="call0001a"), _tool_call(call_id="call0002a")],
                ),
                ToolMessage(content="r2_second", tool_call_id="call0002a"),
                ToolMessage(content="r2_first", tool_call_id="call0001a"),
                AssistantMessage(content="Middle", tool_calls=[]),
                UserMessage(content="More"),
                AssistantMessage(content="Final"),
            ],
            tools=[build_function_tool(name="add", description=None, parameters=_ADD_PARAMETERS)],
        )
        normalized = get_normalizer(version=version)._aggregate_messages(request.messages)

        _get_validator(version=version, mode=ValidationMode.agnostic).validate_messages(normalized)
        output = render_template(build_test_template(TestConfig(version=version)), **build_render_args(request))
        assert output.index("r1[/TOOL_RESULTS]") < output.index("r2_first[/TOOL_RESULTS]")
        assert output.index("r2_first[/TOOL_RESULTS]") < output.index("r2_second[/TOOL_RESULTS]")
        assert "Final" in output

    @pytest.mark.parametrize("version", [TokenizerVersion.v13, TokenizerVersion.v15])
    def test_missing_tool_results_edge_cases(self, version: TokenizerVersion) -> None:
        template = build_test_template(TestConfig(version=version))
        tools = [{"type": "function", "function": {"name": "add", "parameters": _ADD_PARAMETERS}}]

        # Consecutive assistants whose merged tool calls are all answered succeed.
        merged_ok = build_conversation_request(
            messages=[
                UserMessage(content="Add"),
                AssistantMessage(content=None, tool_calls=[_tool_call(call_id="call0001a")]),
                AssistantMessage(content=None, tool_calls=[_tool_call(call_id="call0002a")]),
                ToolMessage(content="second", tool_call_id="call0002a"),
                ToolMessage(content="first", tool_call_id="call0001a"),
                AssistantMessage(content="Done"),
            ],
            tools=[build_function_tool(name="add", description=None, parameters=_ADD_PARAMETERS)],
        )
        normalized = get_normalizer(version=version)._aggregate_messages(merged_ok.messages)
        _get_validator(version=version, mode=ValidationMode.agnostic).validate_messages(normalized)
        output = render_template(template, **build_render_args(merged_ok))
        assert output.index("first[/TOOL_RESULTS]") < output.index("second[/TOOL_RESULTS]")

        # Raw dict assistant tool call missing an id is still counted as unanswered before the next assistant.
        missing_id_call_messages: list[dict[str, Any]] = [
            {"role": "user", "content": "Add"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"type": "function", "function": {"name": "add", "arguments": "{}"}}],
            },
            {"role": "user", "content": "Never mind"},
            {"role": "assistant", "content": "Ok"},
        ]
        with pytest.raises(ValueError, match="Not the same number of function calls and responses"):
            render_template(template, missing_id_call_messages, tools=tools)
