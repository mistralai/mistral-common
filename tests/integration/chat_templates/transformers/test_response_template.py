from pathlib import Path
from typing import Any

import pytest
from transformers.utils.chat_parsing import ResponseParser

from mistral_common.integrations.chat_templates.chat_templates import generate_chat_template
from mistral_common.integrations.hf_tokenizers.response_template import ThinkingMode, generate_response_template
from mistral_common.tokens.tokenizers.base import TokenizerVersion
from tests.integration.chat_templates.transformers.hf_utils import build_hf_tokenizer
from tests.utils.chat_templates.helpers import TestConfig, build_tekken_json, render_template


def _build(
    version: TokenizerVersion,
    thinking_mode: ThinkingMode,
    tmp_path: Path,
    with_system: bool = False,
    model_settings_fields: frozenset[str] | None = None,
) -> tuple[str, Any, list[dict[str, Any]]]:
    tokenizer_config = TestConfig(
        version=version,
        think=thinking_mode is ThinkingMode.special,
        plain_think=thinking_mode is ThinkingMode.plain,
        model_settings_fields=model_settings_fields,
    )
    tokenizer_path = build_tekken_json(config=tokenizer_config, output_dir=tmp_path)
    chat_template = generate_chat_template(
        spm=False,
        tokenizer_version=version,
        image_support=False,
        audio_support=False,
        thinking_support=thinking_mode is ThinkingMode.special,
        default_system_prompt=None,
        plain_thinking_support=thinking_mode is ThinkingMode.plain,
        use_special_token_variables=True,
        model_settings_fields=model_settings_fields,
        reasoning_effort_values=("none", "high") if model_settings_fields else None,
        reasoning_effort_default="none" if model_settings_fields else None,
    )
    hf_tokenizer = build_hf_tokenizer(tekken_path=tokenizer_path, chat_template=chat_template)
    hf_tokenizer.response_template = generate_response_template(
        tokenizer_version=version,
        thinking_mode=thinking_mode,
    )
    messages: list[dict[str, Any]] = []
    if with_system:
        messages.append({"role": "system", "content": "be brief"})
    messages.append({"role": "user", "content": "hi"})
    return chat_template, hf_tokenizer, messages


def _assistant_message(
    with_thinking: bool, with_tool_calls: bool = True, with_id: bool = True, with_content: bool = True
) -> dict[str, Any]:
    if with_thinking:
        assistant_content: str | list[dict[str, str]] | None = [
            {"type": "thinking", "thinking": "let me check"},
            {"type": "text", "text": "Sure."},
        ]
    elif with_content:
        assistant_content = "Sure."
    else:
        assistant_content = None
    message: dict[str, Any] = {"role": "assistant", "content": assistant_content}
    if with_tool_calls:
        tool_call: dict[str, Any] = {
            "type": "function",
            "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
        }
        if with_id:
            tool_call["id"] = "abcdefghi"
        message["tool_calls"] = [tool_call]
    return message


@pytest.mark.parametrize(
    ("version", "thinking_mode", "with_system", "with_tool_calls"),
    [
        (TokenizerVersion.v13, ThinkingMode.special, False, True),
        (TokenizerVersion.v13, ThinkingMode.special, True, True),
        (TokenizerVersion.v11, ThinkingMode.plain, True, True),
        (TokenizerVersion.v7, ThinkingMode.none, True, True),
        (TokenizerVersion.v2, ThinkingMode.none, True, True),
        (TokenizerVersion.v1, ThinkingMode.none, True, False),
    ],
    ids=["v13-think", "v13-think-system", "v11-plain-system", "v7-system", "v2-system", "v1-system"],
)
def test_parse_response_roundtrip(
    version: TokenizerVersion,
    thinking_mode: ThinkingMode,
    with_system: bool,
    with_tool_calls: bool,
    tmp_path: Path,
) -> None:
    chat_template, hf_tokenizer, messages = _build(
        version=version, thinking_mode=thinking_mode, tmp_path=tmp_path, with_system=with_system
    )
    with_thinking = thinking_mode is not ThinkingMode.none
    # v2 forbids content together with tool calls; v1 has no tool support at all.
    assistant_message = _assistant_message(
        with_thinking=with_thinking,
        with_tool_calls=with_tool_calls,
        with_content=not (with_tool_calls and version == TokenizerVersion.v2),
    )

    prompt = render_template(template=chat_template, messages=messages)
    full_response = render_template(template=chat_template, messages=[*messages, assistant_message])
    assert full_response.startswith(prompt)
    generation = full_response[len(prompt) :]

    parsed_message = hf_tokenizer.parse_response(response=generation, prefix=prompt)

    # The system prompt and earlier turns must not leak into the parsed content.
    if version != TokenizerVersion.v2:
        assert parsed_message["content"] == "Sure."
    if with_tool_calls:
        assert parsed_message["tool_calls"][0]["function"]["name"] == "get_weather"
        assert parsed_message["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}
        if version >= TokenizerVersion.v3 and version != TokenizerVersion.v13:
            assert parsed_message["tool_calls"][0]["id"] == "abcdefghi"
        else:
            # v13+ has no call id on the wire; v1 has no tool calls at all.
            assert "id" not in parsed_message["tool_calls"][0]
    else:
        assert "tool_calls" not in parsed_message
        assert parsed_message["content"] == "Sure."
    if with_thinking:
        assert parsed_message["reasoning_content"] == "let me check"


@pytest.mark.parametrize(
    ("version", "thinking_mode", "content", "expected_content", "expected_reasoning"),
    [
        (TokenizerVersion.v11, ThinkingMode.none, "    return x\n", "    return x\n", None),
        *(
            (
                version,
                thinking_mode,
                [{"type": "thinking", "thinking": "\nhmm\n"}, {"type": "text", "text": "\n\n    return x\n"}],
                "\n\n    return x\n",
                "\nhmm\n",
            )
            for version, thinking_mode in (
                (TokenizerVersion.v11, ThinkingMode.plain),
                (TokenizerVersion.v13, ThinkingMode.special),
            )
        ),
        (
            TokenizerVersion.v13,
            ThinkingMode.special,
            [
                {"type": "text", "text": "Let me see. "},
                {"type": "thinking", "thinking": "hmm"},
                {"type": "text", "text": "It returns x."},
            ],
            "Let me see. It returns x.",
            "hmm",
        ),
    ],
    ids=["v11", "v11-plain", "v13", "v13-text-around-thinking"],
)
def test_parse_response_keeps_whitespace(
    version: TokenizerVersion,
    thinking_mode: ThinkingMode,
    content: str | list[dict[str, str]],
    expected_content: str,
    expected_reasoning: str | None,
    tmp_path: Path,
) -> None:
    chat_template, hf_tokenizer, messages = _build(version=version, thinking_mode=thinking_mode, tmp_path=tmp_path)
    prompt = render_template(template=chat_template, messages=messages)
    full_response = render_template(
        template=chat_template, messages=[*messages, {"role": "assistant", "content": content}]
    )

    parsed_message = hf_tokenizer.parse_response(response=full_response[len(prompt) :], prefix=prompt)

    assert parsed_message["content"] == expected_content
    assert parsed_message.get("reasoning_content") == expected_reasoning


def test_parse_response_v11_without_call_id(tmp_path: Path) -> None:
    # v11 emits [CALL_ID] only for non-null ids; the pattern must accept both forms.
    # Build the generation by hand: the v11 chat template refuses to render an
    # assistant tool call without an id.
    chat_template, hf_tokenizer, messages = _build(
        version=TokenizerVersion.v11, thinking_mode=ThinkingMode.none, tmp_path=tmp_path
    )
    prompt = render_template(template=chat_template, messages=messages)
    generation = 'Sure.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>'

    parsed_message = hf_tokenizer.parse_response(response=generation, prefix=prompt)

    assert parsed_message["tool_calls"][0]["function"]["name"] == "get_weather"
    assert parsed_message["tool_calls"][0]["id"] == ""
    assert parsed_message["content"] == "Sure."


@pytest.mark.parametrize("version", [TokenizerVersion.v3, TokenizerVersion.v7], ids=["v3", "v7"])
@pytest.mark.parametrize(
    ("generation", "expected_tool_calls"),
    [
        (
            'Sure.[TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Paris"}}]</s>',
            [{"id": "", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}],
        ),
        (
            'Sure.[TOOL_CALLS][{"id": "abcdefghi", "name": "get_weather", "arguments": {"city": "Paris"}}]</s>',
            [
                {
                    "id": "abcdefghi",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
                }
            ],
        ),
        (
            'Sure.[TOOL_CALLS][{"id": "abcdefghi", "name": "get_weather", "arguments": {"city": "Paris"}}, '
            '{"name": "get_time", "arguments": {"tz": "CET"}}]</s>',
            [
                {
                    "id": "abcdefghi",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
                },
                {"id": "", "type": "function", "function": {"name": "get_time", "arguments": {"tz": "CET"}}},
            ],
        ),
    ],
    ids=["without-id", "with-id", "mixed"],
)
def test_parse_response_pre_v11_tool_call_id_variants(
    version: TokenizerVersion,
    generation: str,
    expected_tool_calls: list[dict[str, Any]],
    tmp_path: Path,
) -> None:
    chat_template, hf_tokenizer, messages = _build(version=version, thinking_mode=ThinkingMode.none, tmp_path=tmp_path)
    prompt = render_template(template=chat_template, messages=messages)

    parsed_message = hf_tokenizer.parse_response(response=generation, prefix=prompt)

    assert parsed_message["content"] == "Sure."
    assert parsed_message["tool_calls"] == expected_tool_calls


@pytest.mark.parametrize("version", [TokenizerVersion.v3, TokenizerVersion.v7], ids=["v3", "v7"])
def test_parse_response_pre_v11_streaming_matches_batch(version: TokenizerVersion, tmp_path: Path) -> None:
    # Splitting a chunk right at [TOOL_CALLS] exercises open_pattern's 1-chunk
    # streaming deferral and verifies the finalized message matches batch parsing.
    chat_template, hf_tokenizer, messages = _build(version=version, thinking_mode=ThinkingMode.none, tmp_path=tmp_path)
    prompt = render_template(template=chat_template, messages=messages)
    chunks = [
        "Sure.",
        "[TOOL_CALLS]",
        '[{"id": "abcdefghi", "name": "get_weather", "arguments": {"city": "Paris"}}, ',
        '{"name": "get_time", "arguments": {"tz": "CET"}}]',
        "</s>",
    ]
    generation = "".join(chunks)

    parser = ResponseParser(response_template=hf_tokenizer.response_template, prefix=prompt)
    for chunk in chunks:
        parser.feed(text=chunk)
    streamed_message, _ = parser.finalize()

    batch_message = hf_tokenizer.parse_response(response=generation, prefix=prompt)
    assert streamed_message == batch_message


def test_parse_response_system_then_assistant(tmp_path: Path) -> None:
    # A system message directly before the final assistant turn: only the
    # [/SYSTEM_PROMPT] start_anchor keeps earlier content out of the parse.
    # The v13 chat template rejects a system message after an assistant turn, so
    # the prefix is built by hand.
    _, hf_tokenizer, _ = _build(version=TokenizerVersion.v13, thinking_mode=ThinkingMode.special, tmp_path=tmp_path)
    prefix = (
        "<s>[SYSTEM_PROMPT]old sys[/SYSTEM_PROMPT][INST]hi[/INST]old answer</s>[SYSTEM_PROMPT]new sys[/SYSTEM_PROMPT]"
    )
    generation = 'Hello[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>'

    parsed_message = hf_tokenizer.parse_response(response=generation, prefix=prefix)

    assert parsed_message["content"] == "Hello"
    assert parsed_message["tool_calls"][0]["function"]["name"] == "get_weather"


def _agentic_prefix_messages() -> list[dict[str, Any]]:
    r"""system + user + assistant tool call + tool result + user."""
    return [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "type": "function",
                    "id": "abcdefghi",
                    "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "abcdefghi", "content": "sunny, 22C"},
        {"role": "user", "content": "and London?"},
    ]


@pytest.mark.parametrize(
    ("version", "thinking_mode"),
    [
        (TokenizerVersion.v13, ThinkingMode.special),
        (TokenizerVersion.v11, ThinkingMode.plain),
        (TokenizerVersion.v7, ThinkingMode.none),
    ],
    ids=["v13", "v11", "v7"],
)
def test_parse_response_multi_turn_with_tool_results(
    version: TokenizerVersion, thinking_mode: ThinkingMode, tmp_path: Path
) -> None:
    # Full agentic prefix: the [/TOOL_RESULTS] start anchor must keep the earlier
    # tool call and tool result out of the parsed final turn.
    chat_template, hf_tokenizer, _ = _build(version=version, thinking_mode=thinking_mode, tmp_path=tmp_path)
    messages = _agentic_prefix_messages()
    final_assistant: dict[str, Any] = {"role": "assistant", "content": "London is rainy, 18C."}

    prompt = render_template(template=chat_template, messages=messages)
    full_response = render_template(template=chat_template, messages=[*messages, final_assistant])
    generation = full_response[len(prompt) :]

    parsed_message = hf_tokenizer.parse_response(response=generation, prefix=prompt)

    assert parsed_message["content"] == "London is rainy, 18C."
    assert "tool_calls" not in parsed_message
    assert "reasoning_content" not in parsed_message


def test_parse_response_multi_turn_final_tool_call_with_thinking(tmp_path: Path) -> None:
    # Multi-turn prefix whose final assistant turn carries both thinking and a tool
    # call: all three fields must be parsed from the same generation.
    chat_template, hf_tokenizer, _ = _build(
        version=TokenizerVersion.v13, thinking_mode=ThinkingMode.special, tmp_path=tmp_path
    )
    messages = _agentic_prefix_messages()
    final_assistant: dict[str, Any] = {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "need London weather"},
            {"type": "text", "text": "Let me check."},
        ],
        "tool_calls": [
            {
                "type": "function",
                "id": "jkl012mno",
                "function": {"name": "get_weather", "arguments": {"city": "London"}},
            }
        ],
    }

    prompt = render_template(template=chat_template, messages=messages)
    full_response = render_template(template=chat_template, messages=[*messages, final_assistant])
    generation = full_response[len(prompt) :]

    parsed_message = hf_tokenizer.parse_response(response=generation, prefix=prompt)

    assert parsed_message["reasoning_content"] == "need London weather"
    assert parsed_message["content"] == "Let me check."
    assert parsed_message["tool_calls"][0]["function"]["name"] == "get_weather"
    assert parsed_message["tool_calls"][0]["function"]["arguments"] == {"city": "London"}
    assert "id" not in parsed_message["tool_calls"][0]


def test_parse_response_v15_with_thinking_and_tool_call(tmp_path: Path) -> None:
    # v15 (model settings): same wire format as v13, exercised end to end.
    chat_template, hf_tokenizer, messages = _build(
        version=TokenizerVersion.v15,
        thinking_mode=ThinkingMode.special,
        tmp_path=tmp_path,
        model_settings_fields=frozenset({"reasoning_effort"}),
    )
    assistant_message = _assistant_message(with_thinking=True, with_tool_calls=True)

    prompt = render_template(template=chat_template, messages=messages)
    full_response = render_template(template=chat_template, messages=[*messages, assistant_message])
    generation = full_response[len(prompt) :]

    parsed_message = hf_tokenizer.parse_response(response=generation, prefix=prompt)

    assert parsed_message["reasoning_content"] == "let me check"
    assert parsed_message["content"] == "Sure."
    assert parsed_message["tool_calls"][0]["function"]["name"] == "get_weather"
    assert parsed_message["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}
    assert "id" not in parsed_message["tool_calls"][0]
