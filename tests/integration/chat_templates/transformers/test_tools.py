import copy
from pathlib import Path
from typing import Any

import pytest
from jinja2.exceptions import TemplateError

from mistral_common.exceptions import InvalidToolMessageException
from mistral_common.integrations.chat_templates.chat_templates import generate_chat_template
from mistral_common.integrations.chat_templates.template_generator import build_chat_template
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.validator import ValidationMode
from mistral_common.tokens.tokenizers.base import TokenizerVersion
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from tests.integration.chat_templates.fixtures_data import OPENAI_REQUEST_NON_CANONICAL_TOOLS
from tests.integration.chat_templates.transformers.hf_utils import encode_transformers, encode_transformers_from_openai
from tests.utils.chat_templates.configs import ALL_TRANSFORMERS_CONFIGS, TestConfig, format_config_id
from tests.utils.chat_templates.helpers import (
    build_spm_path,
    build_tekken_json,
    build_template_config,
    encode_mistral_common,
)

_TOOLS_CONFIGS = [c for c in ALL_TRANSFORMERS_CONFIGS if c.version >= TokenizerVersion.v2]
_V2_V3_CONFIGS = [
    c for c in ALL_TRANSFORMERS_CONFIGS if c.version in (TokenizerVersion.v2, TokenizerVersion.v3) and not c.image
]
_V2_V3_PARITY_TOOL_CONTENTS = [
    "",
    "true",
    "false",
    "null",
    "0",
    "4",
    "-4",
    "3.14",
    "0.0",
    "-0.0",
    "nan",
    "inf",
    "-inf",
    "hello",
]
_PARITY_TOOL_CALL_ARGUMENTS: tuple[str | dict[str, object] | None, ...] = (None, "", "{}", {})


class TestToolCallValidation:
    @pytest.mark.parametrize(
        ("spm", "version", "image", "audio", "think"),
        [
            (False, TokenizerVersion.v3, False, False, False),
            (True, TokenizerVersion.v3, False, False, False),
            (False, TokenizerVersion.v3, True, False, False),
            (True, TokenizerVersion.v3, True, False, False),
            (False, TokenizerVersion.v7, False, False, False),
            (True, TokenizerVersion.v7, False, False, False),
            (False, TokenizerVersion.v7, True, False, False),
            (True, TokenizerVersion.v7, True, False, False),
            (False, TokenizerVersion.v7, False, True, False),
            (False, TokenizerVersion.v11, False, False, False),
            (False, TokenizerVersion.v11, True, False, False),
            (False, TokenizerVersion.v11, False, True, False),
        ],
    )
    def test_tool_call_id_length(
        self,
        spm: bool,
        version: TokenizerVersion,
        image: bool,
        audio: bool,
        think: bool,
    ) -> None:
        invalid_id_conv = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "1", "function": {"name": "func", "arguments": "{}"}}],
                },
            ]
        }

        chat_template = generate_chat_template(
            spm=spm,
            tokenizer_version=version,
            image_support=image,
            audio_support=audio,
            thinking_support=think,
            default_system_prompt=None,
            plain_thinking_support=False,
            use_special_token_variables=True,
            model_settings_fields=None,
            reasoning_effort_default="none" if version.supports_model_settings else None,
            reasoning_effort_values=("none", "high") if version.supports_model_settings else None,
        )
        with pytest.raises(TemplateError, match="Tool call must have an id of 9 characters or numbers."):
            encode_transformers_from_openai(chat_template, invalid_id_conv)

    @pytest.mark.parametrize(
        ("spm", "version", "image", "audio", "think"),
        [
            (False, TokenizerVersion.v2, False, False, False),
            (True, TokenizerVersion.v2, False, False, False),
            (False, TokenizerVersion.v3, False, False, False),
            (True, TokenizerVersion.v3, False, False, False),
            (False, TokenizerVersion.v3, True, False, False),
            (True, TokenizerVersion.v3, True, False, False),
        ],
    )
    def test_content_with_tool_calls_rejected(
        self,
        spm: bool,
        version: TokenizerVersion,
        image: bool,
        audio: bool,
        think: bool,
    ) -> None:
        invalid_message_conv = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {
                    "role": "assistant",
                    "content": "hey",
                    "tool_calls": [{"id": "123456789", "function": {"name": "func", "arguments": "{}"}}],
                },
            ]
        }

        chat_template = generate_chat_template(
            spm=spm,
            tokenizer_version=version,
            image_support=image,
            audio_support=audio,
            thinking_support=think,
            default_system_prompt=None,
            plain_thinking_support=False,
            use_special_token_variables=True,
            model_settings_fields=None,
            reasoning_effort_default="none" if version.supports_model_settings else None,
            reasoning_effort_values=("none", "high") if version.supports_model_settings else None,
        )
        with pytest.raises(TemplateError, match="Assistant message cannot have both content and tool calls."):
            encode_transformers_from_openai(chat_template, invalid_message_conv)

    @pytest.mark.parametrize("version", [TokenizerVersion.v13, TokenizerVersion.v15])
    @pytest.mark.parametrize(
        "messages",
        [
            pytest.param(
                [
                    {"role": "user", "content": "Add"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "call0001a", "function": {"name": "add", "arguments": "{}"}},
                            {"id": "call0002a", "function": {"name": "add", "arguments": "{}"}},
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call0001a", "content": "4"},
                    {"role": "assistant", "content": "Done"},
                ],
                id="partial_results",
            ),
            pytest.param(
                [
                    {"role": "user", "content": "Add"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "call0001a", "function": {"name": "add", "arguments": "{}"}}],
                    },
                    {"role": "user", "content": "Skip"},
                    {"role": "assistant", "content": "Ok"},
                ],
                id="zero_results",
            ),
        ],
    )
    def test_v13_plus_missing_tool_results_rejected(
        self,
        version: TokenizerVersion,
        messages: list[dict[str, object]],
    ) -> None:
        chat_template = build_chat_template(config=build_template_config(TestConfig(version=version)))
        with pytest.raises(TemplateError, match="Not the same number of function calls and responses"):
            encode_transformers_from_openai(chat_template, {"messages": messages})


class TestToolDefinitionParity:
    @pytest.mark.parametrize("config", _TOOLS_CONFIGS, ids=[format_config_id(c) for c in _TOOLS_CONFIGS])
    def test_non_canonical_tools_render_like_tokenizer(self, config: TestConfig, tmp_path: Path) -> None:
        # The tokenizer drops `strict` and unknown keys, defaults `description` and `parameters`, and
        # writes its own key order: the template must render the same tool definitions.
        if config.spm:
            tokenizer_path = build_spm_path(config=config, output_dir=tmp_path)
        else:
            tokenizer_path = build_tekken_json(config=config, output_dir=tmp_path)
        mistral_tokenizer = MistralTokenizer.from_file(str(tokenizer_path), mode=ValidationMode.test)
        request = ChatCompletionRequest.from_openai(**copy.deepcopy(OPENAI_REQUEST_NON_CANONICAL_TOOLS))
        chat_template = build_chat_template(config=build_template_config(config))

        rendered = encode_transformers_from_openai(chat_template, copy.deepcopy(OPENAI_REQUEST_NON_CANONICAL_TOOLS))

        assert rendered == encode_mistral_common(mistral_tokenizer, request, config.spm)


class TestV2V3ToolResultParity:
    @pytest.mark.parametrize("config", _V2_V3_CONFIGS, ids=[format_config_id(c) for c in _V2_V3_CONFIGS])
    def test_v2_v3_tool_result_literals_render_like_tokenizer(self, config: TestConfig, tmp_path: Path) -> None:
        if config.spm:
            tokenizer_path = build_spm_path(config=config, output_dir=tmp_path)
        else:
            tokenizer_path = build_tekken_json(config=config, output_dir=tmp_path)
        mistral_tokenizer = MistralTokenizer.from_file(str(tokenizer_path), mode=ValidationMode.test)
        chat_template = build_chat_template(config=build_template_config(config))

        for content in _V2_V3_PARITY_TOOL_CONTENTS:
            openai_conv = {
                "messages": [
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
                    {"role": "tool", "tool_call_id": "abc123def", "name": "check", "content": content},
                ],
                "tools": [{"type": "function", "function": {"name": "check", "parameters": {"type": "object"}}}],
            }
            request = ChatCompletionRequest.from_openai(**copy.deepcopy(openai_conv))
            rendered = encode_transformers_from_openai(chat_template, copy.deepcopy(openai_conv))
            assert rendered == encode_mistral_common(mistral_tokenizer, request, config.spm), (
                f"Mismatch for {format_config_id(config)} with tool content={content!r}"
            )


class TestToolCallArgumentsParity:
    @pytest.mark.parametrize("config", _TOOLS_CONFIGS, ids=[format_config_id(c) for c in _TOOLS_CONFIGS])
    def test_null_and_empty_tool_call_arguments_render_like_tokenizer(self, config: TestConfig, tmp_path: Path) -> None:
        if config.spm:
            tokenizer_path = build_spm_path(config=config, output_dir=tmp_path)
        else:
            tokenizer_path = build_tekken_json(config=config, output_dir=tmp_path)
        mistral_tokenizer = MistralTokenizer.from_file(tokenizer_filename=str(tokenizer_path), mode=ValidationMode.test)
        chat_template = build_chat_template(config=build_template_config(config=config))

        for arguments in _PARITY_TOOL_CALL_ARGUMENTS:
            openai_conv: dict[str, Any] = {
                "messages": [
                    {"role": "user", "content": "Check status"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "abc123def",
                                "type": "function",
                                "function": {"name": "check", "arguments": arguments},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "abc123def", "name": "check", "content": "ok"},
                ],
                "tools": [{"type": "function", "function": {"name": "check", "parameters": {"type": "object"}}}],
            }
            request = ChatCompletionRequest.from_openai(**copy.deepcopy(openai_conv))
            rendered = encode_transformers_from_openai(
                chat_template=chat_template,
                openai_request=copy.deepcopy(openai_conv),
            )
            assert rendered == encode_mistral_common(
                mistral_tokenizer=mistral_tokenizer,
                chat_request=request,
                spm=config.spm,
            ), f"Mismatch for {format_config_id(config)} with tool call arguments={arguments!r}"


_PRE_V15_TOOL_CONFIGS = [
    c
    for c in ALL_TRANSFORMERS_CONFIGS
    if TokenizerVersion.v2 <= c.version < TokenizerVersion.v15 and not c.image and not c.audio and not c.think
]


def _tool_conversation(content: Any) -> dict[str, Any]:
    r"""Build a conversation with a single tool result."""
    return {
        "messages": [
            {"role": "user", "content": "Check status"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "abc123def", "type": "function", "function": {"name": "check", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "abc123def", "name": "check", "content": content},
        ],
        "tools": [{"type": "function", "function": {"name": "check", "parameters": {"type": "object"}}}],
    }


def _text(*texts: str) -> list[dict[str, str]]:
    r"""Build a list of text content chunks."""
    return [{"type": "text", "text": text} for text in texts]


class TestPreV15ToolTextChunksParity:
    @pytest.mark.parametrize(
        "config",
        [*_PRE_V15_TOOL_CONFIGS, TestConfig(version=TokenizerVersion.v15)],
        ids=format_config_id,
    )
    def test_tool_text_chunks_render_like_tokenizer(self, config: TestConfig, tmp_path: Path) -> None:
        if config.spm:
            tokenizer_path = build_spm_path(config=config, output_dir=tmp_path)
        else:
            tokenizer_path = build_tekken_json(config=config, output_dir=tmp_path)
        tokenizer = MistralTokenizer.from_file(tokenizer_filename=str(tokenizer_path), mode=ValidationMode.test)
        template = build_chat_template(config=build_template_config(config=config))
        variants: list[Any] = [
            _text("Sunny"),
            _text("Sunny", "", "22 degrees", ""),
            _text(""),
            _text("", ""),
            _text("4"),
            _text("3.", "14"),
            _text("3.14"),
            _text("true"),
            _text("null"),
            _text(" ", "\n"),
            _text('<b>& "quoted"</b>', "天気"),
            "plain string",
            "",
            [],
        ]
        if config.version >= TokenizerVersion.v15:
            # v15 joins adjacent chunks without separators and rejects lists containing only empty chunks.
            variants = [v for v in variants if v != _text("") and v != _text("", "") and v != []]
        for content in variants:
            conversation = _tool_conversation(content=content)
            if config.version != TokenizerVersion.v2:
                conversation["messages"][1]["tool_calls"].append(
                    {"id": "abc123ghi", "type": "function", "function": {"name": "check", "arguments": "{}"}}
                )
                conversation["messages"].append(
                    {"role": "tool", "tool_call_id": "abc123ghi", "name": "check", "content": _text("second", "result")}
                )
            request = ChatCompletionRequest.model_validate(copy.deepcopy(conversation))
            expected = encode_mistral_common(mistral_tokenizer=tokenizer, chat_request=request, spm=config.spm)
            assert encode_transformers(chat_template=template, chat_request=request, keep_name_for_tools=True) == (
                expected
            ), f"Mismatch for {format_config_id(config)} with tool content={content!r}"
            assert (
                encode_transformers_from_openai(chat_template=template, openai_request=copy.deepcopy(conversation))
                == expected
            ), f"Mismatch for {format_config_id(config)} with tool content={content!r}"

        if config.version < TokenizerVersion.v15:
            invalid_chunks: list[Any] = [
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                {"type": "thinking", "thinking": "private reasoning"},
                {"type": "text"},
                {"type": "text", "text": None},
                {"type": "text", "text": 3},
                {"text": "missing type"},
                "plain string",
                None,
            ]
            for chunk in invalid_chunks:
                conversation = _tool_conversation(content=[{"type": "text", "text": "ok"}, chunk])
                with pytest.raises(Exception, match=r"Only text chunks are supported in tool message content\.") as err:
                    encode_transformers_from_openai(chat_template=template, openai_request=conversation)
                assert "private reasoning" not in str(err.value)

            image = [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]
            request = ChatCompletionRequest.model_validate(_tool_conversation(content=image))
            with pytest.raises(InvalidToolMessageException, match="Unexpected content chunk types in tool message"):
                encode_mistral_common(mistral_tokenizer=tokenizer, chat_request=request, spm=config.spm)
