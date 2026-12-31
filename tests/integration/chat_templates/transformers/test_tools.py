import copy
from pathlib import Path
from typing import Any

import pytest
from jinja2.exceptions import TemplateError

from mistral_common.exceptions import InvalidMessageStructureException
from mistral_common.integrations.chat_templates.chat_templates import generate_chat_template
from mistral_common.integrations.chat_templates.template_generator import build_chat_template
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.validator import ValidationMode
from mistral_common.tokens.tokenizers.base import TokenizerVersion
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from tests.integration.chat_templates.fixtures_data import OPENAI_REQUEST_NON_CANONICAL_TOOLS
from tests.integration.chat_templates.transformers.hf_utils import encode_transformers_from_openai
from tests.utils.chat_templates.configs import ALL_TRANSFORMERS_CONFIGS, TestConfig, format_config_id
from tests.utils.chat_templates.helpers import (
    build_spm_path,
    build_tekken_json,
    build_template_config,
    encode_mistral_common,
)

_TOOLS_CONFIGS = [c for c in ALL_TRANSFORMERS_CONFIGS if c.version >= TokenizerVersion.v2]
_PRE_V13_TOOLS_CONFIGS = [c for c in _TOOLS_CONFIGS if c.version < TokenizerVersion.v13]
_PRE_V13_PLAIN_CONFIGS = [c for c in _PRE_V13_TOOLS_CONFIGS if not (c.image or c.audio or c.think)]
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


class TestPreV13ToolCallCountParity:
    @pytest.mark.parametrize(
        "config", _PRE_V13_TOOLS_CONFIGS, ids=[format_config_id(c) for c in _PRE_V13_TOOLS_CONFIGS]
    )
    def test_balanced_tool_results_render_like_tokenizer(self, config: TestConfig, tmp_path: Path) -> None:
        tokenizer_path = (
            build_spm_path(config=config, output_dir=tmp_path)
            if config.spm
            else build_tekken_json(config=config, output_dir=tmp_path)
        )
        mistral_tokenizer = MistralTokenizer.from_file(str(tokenizer_path), mode=ValidationMode.test)
        openai_conv = {
            "messages": [
                {"role": "user", "content": "Add 2+2 and 3+3"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": call_id, "type": "function", "function": {"name": "add", "arguments": "{}"}}
                        for call_id in ("call0001a", "call0002a")
                    ],
                },
                {"role": "tool", "tool_call_id": "call0001a", "content": "4"},
                {"role": "tool", "tool_call_id": "call0002a", "content": "6"},
                {"role": "assistant", "content": "The answers are 4 and 6."},
                {"role": "user", "content": "Thanks"},
            ],
            "tools": [{"type": "function", "function": {"name": "add", "parameters": {"type": "object"}}}],
        }
        request = ChatCompletionRequest.from_openai(**copy.deepcopy(openai_conv))
        chat_template = build_chat_template(config=build_template_config(config))

        rendered = encode_transformers_from_openai(chat_template, copy.deepcopy(openai_conv))

        assert rendered == encode_mistral_common(mistral_tokenizer, request, config.spm)

    @pytest.mark.parametrize(
        "config", _PRE_V13_PLAIN_CONFIGS, ids=[format_config_id(c) for c in _PRE_V13_PLAIN_CONFIGS]
    )
    def test_missing_tool_result_rejected_like_tokenizer(self, config: TestConfig, tmp_path: Path) -> None:
        tokenizer_path = (
            build_spm_path(config=config, output_dir=tmp_path)
            if config.spm
            else build_tekken_json(config=config, output_dir=tmp_path)
        )
        mistral_tokenizer = MistralTokenizer.from_file(str(tokenizer_path), mode=ValidationMode.test)
        openai_conv = {
            "messages": [
                {"role": "user", "content": "Add 2+2 and 3+3"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": call_id, "type": "function", "function": {"name": "add", "arguments": "{}"}}
                        for call_id in ("call0001a", "call0002a")
                    ],
                },
                {"role": "tool", "tool_call_id": "call0001a", "content": "4"},
                {"role": "assistant", "content": "Done"},
                {"role": "user", "content": "Thanks"},
            ],
            "tools": [{"type": "function", "function": {"name": "add", "parameters": {"type": "object"}}}],
        }
        request = ChatCompletionRequest.from_openai(**copy.deepcopy(openai_conv))
        chat_template = build_chat_template(config=build_template_config(config))

        with pytest.raises(TemplateError, match="Not the same number of function calls and responses"):
            encode_transformers_from_openai(chat_template, copy.deepcopy(openai_conv))
        with pytest.raises(
            InvalidMessageStructureException, match="Not the same number of function calls and responses"
        ):
            encode_mistral_common(mistral_tokenizer, request, config.spm)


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
