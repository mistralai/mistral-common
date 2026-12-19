import copy
from pathlib import Path
from typing import Any

import pytest
from jinja2.exceptions import TemplateError

from mistral_common.exceptions import InvalidMessageStructureException
from mistral_common.integrations.chat_templates.chat_templates import generate_chat_template
from mistral_common.integrations.chat_templates.template_generator import build_chat_template
from mistral_common.protocol.instruct.chunk import TextChunk
from mistral_common.protocol.instruct.messages import AssistantMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.validator import ValidationMode
from mistral_common.tokens.tokenizers.base import TokenizerVersion
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from tests.integration.chat_templates.fixtures_data import (
    get_parity_conversations,
    iter_render_args,
    parse_tool_call_arguments,
)
from tests.integration.chat_templates.transformers.hf_utils import (
    _to_openai_request,
    build_hf_tokenizer,
    encode_hf_assistant_tokens,
    encode_hf_tokens,
    encode_transformers,
    encode_transformers_from_openai,
)
from tests.utils.chat_templates.configs import ALL_TRANSFORMERS_CONFIGS, TestConfig, format_config_id
from tests.utils.chat_templates.helpers import (
    build_spm_path,
    build_tekken_json,
    build_template_config,
    encode_mistral_common,
    encode_mistral_common_assistant_tokens,
)


class TestTransformersMistralCommonParity:
    @pytest.mark.parametrize(
        "config",
        ALL_TRANSFORMERS_CONFIGS,
        ids=[format_config_id(c) for c in ALL_TRANSFORMERS_CONFIGS],
    )
    @pytest.mark.parametrize("mode", [ValidationMode.test, ValidationMode.finetuning])
    def test_chat_template(self, config: TestConfig, mode: ValidationMode, tmp_path: Path) -> None:
        conversations = get_parity_conversations(config=config, mode=mode)

        if config.spm:
            tokenizer_path = build_spm_path(config=config, output_dir=tmp_path)
        else:
            tokenizer_path = build_tekken_json(config=config, output_dir=tmp_path)

        mistral_tokenizer = MistralTokenizer.from_file(str(tokenizer_path), mode=mode)

        settings_builder = mistral_tokenizer.instruct_tokenizer.tokenizer.model_settings_builder
        reasoning_effort_values = None
        reasoning_effort_default = None
        if settings_builder is not None and settings_builder.reasoning_effort is not None:
            reasoning_effort_values = tuple(str(value) for value in settings_builder.reasoning_effort.values)
            reasoning_effort_default = str(settings_builder.reasoning_effort.default)

        chat_template = generate_chat_template(
            spm=config.spm,
            tokenizer_version=config.version,
            image_support=config.image,
            audio_support=config.audio,
            thinking_support=config.think,
            default_system_prompt=None,
            plain_thinking_support=False,
            use_special_token_variables=True,
            model_settings_fields=config.model_settings_fields,
            reasoning_effort_values=reasoning_effort_values,
            reasoning_effort_default=reasoning_effort_default,
        )

        # Token ID comparison: apply_chat_template(tokenize=True) vs mistral-common.
        # Skipped for image/audio configs because multimodal tokens are generated
        # by encoders (not from text), so token IDs won't match.
        # Skipped for SPM because building an HF tokenizer from SPM is a separate concern.
        # Skipped for V1 because V1 emits control markers (e.g. [INST]) as literal
        # text, but the HF tokenizer treats them as special tokens and encodes
        # them as single IDs, making token-level parity impossible.
        compare_hf_tokens = (
            not config.image and not config.audio and not config.spm and config.version > TokenizerVersion.v1
        )
        hf_tokenizer = (
            build_hf_tokenizer(tekken_path=tokenizer_path, chat_template=chat_template) if compare_hf_tokens else None
        )

        if config.version <= TokenizerVersion.v2:
            for conv in conversations:
                for message in conv.messages:
                    # v1/v2 expect string content, not structured chunks.
                    # Mutate here rather than duplicating fixtures per version.
                    if isinstance(message, (UserMessage, AssistantMessage)) and isinstance(message.content, list):
                        assert len(message.content) == 1 and isinstance(message.content[0], TextChunk), (
                            "Only text content is supported for v1 and v2"
                        )
                        message.content = str(message.content[0].text)
        for conversation in conversations:
            for message in conversation.messages:
                if message.role == "tool" and message.name is None:
                    message.name = "tool"

            # Run transformers first since encode_mistral_common may mutate the conversation in-place
            transformers_encoded = encode_transformers(chat_template, conversation, keep_name_for_tools=True)

            # `ChatCompletionRequest.from_openai` reads the OpenAI `developer` role as `system`; so must the template.
            developer_request = _to_openai_request(conversation, keep_name_for_tools=True)
            for openai_message in developer_request["messages"]:
                if openai_message["role"] == "system":
                    openai_message["role"] = "developer"
            developer_encoded = encode_transformers_from_openai(chat_template, developer_request)

            if compare_hf_tokens:
                assert hf_tokenizer is not None
                hf_tokens = encode_hf_tokens(hf_tokenizer, conversation.model_copy(deep=True), keep_name_for_tools=True)
                mc_tokens = mistral_tokenizer.encode_chat_completion(conversation.model_copy(deep=True)).tokens
                assert mc_tokens == hf_tokens
                # The `{% generation %}` blocks mask exactly the tokens of the assistant messages.
                hf_assistant_tokens = encode_hf_assistant_tokens(
                    hf_tokenizer, conversation.model_copy(deep=True), keep_name_for_tools=True
                )
                mc_assistant_tokens = encode_mistral_common_assistant_tokens(
                    mistral_tokenizer, conversation.model_copy(deep=True)
                )
                assert hf_assistant_tokens == mc_assistant_tokens

            mistral_common_encoded = encode_mistral_common(mistral_tokenizer, conversation, config.spm)
            assert mistral_common_encoded == transformers_encoded
            assert mistral_common_encoded == developer_encoded

    @pytest.mark.parametrize(
        "config",
        ALL_TRANSFORMERS_CONFIGS,
        ids=[format_config_id(c) for c in ALL_TRANSFORMERS_CONFIGS],
    )
    def test_dict_tool_arguments_render_like_string_arguments(self, config: TestConfig) -> None:
        # Even with Transformers' `tojson`, `|safe` returns Markup and `str + Markup` HTML-escapes.
        template = build_chat_template(config=build_template_config(config))

        for mode, idx, render_args in iter_render_args(config=config):
            string_output = encode_transformers_from_openai(
                chat_template=template, openai_request=copy.deepcopy(render_args)
            )
            dict_output = encode_transformers_from_openai(
                chat_template=template, openai_request=parse_tool_call_arguments(render_args=render_args)
            )

            assert dict_output == string_output, f"Output mismatch for {config}, mode={mode}, conversation={idx}"

    @pytest.mark.parametrize(
        "config",
        ALL_TRANSFORMERS_CONFIGS,
        ids=[format_config_id(c) for c in ALL_TRANSFORMERS_CONFIGS],
    )
    def test_role_error(self, config: TestConfig) -> None:
        reasoning_effort_default = (
            "none"
            if config.version.supports_model_settings
            and (config.model_settings_fields is None or "reasoning_effort" in config.model_settings_fields)
            else None
        )
        chat_template = generate_chat_template(
            spm=config.spm,
            tokenizer_version=config.version,
            image_support=config.image,
            audio_support=config.audio,
            thinking_support=config.think,
            default_system_prompt=None,
            plain_thinking_support=False,
            use_special_token_variables=True,
            model_settings_fields=config.model_settings_fields,
            reasoning_effort_default=reasoning_effort_default,
            reasoning_effort_values=("none", "high") if reasoning_effort_default is not None else None,
        )

        # A single message must be a user or system message, as in the tokenizer
        with pytest.raises(TemplateError, match=r"Conversation must start with a user message or system message"):
            encode_transformers_from_openai(chat_template, {"messages": [{"role": "assistant", "content": "Hi"}]})

        # Starting with tool is rejected by the first-message constraint
        if config.version >= TokenizerVersion.v2:
            invalid_starts_with_tool = {
                "messages": [
                    {"role": "tool", "content": "result", "tool_call_id": "123456789", "name": "f"},
                    {"role": "user", "content": "Hello"},
                ]
            }

            if config.version >= TokenizerVersion.v7:
                first_msg_match = r"Conversation must start with a user, system or assistant message, got tool\."
            else:
                first_msg_match = r"Conversation must start with a user message, got tool\."

            with pytest.raises(TemplateError, match=first_msg_match):
                encode_transformers_from_openai(chat_template, invalid_starts_with_tool)

        # Invalid role after user is caught by the transition table
        invalid_role = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "invalid", "content": "Hello"},
            ]
        }

        with pytest.raises(TemplateError, match=r"Unexpected role 'invalid' after role 'user'"):
            encode_transformers_from_openai(chat_template, invalid_role)

        # Tool after user is rejected by the transition table (tool can only follow assistant or tool)
        if config.version >= TokenizerVersion.v2:
            invalid_tool_after_user = {
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "tool", "content": "result", "tool_call_id": "123456789"},
                ]
            }
            with pytest.raises(TemplateError, match=r"Unexpected role 'tool' after role 'user'"):
                encode_transformers_from_openai(chat_template, invalid_tool_after_user)

        # Before v7, system after assistant is rejected, also when sent as the OpenAI developer role.
        # From v7, it is read as a user message (see `REQUEST_SYSTEMS_AFTER_ASSISTANT_TEST`).
        if config.version < TokenizerVersion.v7:
            for system_role in ["system", "developer"]:
                invalid_system_after_assistant = {
                    "messages": [
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Hi"},
                        {"role": system_role, "content": "New system prompt"},
                        {"role": "user", "content": "World"},
                    ]
                }
                with pytest.raises(TemplateError, match=r"Unexpected role 'system' after role 'assistant'"):
                    encode_transformers_from_openai(chat_template, invalid_system_after_assistant)

        # Before v7, system after tool is rejected. From v7, see `REQUEST_SYSTEM_AFTER_TOOL_TEST`.
        if TokenizerVersion.v2 <= config.version < TokenizerVersion.v7:
            invalid_system_after_tool = {
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {"id": "123456789", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                        ],
                    },
                    {"role": "tool", "content": "result", "tool_call_id": "123456789", "name": "f"},
                    {"role": "system", "content": "New system prompt"},
                    {"role": "user", "content": "World"},
                ]
            }
            with pytest.raises(TemplateError, match=r"Unexpected role 'system' after role 'tool'"):
                encode_transformers_from_openai(chat_template, invalid_system_after_tool)

    @pytest.mark.parametrize(
        "config",
        ALL_TRANSFORMERS_CONFIGS,
        ids=[format_config_id(c) for c in ALL_TRANSFORMERS_CONFIGS],
    )
    def test_empty_conversation_raises(self, config: TestConfig, tmp_path: Path) -> None:
        # The tokenizer rejects an empty conversation in every mode; the template does too, default prompt or not.
        if config.spm:
            tokenizer_path = build_spm_path(config=config, output_dir=tmp_path)
        else:
            tokenizer_path = build_tekken_json(config=config, output_dir=tmp_path)
        for mode in [ValidationMode.test, ValidationMode.finetuning]:
            mistral_tokenizer = MistralTokenizer.from_file(str(tokenizer_path), mode=mode)
            with pytest.raises(InvalidMessageStructureException, match="Conversation must have at least one message"):
                mistral_tokenizer.encode_chat_completion(ChatCompletionRequest(messages=[]))

        has_reasoning_effort = config.version.supports_model_settings and (
            config.model_settings_fields is None or "reasoning_effort" in config.model_settings_fields
        )
        for default_system_prompt in [None, "Default prompt."]:
            chat_template = generate_chat_template(
                spm=config.spm,
                tokenizer_version=config.version,
                image_support=config.image,
                audio_support=config.audio,
                thinking_support=config.think,
                default_system_prompt=default_system_prompt,
                plain_thinking_support=False,
                use_special_token_variables=True,
                model_settings_fields=config.model_settings_fields,
                reasoning_effort_default="none" if has_reasoning_effort else None,
                reasoning_effort_values=("none", "high") if has_reasoning_effort else None,
            )
            with pytest.raises(TemplateError, match="Conversation must have at least one message"):
                encode_transformers_from_openai(chat_template, {"messages": []})

    @pytest.mark.parametrize(
        "config",
        ALL_TRANSFORMERS_CONFIGS,
        ids=[format_config_id(c) for c in ALL_TRANSFORMERS_CONFIGS],
    )
    def test_empty_messages_keep_system_order_check(self, config: TestConfig) -> None:
        # Skipping empty content must not hide a misplaced system message, nor flag a well-placed one.
        # From v7, a system message after an assistant message is read as a user message, so it is not misplaced.
        chat_template = build_chat_template(config=build_template_config(config))

        if config.version < TokenizerVersion.v7:
            for empty_content in ["", [{"type": "text", "text": ""}]]:
                invalid_empty_system_after_assistant = {
                    "messages": [
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Hi"},
                        {"role": "system", "content": empty_content},
                        {"role": "user", "content": "World"},
                    ]
                }
                with pytest.raises(TemplateError, match=r"Unexpected role 'system' after role 'assistant'"):
                    encode_transformers_from_openai(chat_template, invalid_empty_system_after_assistant)

        system_after_empty_user = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
                {"role": "user", "content": ""},
                {"role": "system", "content": "New system prompt"},
                {"role": "user", "content": "World"},
            ]
        }
        assert "New system prompt" in encode_transformers_from_openai(chat_template, system_after_empty_user)

    @pytest.mark.parametrize(
        "config",
        ALL_TRANSFORMERS_CONFIGS,
        ids=[format_config_id(c) for c in ALL_TRANSFORMERS_CONFIGS],
    )
    def test_invalid_chunks(
        self,
        config: TestConfig,
        invalid_sp_think: dict[str, Any],
        invalid_sp_random: dict[str, Any],
        invalid_assistant_think: dict[str, Any],
        invalid_assistant_random: dict[str, Any],
        invalid_user_image: dict[str, Any],
        invalid_user_audio: dict[str, Any],
        invalid_user_random: dict[str, Any],
    ) -> None:
        sp_invalids = [invalid_sp_random, invalid_sp_think]
        assistant_invalids = [invalid_assistant_random, invalid_assistant_think]
        user_invalids = [invalid_user_image, invalid_user_audio, invalid_user_random]

        invalid_convs = [invalid_sp_random, invalid_user_random, invalid_assistant_random]
        if not config.think:
            invalid_convs += [invalid_sp_think, invalid_assistant_think]
        if not config.image:
            invalid_convs += [invalid_user_image]
        if not config.audio:
            invalid_convs += [invalid_user_audio]

        reasoning_effort_default = (
            "none"
            if config.version.supports_model_settings
            and (config.model_settings_fields is None or "reasoning_effort" in config.model_settings_fields)
            else None
        )
        chat_template = generate_chat_template(
            spm=config.spm,
            tokenizer_version=config.version,
            image_support=config.image,
            audio_support=config.audio,
            thinking_support=config.think,
            default_system_prompt=None,
            plain_thinking_support=False,
            use_special_token_variables=True,
            model_settings_fields=config.model_settings_fields,
            reasoning_effort_default=reasoning_effort_default,
            reasoning_effort_values=("none", "high") if reasoning_effort_default is not None else None,
        )
        # Not using parametrize here because invalid_convs depends on the version/image/audio/think
        # parameters from the outer parametrize. Each sub-case is identifiable via the TemplateError
        # match string which includes the role and allowed chunks.
        is_v15_plus = config.version >= TokenizerVersion.v15
        for conv in invalid_convs:
            msg_template = "Only {chunks} chunks are supported in {role} message content."
            if conv in sp_invalids:
                if config.think and not is_v15_plus:
                    chunks = "text and thinking"
                elif config.audio and is_v15_plus:
                    chunks = "text and audio"
                else:
                    chunks = "text"
                role = "system"
            elif conv in user_invalids:
                chunks = "text"
                if config.image:
                    chunks += ", image and image_url"
                if config.audio:
                    chunks += ", input_audio and audio_url"
                role = "user"
            elif conv in assistant_invalids:
                desc_parts = ["text"]
                if config.think:
                    desc_parts.append("thinking")
                if len(desc_parts) == 1:
                    chunks = "text"
                else:
                    chunks = ", ".join(desc_parts[:-1]) + " and " + desc_parts[-1]
                role = "assistant"

            err_msg = msg_template.format(chunks=chunks, role=role)
            with pytest.raises(TemplateError, match=err_msg):
                encode_transformers_from_openai(chat_template, conv)
