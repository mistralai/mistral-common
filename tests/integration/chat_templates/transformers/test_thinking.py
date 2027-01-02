from pathlib import Path
from typing import Any

import pytest
from jinja2.exceptions import TemplateError
from pydantic import ValidationError

from mistral_common.integrations.chat_templates.chat_templates import generate_chat_template
from mistral_common.protocol.instruct.chunk import TextChunk, ThinkChunk
from mistral_common.protocol.instruct.messages import (
    AssistantMessage,
    ReasoningFieldFormat,
    SystemMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.validator import ValidationMode
from mistral_common.tokens.tokenizers.base import TokenizerVersion
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from tests.integration.chat_templates.fixtures_data import get_conversations
from tests.integration.chat_templates.transformers.hf_utils import (
    encode_transformers,
    encode_transformers_from_openai,
)
from tests.utils.chat_templates.configs import ALL_CONFIGS, TestConfig, format_config_id
from tests.utils.chat_templates.helpers import (
    build_tekken_json,
    build_test_template,
    encode_mistral_common,
    get_mistral_tokenizer,
)

_THINKING_CONFIGS = [c for c in ALL_CONFIGS if c.think or c.plain_think]
# The Mistral API returns the `thinking` field as a list of text chunks.
_API_THINKING = [{"type": "text", "text": "Simple sum."}]


class TestThinkChunkParity:
    @pytest.mark.parametrize(
        ("version", "image"),
        [
            (TokenizerVersion.v13, False),
            (TokenizerVersion.v13, True),
            (TokenizerVersion.v15, False),
            (TokenizerVersion.v15, True),
        ],
    )
    @pytest.mark.parametrize("mode", [ValidationMode.test, ValidationMode.finetuning])
    def test_think_chunk_encoding_parity(
        self, version: TokenizerVersion, image: bool, mode: ValidationMode, tmp_path: Path
    ) -> None:
        mistral_tok = get_mistral_tokenizer(
            spm=False,
            tokenizer_version=version,
            validation_mode=mode,
            image=image,
            audio=False,
            think=True,
            output_dir=tmp_path,
        )
        chat_template = generate_chat_template(
            spm=False,
            tokenizer_version=version,
            image_support=image,
            audio_support=False,
            thinking_support=True,
            default_system_prompt=None,
            plain_thinking_support=False,
            use_special_token_variables=True,
            model_settings_fields=None,
            reasoning_effort_default="none" if version.supports_model_settings else None,
            reasoning_effort_values=("none", "high") if version.supports_model_settings else None,
        )

        system_message = (
            SystemMessage(
                content=[
                    TextChunk(text="Be helpful."),
                    ThinkChunk(thinking="System thought."),
                ]
            )
            if version == TokenizerVersion.v13
            else SystemMessage(content="Be helpful.")
        )
        messages: list[SystemMessage | UserMessage | AssistantMessage] = [
            system_message,
            UserMessage(content="What is 2+2?"),
            AssistantMessage(
                content=[
                    ThinkChunk(thinking="Simple arithmetic."),
                    TextChunk(text="4."),
                ]
            ),
        ]
        if mode == ValidationMode.test:
            messages.append(UserMessage(content="And 3+3?"))

        conversation = ChatCompletionRequest(messages=messages)

        mistral_encoded = encode_mistral_common(mistral_tok, conversation, spm=False)
        transformers_flat_encoded = encode_transformers(chat_template, conversation)
        transformers_chunks_encoded = encode_transformers_from_openai(
            chat_template,
            conversation.to_openai(reasoning_field_format=ReasoningFieldFormat.thinking_chunks),
        )

        if version == TokenizerVersion.v13:
            assert "[THINK]System thought.[/THINK]" in mistral_encoded
        assert "[THINK]Simple arithmetic.[/THINK]4." in mistral_encoded
        assert transformers_flat_encoded == mistral_encoded
        assert transformers_chunks_encoded == mistral_encoded


class TestNonStringThinkingParity:
    @pytest.mark.parametrize(
        "assistant_message",
        [
            {"content": [{"type": "thinking", "thinking": _API_THINKING}, {"type": "text", "text": "4."}]},
            {"content": [{"type": "thinking", "thinking": None}, {"type": "text", "text": "4."}]},
            {"content": "4.", "reasoning_content": _API_THINKING},
        ],
        ids=["text-chunks", "null", "reasoning-content"],
    )
    @pytest.mark.parametrize("config", _THINKING_CONFIGS, ids=format_config_id)
    def test_rejected_in_assistant_message(self, config: TestConfig, assistant_message: dict[str, Any]) -> None:
        openai_request: dict[str, Any] = {
            "messages": [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", **assistant_message}]
        }

        with pytest.raises(ValidationError, match="thinking"):
            ChatCompletionRequest.from_openai(**openai_request)
        with pytest.raises(TemplateError, match="Thinking content must be a string in assistant message contents"):
            encode_transformers_from_openai(
                chat_template=build_test_template(config=config), openai_request=openai_request
            )

    # v15 system messages do not support thinking chunks at all.
    @pytest.mark.parametrize(
        "config", [c for c in _THINKING_CONFIGS if c.version < TokenizerVersion.v15], ids=format_config_id
    )
    def test_rejected_in_system_message(self, config: TestConfig) -> None:
        openai_request: dict[str, Any] = {
            "messages": [
                {"role": "system", "content": [{"type": "thinking", "thinking": _API_THINKING}]},
                {"role": "user", "content": "What is 2+2?"},
            ]
        }

        with pytest.raises(ValidationError, match="thinking"):
            ChatCompletionRequest.from_openai(**openai_request)
        with pytest.raises(TemplateError, match="Thinking content must be a string in system message contents"):
            encode_transformers_from_openai(
                chat_template=build_test_template(config=config), openai_request=openai_request
            )

    @pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
    @pytest.mark.parametrize("config", _THINKING_CONFIGS, ids=format_config_id)
    def test_empty_list_reasoning_is_ignored(self, config: TestConfig, field: str, tmp_path: Path) -> None:
        openai_request: dict[str, Any] = {
            "messages": [
                {"role": "user", "content": "What is 2+2?"},
                {"role": "assistant", "content": "4.", field: []},
                {"role": "user", "content": "And 3+3?"},
            ]
        }
        mistral_tokenizer = MistralTokenizer.from_file(
            tokenizer_filename=str(build_tekken_json(config=config, output_dir=tmp_path)), mode=ValidationMode.test
        )

        assert encode_transformers_from_openai(
            chat_template=build_test_template(config=config), openai_request=openai_request
        ) == encode_mistral_common(
            mistral_tokenizer=mistral_tokenizer,
            chat_request=ChatCompletionRequest.from_openai(**openai_request),
            spm=config.spm,
        )


class TestPlainThinkingValidation:
    def test_plain_thinking_v11_works(self) -> None:
        template = generate_chat_template(
            spm=False,
            tokenizer_version=TokenizerVersion.v11,
            image_support=False,
            audio_support=False,
            thinking_support=False,
            default_system_prompt=None,
            plain_thinking_support=True,
            use_special_token_variables=True,
            model_settings_fields=None,
            reasoning_effort_values=None,
            reasoning_effort_default=None,
        )
        assert "<think>" in template
        assert "</think>" in template
        assert "[THINK]" not in template


class TestPlainThinkParity:
    @pytest.mark.parametrize(
        ("image", "mode"),
        [
            (False, ValidationMode.test),
            (False, ValidationMode.finetuning),
            (True, ValidationMode.test),
            (True, ValidationMode.finetuning),
        ],
    )
    def test_plain_think_vs_mistral_common_baseline(self, image: bool, mode: ValidationMode, tmp_path: Path) -> None:
        version = TokenizerVersion.v11
        conversations = get_conversations(
            tokenizer_version=version, validation_mode=mode, image=image, audio=False, think=False
        )

        mistral_tok = get_mistral_tokenizer(
            spm=False,
            tokenizer_version=version,
            validation_mode=mode,
            image=image,
            audio=False,
            think=False,
            output_dir=tmp_path,
        )
        plain_think_template = generate_chat_template(
            spm=False,
            tokenizer_version=version,
            image_support=image,
            audio_support=False,
            thinking_support=False,
            default_system_prompt=None,
            plain_thinking_support=True,
            use_special_token_variables=True,
            model_settings_fields=None,
            reasoning_effort_default="none" if version.supports_model_settings else None,
            reasoning_effort_values=("none", "high") if version.supports_model_settings else None,
        )

        for conversation in conversations:
            plain_think_encoded = encode_transformers(plain_think_template, conversation)
            mistral_encoded = encode_mistral_common(mistral_tok, conversation, spm=False)

            assert plain_think_encoded == mistral_encoded

    @pytest.mark.parametrize("image", [False, True])
    def test_plain_think_vs_mistral_common_with_thinking(self, image: bool, tmp_path: Path) -> None:
        version = TokenizerVersion.v11

        mistral_tok = get_mistral_tokenizer(
            spm=False,
            tokenizer_version=version,
            validation_mode=ValidationMode.finetuning,
            image=image,
            audio=False,
            think=False,
            output_dir=tmp_path,
        )
        plain_think_template = generate_chat_template(
            spm=False,
            tokenizer_version=version,
            image_support=image,
            audio_support=False,
            thinking_support=False,
            default_system_prompt=None,
            plain_thinking_support=True,
            use_special_token_variables=True,
            model_settings_fields=None,
            reasoning_effort_default="none" if version.supports_model_settings else None,
            reasoning_effort_values=("none", "high") if version.supports_model_settings else None,
        )

        # Build a conversation with thinking chunks
        think_conversation = ChatCompletionRequest(  # type: ignore[type-var]
            messages=[
                SystemMessage(
                    content=[
                        TextChunk(text="You are a helpful assistant."),
                        ThinkChunk(thinking="System reasoning."),
                        TextChunk(text="Be concise."),
                    ],
                ),
                UserMessage(content=[TextChunk(text="What is 2+2?")]),
                AssistantMessage(
                    content=[
                        ThinkChunk(thinking="Simple arithmetic."),
                        TextChunk(text="4."),
                    ],
                    tool_calls=[],
                ),
                UserMessage(content=[TextChunk(text="Thanks.")]),
                AssistantMessage(content=[TextChunk(text="You're welcome.")]),
            ],
        )

        # Same conversation without thinking chunks
        no_think_conversation = ChatCompletionRequest(  # type: ignore[type-var]
            messages=[
                SystemMessage(content="You are a helpful assistant.Be concise."),
                UserMessage(content=[TextChunk(text="What is 2+2?")]),
                AssistantMessage(content="4.", tool_calls=[]),
                UserMessage(content=[TextChunk(text="Thanks.")]),
                AssistantMessage(content=[TextChunk(text="You're welcome.")]),
            ],
        )

        # Render with plain think template (has <think> tags)
        plain_think_encoded = encode_transformers(plain_think_template, think_conversation)

        # Render baseline without think chunks via mistral-common
        baseline_encoded = encode_mistral_common(mistral_tok, no_think_conversation, spm=False)

        # Verify think tags are present
        assert "<think>System reasoning.</think>" in plain_think_encoded
        assert "<think>Simple arithmetic.</think>" in plain_think_encoded
        assert "[THINK]" not in plain_think_encoded

        # Verify stripping think tags recovers the baseline
        stripped = plain_think_encoded.replace("<think>System reasoning.</think>", "").replace(
            "<think>Simple arithmetic.</think>", ""
        )
        assert stripped == baseline_encoded

    @pytest.mark.parametrize("image", [False, True])
    @pytest.mark.parametrize("mode", [ValidationMode.test, ValidationMode.finetuning])
    def test_plain_think_comprehensive(self, image: bool, mode: ValidationMode, tmp_path: Path) -> None:
        version = TokenizerVersion.v11
        # Use non-thinking conversations (plain think uses same base conversations)
        conversations = get_conversations(
            tokenizer_version=version, validation_mode=mode, image=image, audio=False, think=False
        )

        mistral_tok = get_mistral_tokenizer(
            spm=False,
            tokenizer_version=version,
            validation_mode=mode,
            image=image,
            audio=False,
            think=False,
            output_dir=tmp_path,
        )
        plain_think_template = generate_chat_template(
            spm=False,
            tokenizer_version=version,
            image_support=image,
            audio_support=False,
            thinking_support=False,
            default_system_prompt=None,
            plain_thinking_support=True,
            use_special_token_variables=True,
            model_settings_fields=None,
            reasoning_effort_default="none" if version.supports_model_settings else None,
            reasoning_effort_values=("none", "high") if version.supports_model_settings else None,
        )

        for conversation in conversations:
            # Plain think template with non-think conversations should match v11 base
            plain_encoded = encode_transformers(plain_think_template, conversation)
            mistral_encoded = encode_mistral_common(mistral_tok, conversation, spm=False)
            assert plain_encoded == mistral_encoded
