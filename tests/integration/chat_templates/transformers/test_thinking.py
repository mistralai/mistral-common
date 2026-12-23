from pathlib import Path

import pytest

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
from tests.integration.chat_templates.fixtures_data import get_conversations
from tests.integration.chat_templates.transformers.hf_utils import (
    encode_transformers,
    encode_transformers_from_openai,
)
from tests.utils.chat_templates.helpers import encode_mistral_common, get_mistral_tokenizer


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

        legacy_openai = conversation.to_openai(reasoning_field_format=ReasoningFieldFormat.thinking_chunks)
        for msg in legacy_openai["messages"]:
            if isinstance(msg.get("content"), list):
                for block in msg["content"]:
                    if block.get("type") == "thinking":
                        block["closed"] = False
        transformers_legacy_closed_false_encoded = encode_transformers_from_openai(chat_template, legacy_openai)

        if version == TokenizerVersion.v13:
            assert "[THINK]System thought.[/THINK]" in mistral_encoded
        assert "[THINK]Simple arithmetic.[/THINK]4." in mistral_encoded
        assert transformers_flat_encoded == mistral_encoded
        assert transformers_chunks_encoded == mistral_encoded
        assert transformers_legacy_closed_false_encoded == mistral_encoded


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
