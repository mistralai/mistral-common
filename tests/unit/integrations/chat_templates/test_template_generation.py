from typing import Any

import pytest
from jinja2 import Environment, TemplateSyntaxError

from mistral_common.integrations.chat_templates.chat_templates import generate_chat_template
from mistral_common.integrations.chat_templates.template_generator import (
    _GENERATION_END,
    _GENERATION_START,
    MODEL_SETTINGS_FIELD_CHOICES,
    TemplateConfig,
    _render_content_call,
    build_chat_template,
)
from mistral_common.protocol.instruct.chunk import TextChunk
from mistral_common.tokens.tokenizers.base import TokenizerVersion
from mistral_common.tokens.tokenizers.model_settings_builder import ModelSettingsBuilder
from tests.integration.chat_recipes import build_user_assistant_request, build_user_content_request
from tests.utils.chat_templates.configs import TestConfig
from tests.utils.chat_templates.helpers import (
    build_render_args,
    build_template_config,
    build_test_template,
    load_golden_template,
    render_template,
)


class TestGenerateChatTemplateAPI:
    @pytest.fixture()
    def v13_template(self) -> str:
        return build_test_template(TestConfig(version=TokenizerVersion.v13))

    def test_basic_generation(self, v13_template: str) -> None:
        assert "{%- set default_system_message = '' %}" in v13_template
        assert "bos_token" in v13_template

    def test_generate_chat_template_forwards_model_settings_fields(self) -> None:
        selected_template = generate_chat_template(
            spm=False,
            tokenizer_version=TokenizerVersion.v15,
            image_support=False,
            audio_support=False,
            thinking_support=False,
            default_system_prompt=None,
            plain_thinking_support=False,
            use_special_token_variables=True,
            model_settings_fields=frozenset({"json_schema"}),
            reasoning_effort_values=None,
            reasoning_effort_default=None,
        )
        default_template = generate_chat_template(
            spm=False,
            tokenizer_version=TokenizerVersion.v15,
            image_support=False,
            audio_support=False,
            thinking_support=False,
            default_system_prompt=None,
            plain_thinking_support=False,
            use_special_token_variables=True,
            model_settings_fields=None,
            reasoning_effort_default="none",
            reasoning_effort_values=("none", "high"),
        )

        assert "response_format" in selected_template
        assert "response_format" not in default_template

    def test_default_system_prompt(self) -> None:
        template_with_prompt = generate_chat_template(
            spm=False,
            tokenizer_version=TokenizerVersion.v13,
            image_support=False,
            audio_support=False,
            thinking_support=False,
            default_system_prompt="You are a helpful assistant.",
            plain_thinking_support=False,
            use_special_token_variables=True,
            model_settings_fields=None,
            reasoning_effort_values=None,
            reasoning_effort_default=None,
        )
        assert "You are a helpful assistant." in template_with_prompt

    @pytest.mark.parametrize("version", [TokenizerVersion.v3, TokenizerVersion.v7, TokenizerVersion.v13])
    def test_leading_developer_message_replaces_default_system_prompt(self, version: TokenizerVersion) -> None:
        # The developer role is mapped to system in the aggregation, after the default system prompt is chosen.
        template = generate_chat_template(
            spm=False,
            tokenizer_version=version,
            image_support=False,
            audio_support=False,
            thinking_support=False,
            default_system_prompt="Default prompt.",
            plain_thinking_support=False,
            use_special_token_variables=True,
            model_settings_fields=None,
            reasoning_effort_values=None,
            reasoning_effort_default=None,
        )
        outputs = {
            role: render_template(
                template, [{"role": role, "content": "Be brief."}, {"role": "user", "content": "Hello"}]
            )
            for role in ["system", "developer"]
        }
        assert outputs["developer"] == outputs["system"]
        assert "Default prompt." not in outputs["developer"]

    @pytest.mark.parametrize("version", [TokenizerVersion.v7, TokenizerVersion.v13])
    def test_system_message_after_tool_result_renders_as_user_message(self, version: TokenizerVersion) -> None:
        # From v7, the normalizer reads a system message after an assistant or tool message as a user message.
        template = generate_chat_template(
            spm=False,
            tokenizer_version=version,
            image_support=False,
            audio_support=False,
            thinking_support=False,
            default_system_prompt=None,
            plain_thinking_support=False,
            use_special_token_variables=True,
            model_settings_fields=None,
            reasoning_effort_values=None,
            reasoning_effort_default=None,
        )
        tool_call = {"id": "123456789", "type": "function", "function": {"name": "tool1", "arguments": "{}"}}
        tool_turn = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": "123456789", "name": "tool1", "content": "32"},
        ]
        outputs = {
            role: render_template(template, [*tool_turn, {"role": role, "content": "Still running."}])
            for role in ["system", "developer", "user"]
        }
        assert outputs["system"] == outputs["developer"] == outputs["user"]

    @pytest.mark.parametrize(
        "version", [TokenizerVersion.v1, TokenizerVersion.v3, TokenizerVersion.v7, TokenizerVersion.v13]
    )
    def test_generation_blocks_can_be_left_out(self, version: TokenizerVersion) -> None:
        templates = {
            use_generation_blocks: generate_chat_template(
                spm=False,
                tokenizer_version=version,
                image_support=False,
                audio_support=False,
                thinking_support=False,
                default_system_prompt=None,
                plain_thinking_support=False,
                use_special_token_variables=True,
                model_settings_fields=None,
                reasoning_effort_values=None,
                reasoning_effort_default=None,
                use_generation_blocks=use_generation_blocks,
            )
            for use_generation_blocks in [True, False]
        }
        # Only the two tag lines are left out.
        assert _GENERATION_START in templates[True]
        assert _GENERATION_END in templates[True]
        assert templates[False] == templates[True].replace(_GENERATION_START + "\n", "").replace(
            _GENERATION_END + "\n", ""
        )
        # A Jinja2 environment without a `generation` extension only parses the template without the blocks.
        with pytest.raises(TemplateSyntaxError, match="generation"):
            Environment().parse(templates[True])
        Environment().parse(templates[False])
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Bye"},
        ]
        assert render_template(templates[False], messages) == render_template(templates[True], messages)

    def test_basic_static_dynamic_parity(self, v13_template: str) -> None:
        config = build_template_config(TestConfig(version=TokenizerVersion.v13))
        static_template = load_golden_template(config)
        request = build_user_assistant_request(user_content="Hello", assistant_content="Hi there!")

        static_output = render_template(static_template, **build_render_args(request))
        dynamic_output = render_template(v13_template, **build_render_args(request))

        assert static_output == dynamic_output

    def test_double_quotes_in_default_system_prompt(self) -> None:
        template = generate_chat_template(
            spm=False,
            tokenizer_version=TokenizerVersion.v7,
            image_support=False,
            audio_support=False,
            thinking_support=False,
            default_system_prompt='You are "the best" assistant.',
            plain_thinking_support=False,
            use_special_token_variables=True,
            model_settings_fields=None,
            reasoning_effort_values=None,
            reasoning_effort_default=None,
        )
        request = build_user_content_request(content=[TextChunk(text="Hello")])
        result = render_template(template, **build_render_args(request))
        assert 'You are "the best" assistant.' in result


class TestTemplateConfigModelSettings:
    def test_field_choices_match_model_settings_builder_fields(self) -> None:
        assert set(MODEL_SETTINGS_FIELD_CHOICES) == set(ModelSettingsBuilder.model_fields)

    @pytest.mark.parametrize("field", MODEL_SETTINGS_FIELD_CHOICES)
    def test_each_field_choice_builds_a_template(self, field: str) -> None:
        template = build_chat_template(
            config=TemplateConfig(
                version=TokenizerVersion.v15,
                model_settings_fields=frozenset({field}),
                reasoning_effort_values=("none", "high") if field == "reasoning_effort" else None,
                reasoning_effort_default=("none" if field == "reasoning_effort" else None),
            )
        )

        assert f'"{field}": ' in template

    def test_unknown_model_settings_field_raises(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            TemplateConfig(
                version=TokenizerVersion.v15,
                model_settings_fields=frozenset({"bogus"}),
            )

        assert str(excinfo.value) == (
            "Unknown model settings fields: bogus. Allowed fields are: reasoning_effort, json_schema."
        )

    def test_unknown_model_settings_fields_sorted_in_message(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            TemplateConfig(
                version=TokenizerVersion.v15,
                model_settings_fields=frozenset({"zzz", "aaa"}),
            )

        assert str(excinfo.value) == (
            "Unknown model settings fields: aaa, zzz. Allowed fields are: reasoning_effort, json_schema."
        )

    def test_model_settings_fields_require_v15(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            TemplateConfig(
                version=TokenizerVersion.v13,
                model_settings_fields=frozenset({"reasoning_effort"}),
            )

        assert str(excinfo.value) == "Model settings fields are only available for tokenizer versions v15 and above"

    def test_none_model_settings_fields_resolves_automatically(self) -> None:
        v15_config = TemplateConfig(
            version=TokenizerVersion.v15,
            model_settings_fields=None,
            reasoning_effort_default="none",
            reasoning_effort_values=("none", "high"),
        )
        v13_config = TemplateConfig(version=TokenizerVersion.v13, model_settings_fields=None)

        assert v15_config.model_settings_fields == frozenset({"reasoning_effort"})
        assert v13_config.model_settings_fields == frozenset()

    def test_explicit_empty_model_settings_fields_rejected(self) -> None:
        with pytest.raises(ValueError) as v15_excinfo:
            TemplateConfig(
                version=TokenizerVersion.v15,
                model_settings_fields=frozenset(),
            )
        with pytest.raises(ValueError) as v13_excinfo:
            TemplateConfig(version=TokenizerVersion.v13, model_settings_fields=frozenset())

        assert str(v15_excinfo.value) == "Model settings fields must be None (automatic) or a non-empty set"
        assert str(v13_excinfo.value) == "Model settings fields are only available for tokenizer versions v15 and above"


class TestTokenVariables:
    @pytest.mark.parametrize(
        ("use_vars", "present", "absent"),
        [
            (True, ["bos_token", "eos_token"], ["{{- '<s>' }}", "{{- '</s>' }}"]),
            (False, ["'<s>'", "'</s>'"], ["bos_token", "eos_token"]),
        ],
    )
    def test_token_variable_content(self, use_vars: bool, present: list[str], absent: list[str]) -> None:
        config = TemplateConfig(version=TokenizerVersion.v7, use_special_token_variables=use_vars)
        template = build_chat_template(config)
        for expected in present:
            assert expected in template
        for unexpected in absent:
            assert unexpected not in template

    def test_use_special_token_variables_false_renders_correctly(self) -> None:
        config = TemplateConfig(
            version=TokenizerVersion.v15,
            use_special_token_variables=False,
            reasoning_effort_default="none",
            reasoning_effort_values=("none", "high"),
        )
        template = build_chat_template(config)
        request = build_user_assistant_request(user_content="Hello", assistant_content="Hi there")
        result = render_template(template, **build_render_args(request))
        assert "<s>" in result
        assert "</s>" in result

    def test_use_special_token_variables_default_is_false(self) -> None:
        config = TemplateConfig(version=TokenizerVersion.v7)
        assert config.use_special_token_variables is False


class TestMessageContentValidation:
    @pytest.mark.parametrize("content", [[], None], ids=["empty-list", "none"])
    @pytest.mark.parametrize("version", [TokenizerVersion.v3, TokenizerVersion.v7, TokenizerVersion.v15])
    def test_user_empty_content_renders_empty_turn(self, version: TokenizerVersion, content: list[Any] | None) -> None:
        template = build_test_template(TestConfig(version=version))
        if content is None:
            # UserMessage does not accept None content, so this variant renders
            # the raw OpenAI dict directly.
            messages: list[dict[str, Any]] = [{"role": "user", "content": None}]
        else:
            messages = build_render_args(build_user_content_request(content=content))["messages"]

        output = render_template(template, messages)
        assert "[INST]" in output
        assert "[/INST]" in output

    @pytest.mark.parametrize("version", [TokenizerVersion.v7, TokenizerVersion.v13, TokenizerVersion.v15])
    def test_assistant_empty_content_no_tool_calls_raises(self, version: TokenizerVersion) -> None:
        template = build_test_template(TestConfig(version=version))
        request = build_user_assistant_request(user_content="Hello", assistant_content="")

        with pytest.raises(
            ValueError,
            match="Assistant message must have a string or a list of chunks in content or a list of tool calls",
        ):
            render_template(template, **build_render_args(request))

    def test_v1_empty_assistant_content_raises(self) -> None:
        template = build_test_template(TestConfig(version=TokenizerVersion.v1))
        request = build_user_assistant_request(user_content="Hello", assistant_content=[])

        with pytest.raises(ValueError, match="Assistant message content must be non-empty"):
            render_template(template, **build_render_args(request))

    def test_v1_invalid_assistant_chunk_type_raises(self) -> None:
        # AssistantMessage only accepts text/think chunks, so the invalid chunk
        # type renders through the raw OpenAI dict.
        template = build_test_template(TestConfig(version=TokenizerVersion.v1))
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": [{"type": "image", "url": "http://example.com/img.png"}]},
        ]

        with pytest.raises(ValueError, match="Only text chunks are supported in assistant message contents"):
            render_template(template, messages)


class TestRenderContentCall:
    r"""Unit tests for `_render_content_call` helper."""

    def test_minimal_text_only_config(self) -> None:
        """Text-only config emits only content and context_name."""
        config = TemplateConfig(version=TokenizerVersion.v7)
        result = _render_content_call(
            config=config,
            content_expr="message['content']",
            context_name="user message content",
            supported_types_desc="text",
            support_thinking=False,
            support_images=False,
            support_audio=False,
        )
        assert result == "render_content(content=message['content'], context_name='user message content')"

    @pytest.mark.parametrize(
        ("config", "call_kwargs", "present", "absent"),
        [
            pytest.param(
                TemplateConfig(version=TokenizerVersion.v13, thinking_support=True),
                {
                    "content_expr": "message['content']",
                    "context_name": "assistant message contents",
                    "supported_types_desc": "text and thinking",
                    "support_thinking": True,
                    "support_images": False,
                    "support_audio": False,
                },
                [
                    "content=message['content']",
                    "context_name='assistant message contents'",
                    "supported_types_desc='text and thinking'",
                    "support_thinking=true",
                ],
                ["support_images", "support_audio"],
                id="thinking_assistant",
            ),
            pytest.param(
                TemplateConfig(version=TokenizerVersion.v7, image_support=True),
                {
                    "content_expr": "user_content",
                    "context_name": "user message content",
                    "supported_types_desc": "text, image and image_url",
                    "support_thinking": False,
                    "support_images": True,
                    "support_audio": False,
                },
                ["support_images=true", "supported_types_desc='text, image and image_url'"],
                ["support_thinking", "support_audio"],
                id="image_user",
            ),
            pytest.param(
                TemplateConfig(version=TokenizerVersion.v7, audio_support=True),
                {
                    "content_expr": "message['content']",
                    "context_name": "user message content",
                    "supported_types_desc": "text, input_audio and audio_url",
                    "support_thinking": False,
                    "support_images": False,
                    "support_audio": True,
                },
                ["support_audio=true", "supported_types_desc='text, input_audio and audio_url'"],
                ["support_thinking", "support_images"],
                id="audio_user",
            ),
        ],
    )
    def test_feature_config_emits_correct_args(
        self,
        config: TemplateConfig,
        call_kwargs: dict,
        present: list[str],
        absent: list[str],
    ) -> None:
        """Feature-specific config emits the expected args and omits absent ones."""
        result = _render_content_call(config=config, **call_kwargs)
        for substring in present:
            assert substring in result
        for substring in absent:
            assert substring not in result

    def test_exact_thinking_image_assistant(self) -> None:
        """Full exact-string check for thinking+image config at assistant site."""
        config = TemplateConfig(version=TokenizerVersion.v13, thinking_support=True, image_support=True)
        result = _render_content_call(
            config=config,
            content_expr="message['content']",
            context_name="assistant message contents",
            supported_types_desc="text and thinking",
            support_thinking=True,
            support_images=False,
            support_audio=False,
        )
        assert result == (
            "render_content("
            "content=message['content'], "
            "context_name='assistant message contents', "
            "supported_types_desc='text and thinking', "
            "support_thinking=true, "
            "support_images=false)"
        )

    def test_exact_spm_image_user(self) -> None:
        """Full exact-string check for SPM+image config at user site."""
        config = TemplateConfig(version=TokenizerVersion.v3, spm=True, image_support=True)
        result = _render_content_call(
            config=config,
            content_expr="user_content",
            context_name="user message content",
            supported_types_desc="text, image and image_url",
            support_thinking=False,
            support_images=True,
            support_audio=False,
            initial_prev_img="not added_sp",
        )
        assert result == (
            "render_content("
            "content=user_content, "
            "context_name='user message content', "
            "supported_types_desc='text, image and image_url', "
            "support_images=true, "
            "initial_prev_img=not added_sp)"
        )

    def test_tool_ban_thinking_not_in_desc(self) -> None:
        """Tool call site with thinking config must have support_thinking=false and no 'thinking' in desc."""
        config = TemplateConfig(
            version=TokenizerVersion.v15,
            thinking_support=True,
            reasoning_effort_default="none",
            reasoning_effort_values=("none", "high"),
        )
        result = _render_content_call(
            config=config,
            content_expr="message['content']",
            context_name="tool message contents",
            supported_types_desc="text",
            support_thinking=False,
            support_images=False,
            support_audio=False,
        )
        assert "support_thinking=false" in result
        # The supported_types_desc must not mention thinking
        desc_value = result.split("supported_types_desc='")[1].split("'")[0]
        assert "thinking" not in desc_value

    def test_arg_order_matches_macro_declaration(self) -> None:
        """Args follow macro-declared order: content, context_name, supported_types_desc, support_thinking, support_images."""  # noqa: E501
        config = TemplateConfig(version=TokenizerVersion.v13, thinking_support=True, image_support=True)
        result = _render_content_call(
            config=config,
            content_expr="message['content']",
            context_name="assistant message contents",
            supported_types_desc="text and thinking",
            support_thinking=True,
            support_images=False,
            support_audio=False,
        )
        idx_content = result.index("content=")
        idx_context = result.index("context_name=")
        idx_desc = result.index("supported_types_desc=")
        idx_thinking = result.index("support_thinking=")
        idx_images = result.index("support_images=")
        assert idx_content < idx_context < idx_desc < idx_thinking < idx_images

    def test_image_config_emits_support_images(self) -> None:
        """Image config emits support_images, no support_thinking or support_audio."""
        config = TemplateConfig(version=TokenizerVersion.v7, image_support=True)
        result = _render_content_call(
            config=config,
            content_expr="user_content",
            context_name="user message content",
            supported_types_desc="text, image and image_url",
            support_thinking=False,
            support_images=True,
            support_audio=False,
        )
        assert "support_images=true" in result
        assert "support_thinking" not in result
        assert "support_audio" not in result

    def test_spm_image_emits_initial_prev_img(self) -> None:
        """SPM+image config emits initial_prev_img."""
        config = TemplateConfig(version=TokenizerVersion.v3, spm=True, image_support=True)
        result = _render_content_call(
            config=config,
            content_expr="user_content",
            context_name="user message content",
            supported_types_desc="text, image and image_url",
            support_thinking=False,
            support_images=True,
            support_audio=False,
            initial_prev_img="not added_sp",
        )
        assert "initial_prev_img=not added_sp" in result

    def test_non_spm_does_not_emit_initial_prev_img(self) -> None:
        """Non-SPM image config does not emit initial_prev_img."""
        config = TemplateConfig(version=TokenizerVersion.v7, image_support=True)
        result = _render_content_call(
            config=config,
            content_expr="user_content",
            context_name="user message content",
            supported_types_desc="text, image and image_url",
            support_thinking=False,
            support_images=True,
            support_audio=False,
        )
        assert "initial_prev_img" not in result

    def test_audio_config_emits_support_audio(self) -> None:
        """Audio config emits support_audio and supported_types_desc, no image or thinking."""
        config = TemplateConfig(version=TokenizerVersion.v7, audio_support=True)
        result = _render_content_call(
            config=config,
            content_expr="message['content']",
            context_name="user message content",
            supported_types_desc="text, input_audio and audio_url",
            support_thinking=False,
            support_images=False,
            support_audio=True,
        )
        assert "support_audio=true" in result
        assert "supported_types_desc='text, input_audio and audio_url'" in result
        assert "support_thinking" not in result
        assert "support_images" not in result
