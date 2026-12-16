r"""Reusable helper functions for chat template tests.

This neutral module is imported by the unit lane
(`tests/unit/integrations/chat_templates/`), the CLI integration lane
(`tests/integration/chat_templates/`) and, via compatibility re-exports, by
the remaining plural-root parity and Transformers consumers. It intentionally
has no fixtures -- those live in the owning `conftest.py` files.

HuggingFace-specific helpers live in the parity-owned `hf_utils.py`.
"""

import json
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from jinja2 import BaseLoader, Template, nodes
from jinja2.ext import Extension
from jinja2.parser import Parser
from jinja2.sandbox import ImmutableSandboxedEnvironment
from PIL import Image

from mistral_common.integrations.chat_templates.template_generator import (
    MODEL_SETTINGS_FIELD_CHOICES,
    TemplateConfig,
    build_chat_template,
)
from mistral_common.protocol.instruct.messages import AssistantMessage, ReasoningFieldFormat
from mistral_common.protocol.instruct.request import ChatCompletionRequest, ReasoningEffort
from mistral_common.protocol.instruct.validator import ValidationMode
from mistral_common.tokens.tokenizers.audio import Audio
from mistral_common.tokens.tokenizers.base import MediaEncodingPolicy, TokenizerVersion
from mistral_common.tokens.tokenizers.instruct import InstructTokenizerBase
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.tokens.tokenizers.model_settings_builder import (
    JSONSchemaBuilder,
    ModelSettingsBuilder,
    ReasoningEffortEnumBuilder,
)
from tests.utils.chat_templates.configs import TestConfig
from tests.utils.special_tokens import get_special_tokens
from tests.utils.tokenized import decode_keep

# Golden template files live in the data/ tree (outside src/).
_GOLDEN_DIR = Path(__file__).parents[2] / "data" / "chat_templates"

SPM_WHITESPACE = "▁"

PARITY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}

PARITY_JSON_SCHEMA_NON_ASCII: dict[str, Any] = {
    "type": "object",
    "properties": {"clé": {"type": "string", "description": "L'<é> & Co's"}},
    "required": ["clé"],
}


def build_template_config(config: TestConfig) -> TemplateConfig:
    r"""Create a `TemplateConfig` from a test config."""
    model_settings_fields = config.model_settings_fields
    has_reasoning_effort = config.version.supports_model_settings and (
        model_settings_fields is None or "reasoning_effort" in model_settings_fields
    )
    return TemplateConfig(
        version=config.version,
        spm=config.spm,
        image_support=config.image,
        audio_support=config.audio,
        thinking_support=config.think,
        plain_thinking_support=config.plain_think,
        use_special_token_variables=True,
        model_settings_fields=model_settings_fields,
        reasoning_effort_values=("none", "high") if has_reasoning_effort else None,
        reasoning_effort_default="none" if has_reasoning_effort else None,
    )


def build_test_template(config: TestConfig) -> str:
    r"""Build the dynamic template for a test config.

    Equivalent to `generate_chat_template` with `use_special_token_variables=True`
    and the standard reasoning-effort options, shared with the parity tests that
    build the same template through `build_template_config` + `build_chat_template`.
    """
    return build_chat_template(build_template_config(config))


def load_golden_template(config: TemplateConfig) -> str:
    r"""Load the static golden template for a config."""
    parts = [config.version.value]
    if config.version.supports_model_settings:
        model_settings_fields = config.model_settings_fields
        assert model_settings_fields is not None
        settings_part = "_".join(
            "response_format" if field == "json_schema" else field
            for field in MODEL_SETTINGS_FIELD_CHOICES
            if field in model_settings_fields
        )
        parts.append(settings_part)
    if config.image_support and config.any_thinking_support:
        parts.append("image_think")
    elif config.image_support:
        parts.append("image")
    elif config.audio_support:
        parts.append("audio")
    elif config.any_thinking_support:
        parts.append("think")
    if config.spm:
        parts.append("spm")
    filename = "_".join(parts) + ".jinja"
    path = _GOLDEN_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Golden template not found: {path}")
    return path.read_text()


def build_render_args(
    request: ChatCompletionRequest, *, reasoning_field_format: ReasoningFieldFormat | None = None
) -> dict[str, Any]:
    r"""Convert a ChatCompletionRequest to render_template kwargs.

    Enriches tool messages with the `name` field resolved from the preceding
    assistant's `tool_calls`, which the v2 Jinja template requires but
    `ToolMessage.to_openai()` omits. `reasoning_field_format` selects how
    assistant ThinkChunks serialize: flat `reasoning`/`reasoning_content`
    fields (default) or inline `thinking` chunks.
    """
    openai = request.to_openai(reasoning_field_format=reasoning_field_format)
    messages = openai["messages"]

    # Build a mapping from tool_call_id -> function name so tool messages
    # can carry the `name` field expected by v2 templates.
    tool_call_names: dict[str, str] = {}
    for msg in messages:
        for tc in msg.get("tool_calls", []):
            tc_id = tc.get("id")
            fn_name = tc.get("function", {}).get("name")
            if tc_id and fn_name:
                tool_call_names[tc_id] = fn_name

    for msg in messages:
        if msg.get("role") == "tool" and "name" not in msg:
            tc_id = msg.get("tool_call_id")
            if tc_id and tc_id in tool_call_names:
                msg["name"] = tool_call_names[tc_id]

    kwargs: dict[str, Any] = {
        "messages": messages,
    }
    if "tools" in openai and openai["tools"]:
        kwargs["tools"] = openai["tools"]
    if (reasoning := openai.get("reasoning_effort")) is not None:
        kwargs["reasoning_effort"] = reasoning
    if (response_format := openai.get("response_format")) is not None:
        kwargs["response_format"] = response_format
    return kwargs


def _build_model_settings_builder(config: TestConfig) -> ModelSettingsBuilder | None:
    r"""Build the settings builders represented by a test configuration."""
    if not config.version.supports_model_settings:
        return None

    selected_fields = config.model_settings_fields
    if selected_fields is None:
        selected_fields = TemplateConfig(
            version=config.version,
            reasoning_effort_values=("none", "high"),
            reasoning_effort_default="none",
        ).model_settings_fields
        assert selected_fields is not None

    return ModelSettingsBuilder(
        reasoning_effort=(
            ReasoningEffortEnumBuilder(
                accepts_none=True,
                default=ReasoningEffort.none,
                values=[ReasoningEffort.none, ReasoningEffort.high],
            )
            if "reasoning_effort" in selected_fields
            else None
        ),
        json_schema=JSONSchemaBuilder() if "json_schema" in selected_fields else None,
    )


class GenerationBlock(Extension):
    r"""Parse HF Transformers' `{% generation %}` block as a scoped no-op, like its `AssistantTracker`."""

    tags = {"generation"}

    def parse(self, parser: Parser) -> nodes.Node:
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body, lineno=lineno)


def _raise_template_exception(msg: str) -> None:
    raise ValueError(msg)


def _tojson_filter(value: Any) -> str:
    return json.dumps(obj=value, ensure_ascii=False)


_JINJA_ENV = ImmutableSandboxedEnvironment(loader=BaseLoader(), extensions=[GenerationBlock])
_JINJA_ENV.globals["raise_exception"] = _raise_template_exception
_JINJA_ENV.filters["tojson"] = _tojson_filter


@lru_cache(maxsize=64)
def _compile_jinja_template(template: str) -> Template:
    r"""Compile and cache a Jinja2 template in the shared immutable sandbox."""
    return _JINJA_ENV.from_string(source=template)


def render_template(
    template: str,
    messages: list[Any],
    tools: list[Any] | None = None,
    reasoning_effort: str | None = None,
    response_format: dict[str, Any] | None = None,
) -> str:
    r"""Render a Jinja2 template with the given messages using a pure Jinja2 sandbox.

    This function tests template rendering independently of HuggingFace transformers.
    It uses ImmutableSandboxedEnvironment directly, while `encode_transformers`
    tests integration with the HuggingFace `render_jinja_template` function.
    Both should produce identical output for the same input.
    """
    jinja_template = _compile_jinja_template(template=template)

    render_kwargs: dict[str, Any] = {
        "messages": messages,
        "tools": tools,
        "bos_token": "<s>",
        "eos_token": "</s>",
    }

    # Only add reasoning_effort for v15+ templates that support it
    if reasoning_effort is not None:
        render_kwargs["reasoning_effort"] = reasoning_effort
    if response_format is not None:
        render_kwargs["response_format"] = response_format

    return jinja_template.render(**render_kwargs)


def encode_mistral_common(mistral_tokenizer: MistralTokenizer, chat_request: ChatCompletionRequest, spm: bool) -> str:
    r"""Encode a chat request using mistral-common tokenizer.

    Returns the text representation (not token IDs) for parity comparison
    with the Jinja template rendering. Token ID comparison is handled
    separately via `encode_hf_tokens`.
    """
    encoded = mistral_tokenizer.encode_chat_completion(
        request=chat_request,
        media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
    )
    mistral_encoded = decode_keep(mistral_tokenizer, encoded)
    # Collapse each image token sequence ([IMG]...[IMG_BREAK]...[IMG_END]) into a single [IMG].
    # Each sequence has exactly one [IMG_END], so replacing inner tokens and converting [IMG_END]
    # preserves one [IMG] per image (important for multi-image inputs).
    mistral_encoded = mistral_encoded.replace("[IMG]", "").replace("[IMG_BREAK]", "").replace("[IMG_END]", "[IMG]")
    # Remove audio tokens except one per audio
    mistral_encoded = mistral_encoded.replace("[AUDIO]", "").replace("[BEGIN_AUDIO]", "[AUDIO]")
    if spm:
        mistral_encoded = mistral_encoded.replace(SPM_WHITESPACE, " ").replace("<0x0A>", "\n")
    return mistral_encoded


def encode_mistral_common_assistant_tokens(
    mistral_tokenizer: MistralTokenizer, chat_request: ChatCompletionRequest
) -> list[int]:
    r"""Get the tokens mistral-common encodes for the assistant messages of a chat request.

    Args:
        mistral_tokenizer: The tokenizer encoding the request.
        chat_request: The chat completion request to encode.

    Returns:
        The concatenated tokens of each assistant message, in order.
    """
    instruct_request = mistral_tokenizer._instruct_request_normalizer.from_chat_completion_request(chat_request)
    instruct_tokenizer = mistral_tokenizer.instruct_tokenizer
    assert isinstance(instruct_tokenizer, InstructTokenizerBase)
    _, last_user_idx = instruct_tokenizer.find_first_last_user(instruct_request)
    tokens: list[int] = []
    for idx, message in enumerate(instruct_request.messages):
        if isinstance(message, AssistantMessage):
            tokens += instruct_tokenizer.encode_assistant_message(
                message=message, is_before_last_user_message=idx < last_user_idx
            )
    return tokens


def _create_dummy_image() -> Image.Image:
    r"""Create a simple dummy 2x2 red square image for testing."""
    return Image.new("RGB", (2, 2), color="red")


def _sin_wave(sampling_rate: int, duration: float, frequency: float = 440.0) -> np.ndarray:
    r"""Generate a sine wave numpy array."""
    num_samples = int(duration * sampling_rate)
    t = np.arange(num_samples, dtype=np.float64) / sampling_rate
    return np.sin(2.0 * np.pi * frequency * t).astype(np.float32)


def _sample_audio() -> Audio:
    r"""Create a sample `Audio` instance for testing."""
    sampling_rate = 44100
    original_array = _sin_wave(sampling_rate, 1)
    return Audio(
        audio_array=original_array,
        sampling_rate=sampling_rate,
        format="wav",
    )


DUMMY_IMAGE_URL = "https://upload.wikimedia.org/wikipedia/commons/7/78/Red_Square_%282x2_Pixel%29.png"
DUMMY_IMAGE = _create_dummy_image()
DUMMY_AUDIO_BASE64 = _sample_audio().to_base64("wav")


@lru_cache(maxsize=1)
def _load_base_tekken_fields() -> tuple[str, int, str]:
    r"""Load immutable base pattern, vocab size, and pre-serialized vocab JSON from `tekken_240911.json`."""
    with open(MistralTokenizer._data_path() / "tekken_240911.json", "r", encoding="utf-8") as f:
        base_data = json.load(f)
    return (
        str(base_data["config"]["pattern"]),
        int(base_data["config"]["default_vocab_size"]),
        json.dumps(obj=base_data["vocab"], ensure_ascii=False),
    )


def build_tekken_json(config: TestConfig, output_dir: Path) -> Path:
    r"""Build a tekken.json file for the given test config.

    Constructs a complete Tekken tokenizer JSON file by combining the base
    vocabulary from the shipped tokenizer with version-specific special tokens
    and optional image/audio/model_settings configuration. The file is written
    to `output_dir / "tekken.json"` and can be loaded by
    `MistralTokenizer.from_file`.

    Args:
        config: Test configuration specifying version and feature flags.
        output_dir: Directory to write the JSON file into.

    Returns:
        Path to the written tekken.json file.
    """
    pattern, default_vocab_size, vocab_json = _load_base_tekken_fields()

    special_tokens = get_special_tokens(
        tokenizer_version=config.version, add_audio=config.audio, add_think=config.think
    )

    tekken_metadata: dict[str, Any] = {
        "config": {
            "pattern": pattern,
            "default_vocab_size": default_vocab_size,
            "default_num_special_tokens": 100,
            "version": config.version.value,
        },
        "special_tokens": special_tokens,
    }

    if config.image:
        tekken_metadata["image"] = {
            "image_patch_size": 2,
            "max_image_size": 10,
            "spatial_merge_size": 1,
        }

    if config.audio:
        tekken_metadata["audio"] = {
            "sampling_rate": 24_000,
            "frame_rate": 12.5,
            "audio_encoding_config": {
                "num_mel_bins": 128,
                "window_size": 400,
                "hop_length": 160,
            },
        }

    model_settings_builder = _build_model_settings_builder(config=config)
    if model_settings_builder is not None:
        tekken_metadata["model_settings_builder"] = model_settings_builder.model_dump(mode="json")

    # Splice the cached vocab JSON directly to avoid re-serializing the 131k-entry vocab on every call.
    metadata_json = json.dumps(obj=tekken_metadata, ensure_ascii=False)
    tekken_path = output_dir / "tekken.json"
    with open(tekken_path, "w", encoding="utf-8") as f:
        f.write(metadata_json[:-1])
        f.write(', "vocab": ')
        f.write(vocab_json)
        f.write("}")

    return tekken_path


def build_spm_path(config: TestConfig, output_dir: Path) -> Path:
    r"""Copy the SPM model file with the correct version suffix.

    The SPM tokenizer version is determined by the filename suffix (e.g.,
    `.model.v3` for v3). Image support is indicated by an `m1` suffix
    (e.g., `.model.v3m1`). The shipped v7m1 model file is copied with the
    appropriate suffix for the requested config.

    Args:
        config: Test configuration specifying version and image flag.
        output_dir: Directory to copy the file into.

    Returns:
        Path to the copied model file.
    """
    source = MistralTokenizer._data_path() / "mistral_instruct_tokenizer_241114.model.v7m1"
    suffix = f".model.{config.version.value}"
    if config.image:
        suffix += "m1"
    dest = output_dir / f"tokenizer{suffix}"
    shutil.copy2(source, dest)
    return dest


def _get_mistral_tekkenizer(config: TestConfig, output_dir: Path, validation_mode: ValidationMode) -> MistralTokenizer:
    r"""Build a `MistralTokenizer` with Tekken backend via `from_file`.

    Writes a tekken.json with the desired version and features via
    `build_tekken_json`, then loads it through the production
    `MistralTokenizer.from_file` path.

    Args:
        config: Test configuration specifying version, image, audio, think.
        output_dir: Directory to write the temporary tekken.json file.
        validation_mode: Validation mode (test or finetuning).

    Returns:
        A configured `MistralTokenizer` instance.
    """
    tekken_path = build_tekken_json(config=config, output_dir=output_dir)
    return MistralTokenizer.from_file(str(tekken_path), mode=validation_mode)


def _get_mistral_sentencepiece(
    config: TestConfig, output_dir: Path, validation_mode: ValidationMode
) -> MistralTokenizer:
    r"""Build a `MistralTokenizer` with SentencePiece backend via `from_file`.

    Copies the shipped SPM model with the correct version suffix via
    `build_spm_path`, then loads it through the production
    `MistralTokenizer.from_file` path.

    Args:
        config: Test configuration specifying version and image flag.
        output_dir: Directory to copy the SPM model file into.
        validation_mode: Validation mode (test or finetuning).

    Returns:
        A configured `MistralTokenizer` instance.
    """
    spm_path = build_spm_path(config=config, output_dir=output_dir)
    return MistralTokenizer.from_file(str(spm_path), mode=validation_mode)


def get_mistral_tokenizer(
    spm: bool,
    tokenizer_version: TokenizerVersion,
    validation_mode: ValidationMode,
    image: bool,
    audio: bool,
    think: bool,
    output_dir: Path,
) -> MistralTokenizer:
    r"""Get a `MistralTokenizer` instance for testing.

    Args:
        spm: Whether to use SentencePiece backend instead of Tekken.
        tokenizer_version: Version of the tokenizer to build.
        validation_mode: Validation mode (test or finetuning).
        image: Whether to attach an image encoder.
        audio: Whether to attach an audio encoder (Tekken only).
        think: Whether to enable thinking special tokens (Tekken only).
        output_dir: Temporary directory for tokenizer files.

    Returns:
        A configured `MistralTokenizer` instance.
    """
    config = TestConfig(
        version=tokenizer_version,
        spm=spm,
        image=image,
        audio=audio,
        think=think,
        plain_think=False,
    )
    if spm:
        return _get_mistral_sentencepiece(config, output_dir, validation_mode)

    return _get_mistral_tekkenizer(config, output_dir, validation_mode)
