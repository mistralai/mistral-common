from dataclasses import dataclass

from mistral_common.protocol.instruct.request import ReasoningEffort
from mistral_common.tokens.tokenizers.base import (
    PLAIN_BEGIN_THINK,
    PLAIN_END_THINK,
    SpecialTokens,
    TokenizerVersion,
)

# Generated templates join text with Jinja `~`, never `+`: stock Jinja's `tojson` and `safe` return Markup,
# and `+` with a Markup operand HTML-escapes the other one.

# Module-level constants derived from SpecialTokens enum
_BOS = SpecialTokens.bos.value
_EOS = SpecialTokens.eos.value
_BEGIN_INST = SpecialTokens.begin_inst.value
_END_INST = SpecialTokens.end_inst.value
_BEGIN_TOOLS = SpecialTokens.begin_tools.value
_END_TOOLS = SpecialTokens.end_tools.value
_BEGIN_TOOL_RESULTS = SpecialTokens.begin_tool_results.value
_END_TOOL_RESULTS = SpecialTokens.end_tool_results.value
_TOOL_CALLS = SpecialTokens.tool_calls.value
_IMG = SpecialTokens.img.value
_AUDIO = SpecialTokens.audio.value
_BEGIN_SYSTEM = SpecialTokens.begin_system.value
_END_SYSTEM = SpecialTokens.end_system.value
_BEGIN_TOOL_CONTENT = SpecialTokens.begin_tool_content.value
_ARGS = SpecialTokens.args.value
_CALL_ID = SpecialTokens.call_id.value
_BEGIN_THINK = SpecialTokens.begin_think.value
_END_THINK = SpecialTokens.end_think.value
_BEGIN_MODEL_SETTINGS = SpecialTokens.begin_model_settings.value
_END_MODEL_SETTINGS = SpecialTokens.end_model_settings.value

# HF Transformers' `{% generation %}` block marks the assistant tokens for `return_assistant_tokens_mask`.
# The `-` on both sides keeps the rendered text identical to a template without the block.
_GENERATION_START = "        {%- generation -%}"
_GENERATION_END = "        {%- endgeneration -%}"

_REASONING_EFFORT_VALUES = tuple(str(effort) for effort in ReasoningEffort)

MODEL_SETTINGS_FIELD_CHOICES: tuple[str, ...] = ("reasoning_effort", "json_schema")
# Jinja lines that append each field's `"name": value` JSON fragment to `model_settings_parts`.
_MODEL_SETTINGS_FRAGMENTS: dict[str, list[str]] = {
    "json_schema": [
        "{%- if json_schema is not none %}",
        "    {%- set model_settings_parts = model_settings_parts + ['\"json_schema\": ' ~ (json_schema|tojson)] %}",
        "{%- endif %}",
    ],
    "reasoning_effort": [
        "{%- set model_settings_parts = model_settings_parts + "
        "['\"reasoning_effort\": \"' ~ reasoning_effort ~ '\"'] %}",
    ],
}


@dataclass
class TemplateConfig:
    r"""Configuration for generating a chat template.

    This class encapsulates all the configuration options required to generate
    a Jinja2 chat template that formats conversation messages for Mistral models.
    The template handles message roles, special tokens, tool calls, and multimodal content.

    Attributes:
        version: The tokenizer version (e.g., v1, v2, v3, v7, v11, v13, v15). Determines
            special token formatting, tool call syntax, and available features.
        spm: Whether to use SentencePiece tokenizer formatting. When `True`, adds spaces
            after special tokens. Not supported for versions v11+ or with audio.
        image_support: Whether to enable image chunk processing in user messages.
            Adds [IMG] token support. Requires version v3+. Mutually exclusive with audio.
        audio_support: Whether to enable audio chunk processing in user messages.
            Adds [AUDIO] token support. Requires version v7+. Mutually exclusive with image.
        thinking_support: Whether to enable thinking chunks in system and assistant messages.
            Adds [THINK]/[/THINK] token support. Requires version v13+.
        plain_thinking_support: Whether to enable plain text thinking chunks using
            `<think>`/`</think>` tags instead of special tokens. Only available for v11.
            Mutually exclusive with `thinking_support`.
        use_special_token_variables: Whether to emit BOS/EOS as Jinja variable references
            (`bos_token`/`eos_token`) or as literal string values (`'<s>'`/`'</s>'`).
            When `True`, the template expects `bos_token` and `eos_token`
            to be passed as render kwargs.
        model_settings_fields: Model settings fields to render. `None` selects the
            automatic fields for the tokenizer version (`reasoning_effort` for v15 and
            above, none below). An explicit set must be non-empty, requires v15 or above,
            and may only contain values from `MODEL_SETTINGS_FIELD_CHOICES`.
        reasoning_effort_values: Reasoning effort values exposed on requests. Required when the
            `reasoning_effort` model settings field is enabled.
        reasoning_effort_default: Exposed reasoning effort rendered when the request
            leaves the effort unset. Required when the `reasoning_effort` model
            settings field is enabled, and must be one of `reasoning_effort_values`.
        use_generation_blocks: Whether to wrap each assistant turn in a `{% generation %}`
            block, which HF Transformers uses for `return_assistant_tokens_mask`. The rendered
            text is the same either way. Set to `False` for Jinja engines that do not parse the tag.

    Raises:
        ValueError: If the configuration is invalid (e.g., conflicting options like
            spm with v11+, image and audio together, or version requirements not met).

    Examples:
        >>> config = TemplateConfig(version=TokenizerVersion.v3, image_support=True)
        >>> config.image_support
        True
        >>> config.version == TokenizerVersion.v3
        True
    """

    version: TokenizerVersion
    spm: bool = False
    image_support: bool = False
    audio_support: bool = False
    thinking_support: bool = False
    plain_thinking_support: bool = False
    use_special_token_variables: bool = False
    model_settings_fields: frozenset[str] | None = None
    reasoning_effort_values: tuple[str, ...] | None = None
    reasoning_effort_default: str | None = None
    use_generation_blocks: bool = True

    def __post_init__(self) -> None:
        explicit_model_settings_fields = self.model_settings_fields is not None
        if self.model_settings_fields is None:
            self.model_settings_fields = (
                frozenset({"reasoning_effort"}) if self.version.supports_model_settings else frozenset()
            )

        unknown_model_settings_fields = self.model_settings_fields - set(MODEL_SETTINGS_FIELD_CHOICES)
        if unknown_model_settings_fields:
            unknown_names = ", ".join(sorted(unknown_model_settings_fields))
            allowed_names = ", ".join(MODEL_SETTINGS_FIELD_CHOICES)
            raise ValueError(f"Unknown model settings fields: {unknown_names}. Allowed fields are: {allowed_names}.")
        if explicit_model_settings_fields and not self.version.supports_model_settings:
            raise ValueError("Model settings fields are only available for tokenizer versions v15 and above")
        if explicit_model_settings_fields and not self.model_settings_fields:
            raise ValueError("Model settings fields must be None (automatic) or a non-empty set")

        if self.plain_thinking_support and self.thinking_support:
            raise ValueError("Plain thinking support and thinking support are mutually exclusive")
        if self.spm and (self.version >= TokenizerVersion.v11 or self.audio_support):
            raise ValueError("SPM tokenizer is not supported for tokenizer versions v11 and above or audio")
        if self.image_support and self.audio_support:
            raise ValueError("Image and audio support are mutually exclusive")
        if self.image_support and self.version < TokenizerVersion.v3:
            raise ValueError("Image support is only available for tokenizer versions v3 and above")
        if self.audio_support and self.version < TokenizerVersion.v7:
            raise ValueError("Audio support is only available for tokenizer versions v7 and above")
        if self.thinking_support and self.version < TokenizerVersion.v13:
            raise ValueError("Thinking support is only available for tokenizer versions v13 and above")
        if self.audio_support and self.thinking_support:
            raise ValueError("Audio and thinking support are mutually exclusive")
        if self.plain_thinking_support and self.version != TokenizerVersion.v11:
            raise ValueError("Plain thinking support is only available for tokenizer version v11")
        if self.audio_support and self.plain_thinking_support:
            raise ValueError("Audio and plain thinking support are mutually exclusive")

        has_reasoning_effort = "reasoning_effort" in self.model_settings_fields
        if has_reasoning_effort and self.reasoning_effort_values is None:
            raise ValueError(
                "Reasoning effort values are required when the reasoning_effort model settings field is enabled"
            )
        if self.reasoning_effort_values is not None:
            if not self.reasoning_effort_values:
                raise ValueError("Reasoning effort values must be a non-empty tuple")
            if len(set(self.reasoning_effort_values)) != len(self.reasoning_effort_values):
                raise ValueError("Reasoning effort values must not contain duplicates")
            unknown_values = set(self.reasoning_effort_values) - set(_REASONING_EFFORT_VALUES)
            if unknown_values:
                unknown_names = ", ".join(sorted(unknown_values))
                allowed_names = ", ".join(f'"{value}"' for value in _REASONING_EFFORT_VALUES)
                raise ValueError(
                    f"Unknown reasoning effort values: {unknown_names}. Allowed values are: {allowed_names}."
                )
            if not has_reasoning_effort:
                raise ValueError("Reasoning effort values require the reasoning_effort model settings field")
        if self.reasoning_effort_default is not None:
            if not has_reasoning_effort:
                raise ValueError("Reasoning effort default requires the reasoning_effort model settings field")
            assert self.reasoning_effort_values is not None
            if self.reasoning_effort_default not in self.reasoning_effort_values:
                allowed = ", ".join(f'"{value}"' for value in self.reasoning_effort_values)
                raise ValueError(f"Reasoning effort default must be one of the exposed values: {allowed}")
        if has_reasoning_effort and self.reasoning_effort_default is None:
            raise ValueError(
                "Reasoning effort default is required when the reasoning_effort model settings field is enabled"
            )

    @property
    def bos_expr(self) -> str:
        r"""Jinja expression for the BOS token."""
        if self.use_special_token_variables:
            return "bos_token"
        return f"'{_BOS}'"

    @property
    def eos_expr(self) -> str:
        r"""Jinja expression for the EOS token."""
        if self.use_special_token_variables:
            return "eos_token"
        return f"'{_EOS}'"

    @property
    def any_thinking_support(self) -> bool:
        r"""Whether any form of thinking support is enabled."""
        return self.thinking_support or self.plain_thinking_support


def _join_types_desc(parts: list[str]) -> str:
    r"""Join type names into a human-readable description string.

    Args:
        parts: List of type names (e.g. ["text", "thinking", "image"]).

    Returns:
        Formatted string like "text", "text and thinking", or "text, thinking and image".
    """
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _render_content_call(
    config: TemplateConfig,
    content_expr: str,
    context_name: str,
    *,
    supported_types_desc: str,
    support_thinking: bool,
    support_images: bool,
    support_audio: bool,
    initial_prev_img: str = "false",
) -> str:
    r"""Build a `render_content(...)` Jinja call string with all args emitted explicitly.

    Every argument that the `render_content` macro declares for `config` is included
    as a keyword argument in macro-declared order, so no call site relies on Jinja
    implicit `undefined`. Arguments for features absent from `config` are omitted
    because the macro does not declare them.

    Args:
        config: Template configuration controlling which macro parameters exist.
        content_expr: Raw Jinja expression for the `content` argument
            (e.g. `message['content']`).
        context_name: Human-readable name for the calling context
            (used in macro error messages).
        supported_types_desc: Description of supported chunk types for error messages.
            Only emitted when the macro declares this parameter
            (i.e. when `config` has any extra-type support enabled).
        support_thinking: Whether thinking chunks are allowed at this call site.
            Only emitted when `config.any_thinking_support` is `True`.
        support_images: Whether image/`image_url` chunks are allowed at this call site.
            Only emitted when `config.image_support` is `True`.
        support_audio: Whether audio/`audio_url` chunks are allowed at this call site.
            Only emitted when `config.audio_support` is `True`.
        initial_prev_img: Initial value for SPM prev-image tracking namespace.
            Only emitted when the config has SPM image support (`spm and image_support`).

    Returns:
        A Jinja call string of the form `render_content(<args>)` with all
        macro-declared arguments emitted as keyword arguments in declaration order.
        No surrounding `{{- -}}` tags are included.

    Examples:
        >>> from mistral_common.tokens.tokenizers.base import TokenizerVersion
        >>> config = TemplateConfig(version=TokenizerVersion.v7)
        >>> _render_content_call(
        ...     config=config,
        ...     content_expr="message['content']",
        ...     context_name="user message content",
        ...     supported_types_desc="text",
        ...     support_thinking=False,
        ...     support_images=False,
        ...     support_audio=False,
        ... )
        "render_content(content=message['content'], context_name='user message content')"
    """
    args = [f"content={content_expr}", f"context_name='{context_name}'"]

    # IMPORTANT: argument emission order below must stay in sync with the
    # `render_content` macro parameter build order in `_generate_macros`
    # (the `params` list starting with ["content", "context_name"]).
    # Any reorder here must be mirrored there, and vice-versa.
    if config.any_thinking_support or config.image_support or config.audio_support:
        args.append(f"supported_types_desc='{supported_types_desc}'")

    if config.any_thinking_support:
        args.append(f"support_thinking={'true' if support_thinking else 'false'}")

    if config.image_support:
        args.append(f"support_images={'true' if support_images else 'false'}")

    if config.audio_support:
        args.append(f"support_audio={'true' if support_audio else 'false'}")

    if config.spm and config.image_support:
        args.append(f"initial_prev_img={initial_prev_img}")

    return "render_content(" + ", ".join(args) + ")"


def _generate_header(config: TemplateConfig) -> str:
    r"""Generate template header with default system message.

    Args:
        config: Template configuration.

    Returns:
        Jinja2 header block with default system message variable.
    """
    return (
        """{#- Default system message if no system prompt is passed. #}
{%- set default_system_message = '' %}

{#- Begin of sequence token. #}
{{- """
        + config.bos_expr
        + """ }}
"""
    )


def _generate_system_prompt_handling(config: TemplateConfig) -> str:
    r"""Generate system prompt handling section.

    For pre-v7: Extract ALL system messages from anywhere in the conversation,
    merge their text content with `"\\n\\n"`, and filter them out of `loop_messages`.

    For v7+: Keep system messages in `loop_messages` so they are handled individually
    in the message processing loop. Only emit default system prompt if no system
    message is at position 0.

    An empty conversation, or a single message that is not a user or system message, is
    rejected for every version. The OpenAI `developer` role is read as `system`, as
    `ChatCompletionRequest.from_openai` does; the aggregation maps it, so the checks before
    it accept both roles.

    Args:
        config: The template configuration.

    Returns:
        The system prompt handling section of the chat template.
    """
    lines = [
        "",
        "{#- Reject an empty conversation. #}",
        "{%- if messages | length == 0 %}",
        "    {{- raise_exception('Conversation must have at least one message') }}",
        "{%- endif %}",
        "",
        "{#- A single message must be a user or system message. #}",
        "{%- if messages | length == 1 and messages[0]['role'] not in ['user', 'system', 'developer'] %}",
        "    {{- raise_exception('Conversation must start with a user message or system message') }}",
        "{%- endif %}",
        "",
        "{#- Handle system prompt if it exists. #}",
    ]

    if config.version >= TokenizerVersion.v7:
        lines.extend(_generate_system_prompt_handling_v7_plus(config))
    else:
        lines.extend(_generate_system_prompt_handling_pre_v7(config))

    return "\n".join(lines)


def _generate_system_prompt_handling_pre_v7(config: TemplateConfig) -> list[str]:
    r"""Generate pre-v7 system prompt handling that extracts all system messages.

    Loops through all messages to collect system content, reading `developer` as
    `system`, since the aggregation maps it only later. System messages stay
    in `loop_messages` so that, as in the mistral-common normalizer, they split
    the surrounding user messages; the aggregation then drops them. A system
    message after an `assistant` or `tool` message is rejected, as in
    `_validate_message_order`.

    Args:
        config: The template configuration.

    Returns:
        Lines of Jinja2 template code for pre-v7 system prompt handling.
    """
    lines = [
        "{#- Extract all system messages and merge into system prompt. #}",
        "{%- set ns_sys = namespace(system_parts=[], text_parts=[], previous_role='') %}",
        "{%- for message in messages %}",
        "    {%- if message['role'] in ['system', 'developer'] %}",
        "        {%- if ns_sys.previous_role in ['assistant', 'tool'] %}",
        "            {{- raise_exception('Unexpected role \\'system\\' after role \\'' ~ ns_sys.previous_role ~ '\\'') }}",  # noqa: E501
        "        {%- endif %}",
        "        {%- if message['content'] is string %}",
        "            {%- set ns_sys.system_parts = ns_sys.system_parts + ([message['content']] if message['content'] else []) %}",  # noqa: E501
        "        {%- elif message['content'] %}",
        "            {%- set ns_sys.text_parts = [] %}",
        "            {%- for block in message['content'] %}",
        "                {%- if block['type'] != 'text' %}",
        "                    {{- raise_exception('Only text chunks are supported in system message content.') }}",
        "                {%- endif %}",
        "                {%- set ns_sys.text_parts = ns_sys.text_parts + ([block['text']] if block['text'] else []) %}",  # noqa: E501
        "            {%- endfor %}",
        "            {#- Join the non-empty text chunks. #}",
        "            {%- set ns_sys.system_parts = ns_sys.system_parts + [ns_sys.text_parts | join('\\n\\n')] %}",
        "        {%- endif %}",
        "    {%- endif %}",
        "    {%- set ns_sys.previous_role = message['role'] %}",
        "{%- endfor %}",
        "{%- if ns_sys.system_parts | length > 0 %}",
        "    {%- set system_message = ns_sys.system_parts | join('\\n\\n') %}",
        "{%- else %}",
        "    {%- set system_message = default_system_message %}",
        "{%- endif %}",
        "{%- set loop_messages = messages %}",
    ]
    return lines


def _generate_system_prompt_handling_v7_plus(config: TemplateConfig) -> list[str]:
    r"""Generate v7+ system prompt handling.

    For v7+, system messages stay in `loop_messages` and are handled by the
    aggregation pre-pass (which coalesces their `TextChunks`) and the message
    processing loop (which emits `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`).

    Sets `loop_messages = messages` (no filtering needed since system messages
    are kept in place) and emits the default system prompt if the first message
    is not a system or developer message.

    Args:
        config: The template configuration.

    Returns:
        Lines of Jinja2 template code for v7+ system prompt handling.
    """
    begin_system = _BEGIN_SYSTEM + " " if config.spm else _BEGIN_SYSTEM
    lines = [
        "{%- set loop_messages = messages %}",
        "{%- if messages[0]['role'] not in ['system', 'developer'] and default_system_message != '' %}",
        "    {{- '" + begin_system + "' ~ default_system_message ~ '" + _END_SYSTEM + "' }}",
        "{%- endif %}",
    ]

    if config.audio_support and config.version < TokenizerVersion.v13:
        lines.extend(
            [
                "{#- Look for a system message anywhere in the conversation, as the tokenizer does. #}",
                "{%- set ns_sp = namespace(has_sp=default_system_message != '') %}",
                "{%- for message in messages %}",
                "    {%- if message['role'] in ['system', 'developer'] %}",
                "        {%- set ns_sp.has_sp = true %}",
                "    {%- endif %}",
                "{%- endfor %}",
                "{%- set has_sp = ns_sp.has_sp %}",
            ]
        )

    return lines


def _generate_available_tools_definition(config: TemplateConfig) -> str:
    r"""Generate available tools and selected model settings definitions.

    Builds an `available_tools` string variable that contains
    `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]` (if tools are provided).
    When the configuration selects model settings fields, builds a
    `model_settings` variable containing `[MODEL_SETTINGS]...[/MODEL_SETTINGS]`
    only when a selected field resolves to a value. Both variables are emitted
    later in the message loop at the appropriate user message position.

    Args:
        config: The template configuration.

    Returns:
        The tools and settings definition section of the chat template.
    """
    if config.version.supports_model_settings:
        comment = "{#- Tools and model settings definition #}"
    else:
        comment = "{#- Tools definition #}"

    lines = [
        "",
        "",
        comment,
        "{%- set available_tools = '' %}",
        "{%- set has_tools = false %}",
    ]

    if config.version >= TokenizerVersion.v2:
        lines.append("{%- if tools is defined and tools is not none and tools|length > 0 %}")
        lines.append("    {%- set has_tools = true %}")
        # Render tools: drop `strict` and unknown keys, default a null or missing
        # `description`/`parameters`, and use the `Tool` field order.
        lines.extend(
            [
                "    {%- set ns_t = namespace(tools=[]) %}",
                "    {%- for tool in tools %}",
                "        {%- set tool_function = tool['function'] %}",
                "        {%- set description = "
                "tool_function['description'] if 'description' in tool_function else none %}",
                "        {%- set parameters = "
                "tool_function['parameters'] if 'parameters' in tool_function else none %}",
                "        {%- set ns_t.tools = ns_t.tools + [{'type': tool['type'] if 'type' in tool else 'function', "
                "'function': {'name': tool_function['name'], "
                "'description': description if description is not none else '', "
                "'parameters': parameters if parameters is not none else {}}}] %}",
                "    {%- endfor %}",
            ]
        )
        if config.spm:
            lines.append(
                "    {%- set available_tools = '" + _BEGIN_TOOLS + " ' ~ (ns_t.tools| tojson) ~ '" + _END_TOOLS + "' %}"
            )
        else:
            lines.append(
                "    {%- set available_tools = '" + _BEGIN_TOOLS + "' ~ (ns_t.tools| tojson) ~ '" + _END_TOOLS + "' %}"
            )
        lines.append("{%- endif %}")

    assert config.model_settings_fields is not None
    has_reasoning_effort = "reasoning_effort" in config.model_settings_fields
    has_json_schema = "json_schema" in config.model_settings_fields

    if has_json_schema:
        lines.extend(
            [
                "{%- set json_schema = none %}",
                "{%- if response_format is defined and response_format is not none %}",
                "    {%- set response_format_type = "
                "response_format['type'] if 'type' in response_format else 'text' %}",
                "    {%- set response_json_schema = "
                "response_format['json_schema'] if 'json_schema' in response_format else none %}",
                "    {%- if response_format_type not in ['text', 'json_object', 'json_schema'] %}",
                "        {{- raise_exception('Response format type must be one of text, json_object or json_schema, "
                "got ' ~ response_format_type ~ '.') }}",
                "    {%- elif response_format_type == 'json_schema' %}",
                "        {%- if response_json_schema is none or "
                "('schema' not in response_json_schema or response_json_schema['schema'] is none) %}",
                "            {{- raise_exception('Response format `json_schema` must define the schema') }}",
                "        {%- else %}",
                "            {%- set json_schema = response_json_schema['schema'] %}",
                "        {%- endif %}",
                "    {%- elif response_format_type == 'json_object' %}",
                "        {%- set json_schema = {'anyOf': [{'type': 'object'}, {'type': 'array'}]} %}",
                "    {%- endif %}",
                "{%- endif %}",
            ]
        )

    if has_reasoning_effort:
        assert config.reasoning_effort_default is not None
        assert config.reasoning_effort_values is not None
        exposed_values = config.reasoning_effort_values
        allowed_literal = "[" + ", ".join(f"'{value}'" for value in exposed_values) + "]"
        if len(exposed_values) == 2:
            allowed = f'either "{exposed_values[0]}" or "{exposed_values[1]}"'
        else:
            allowed = "one of " + ", ".join(f'"{value}"' for value in exposed_values)
        lines.extend(
            [
                "{%- if reasoning_effort is not defined or reasoning_effort is none %}",
                f"    {{%- set reasoning_effort = '{config.reasoning_effort_default}' %}}",
                "{%- endif %}",
                "{%- if reasoning_effort not in " + allowed_literal + " %}",
                "    {{- raise_exception('reasoning_effort must be " + allowed + "') }}",
                "{%- endif %}",
            ]
        )

    if config.model_settings_fields:
        lines.append("{%- set model_settings_parts = [] %}")
        # Top-level setting names are sorted alphabetically.
        for field in sorted(config.model_settings_fields):
            lines.extend(_MODEL_SETTINGS_FRAGMENTS[field])
        lines.extend(
            [
                "{%- set model_settings = '' %}",
                "{%- if model_settings_parts %}",
                "    {%- set model_settings = '"
                + _BEGIN_MODEL_SETTINGS
                + "{' ~ model_settings_parts|join(', ') ~ '}"
                + _END_MODEL_SETTINGS
                + "' %}",
                "{%- endif %}",
            ]
        )

    return "\n".join(lines)


def _generate_macros(config: TemplateConfig) -> str:
    r"""Generate Jinja2 macro definitions for the chat template.

    Defines a unified `render_content` macro that handles content rendering
    for all message roles. The macro accepts content as either a plain string
    or a list of blocks, iterating blocks and dispatching by type based on
    boolean flags.

    Only the branches relevant to the current template config are emitted.
    For configs with SPM image tracking (`uses_spm_prev_img_tracking`), an
    `initial_prev_img` parameter enables inter-block spacing logic.

    Args:
        config: The template configuration.

    Returns:
        The macro definitions section of the chat template. Returns empty
        string only for v1 templates.
    """
    if config.version == TokenizerVersion.v1:
        return ""

    has_extra_types = config.any_thinking_support or config.image_support or config.audio_support

    # --- Build parameter list ---
    params = ["content", "context_name"]
    if has_extra_types:
        params.append("supported_types_desc")
    if config.any_thinking_support:
        params.append("support_thinking")
    if config.image_support:
        params.append("support_images")
    if config.audio_support:
        params.append("support_audio")
    if config.spm and config.image_support:
        params.append("initial_prev_img")

    lines = [
        "",
        "{#- Macros #}",
        "{%- macro render_content(" + ", ".join(params) + ") -%}",
        "    {%- if content is string -%}",
        "        {{- content -}}",
        "    {%- elif content -%}",
    ]

    # Image-first reordering for callers that support images (user and v15+ tool).
    if config.image_support:
        lines.extend(
            [
                "        {%- set _ns_img = namespace(blocks=content, img=none, texts=[], valid=true) -%}",
                "        {%- if support_images -%}",
                "            {#- When content has one trailing image preceded only by text blocks, put image first. #}",
                "            {%- for block in content -%}",
                "                {%- if block['type'] == 'text' -%}",
                "                    {%- if block['text'] -%}",
                "                        {%- if _ns_img.img is not none -%}",
                "                            {%- set _ns_img.valid = false -%}",
                "                        {%- else -%}",
                "                            {%- set _ns_img.texts = _ns_img.texts + [block] -%}",
                "                        {%- endif -%}",
                "                    {%- endif -%}",
                "                {%- elif block['type'] in ['image', 'image_url'] and _ns_img.img is none -%}",
                "                    {%- set _ns_img.img = block -%}",
                "                {%- else -%}",
                "                    {%- set _ns_img.valid = false -%}",
                "                {%- endif -%}",
                "            {%- endfor -%}",
                "            {%- if _ns_img.valid and _ns_img.img is not none and _ns_img.texts | length > 0 -%}",
                "                {%- set _ns_img.blocks = [_ns_img.img] + _ns_img.texts -%}",
                "            {%- endif -%}",
                "        {%- endif -%}",
            ]
        )

    # SPM prev_img tracking: create local namespace
    if config.spm and config.image_support:
        lines.append("        {%- set _ns = namespace(prev_img=initial_prev_img) -%}")

    loop_target = "_ns_img.blocks" if config.image_support else "content"
    lines.append(f"        {{%- for block in {loop_target} -%}}")

    # SPM prev_img: add space before text if previous block was image
    if config.spm and config.image_support:
        lines.append("            {%- if _ns.prev_img and block['type'] == 'text' -%}")
        lines.append("                {{- ' ' -}}")
        lines.append("            {%- endif -%}")

    lines.extend(
        [
            "            {%- if block['type'] == 'text' -%}",
            "                {{- block['text'] -}}",
        ]
    )

    # SPM prev_img: reset after text block
    if config.spm and config.image_support:
        lines.append("                {%- set _ns.prev_img = false -%}")

    # Thinking branch
    if config.any_thinking_support:
        begin_tag = PLAIN_BEGIN_THINK if config.plain_thinking_support else _BEGIN_THINK
        end_tag = PLAIN_END_THINK if config.plain_thinking_support else _END_THINK
        lines.extend(
            [
                "            {%- elif support_thinking and block['type'] == 'thinking' -%}",
                "                {{- '" + begin_tag + "' ~ block['thinking'] ~ '" + end_tag + "' -}}",
            ]
        )

    # Image branch
    if config.image_support:
        lines.append("            {%- elif support_images and block['type'] in ['image', 'image_url'] -%}")
        lines.append("                {{- '[IMG]' -}}")
        if config.spm and config.image_support:
            lines.append("                {%- set _ns.prev_img = true -%}")

    # Audio branch
    if config.audio_support:
        lines.append("            {%- elif support_audio and block['type'] in ['input_audio', 'audio_url'] -%}")
        if config.audio_support and config.version < TokenizerVersion.v13:
            lines.append("                {%- if has_sp -%}")
            lines.append(
                "                    {{- raise_exception('Audio chunks are not supported in user message content when system prompt is provided.') -}}"  # noqa: E501
            )
            lines.append("                {%- endif -%}")
        lines.append("                {{- '[AUDIO]' -}}")

    # Error branch
    if has_extra_types:
        lines.append("            {%- else -%}")
        lines.append(
            "                {{- raise_exception('Only ' ~ supported_types_desc ~ ' chunks are supported in ' ~ context_name ~ '.') -}}"  # noqa: E501
        )
    else:
        lines.append("            {%- else -%}")
        lines.append(
            "                {{- raise_exception('Only text chunks are supported in ' ~ context_name ~ '.') -}}"
        )

    lines.extend(
        [
            "            {%- endif -%}",
            "        {%- endfor -%}",
            "    {%- else -%}",
            "        {{- raise_exception(context_name ~ ' must have non-empty content.') -}}",
            "    {%- endif -%}",
            "{%- endmacro -%}",
        ]
    )

    return "\n".join(lines)


def _emit_int_float_parsing(indent: str) -> list[str]:
    r"""Generate the Jinja2 block for parsing v2/v3 tool `message['content']` JSON literals.

    Mirrors `InstructRequestNormalizer._normalize_json_content` for the JSON literals
    that pure Jinja can represent safely across Jinja2, Transformers, and
    minijinja: empty string (`""` -> `{}`), exact `true`/`false`/`null`,
    canonical integers, and canonical finite floats. Non-finite float strings
    (`nan`, `NaN`, `inf`, `-inf`), JSON objects/arrays, JSON-quoted strings,
    and non-canonical numbers remain strings as a known limitation of
    generated v2/v3 Jinja templates.

    Args:
        indent: Whitespace prefix for each emitted line.

    Returns:
        Lines of Jinja2 template code for tool content literal parsing.
    """
    return [
        f"{indent}{{#- Try to parse 'content' as a JSON literal (empty, bool, null, int, or finite float) #}}",
        f"{indent}{{%- set tool_content = message['content']|string %}}",
        f"{indent}{{%- if message['content'] is string %}}",
        f"{indent}    {{%- if message['content'] == '' %}}",
        f"{indent}        {{%- set tool_content = {{}} %}}",
        f"{indent}    {{%- elif message['content'] == 'true' %}}",
        f"{indent}        {{%- set tool_content = true %}}",
        f"{indent}    {{%- elif message['content'] == 'false' %}}",
        f"{indent}        {{%- set tool_content = false %}}",
        f"{indent}    {{%- elif message['content'] == 'null' %}}",
        f"{indent}        {{%- set tool_content = none %}}",
        f"{indent}    {{%- else %}}",
        f"{indent}        {{#- Try to parse as int #}}",
        f"{indent}        {{%- set parsed_int = message['content']|int(0) %}}",
        f"{indent}        {{%- if parsed_int|string == message['content'] %}}",
        f"{indent}            {{%- set tool_content = parsed_int %}}",
        f"{indent}        {{#- If int fails, try to parse as finite float #}}",
        f"{indent}        {{%- elif message['content'] not in ['nan', 'NaN', 'inf', '-inf'] %}}",
        f"{indent}            {{%- set parsed_float = message['content']|float(0.0) %}}",
        f"{indent}            {{%- if parsed_float|string == message['content'] %}}",
        f"{indent}                {{%- set tool_content = parsed_float %}}",
        f"{indent}            {{%- endif %}}",
        f"{indent}        {{%- endif %}}",
        f"{indent}    {{%- endif %}}",
        f"{indent}{{%- endif %}}",
    ]


def _emit_call_id_resolution(indent: str) -> list[str]:
    r"""Generate the Jinja2 block for extracting `tool_id` from a tool message.

    Checks `message['call_id']` first, then `message['tool_call_id']`,
    requiring exactly 9 characters. Raises a template exception if neither
    field is present or valid.

    Args:
        indent: Whitespace prefix for each emitted line.

    Returns:
        Lines of Jinja2 template code for call ID resolution.
    """
    return [
        f"{indent}{{%- if message['call_id'] is not undefined and message['call_id']|length == 9 %}}",
        f"{indent}    {{%- set tool_id = message['call_id'] %}}",
        f"{indent}{{%- elif message['tool_call_id'] is not undefined and message['tool_call_id']|length == 9  %}}",
        f"{indent}    {{%- set tool_id = message['tool_call_id'] %}}",
        f"{indent}{{%- else %}}",
        f"{indent}    {{{{- raise_exception('Tool message must have a call_id or tool_call_id of 9 characters or numbers.') }}}}",  # noqa: E501
        f"{indent}{{%- endif %}}",
    ]


def _emit_argument_normalization(indent: str) -> list[str]:
    r"""Generate the Jinja2 block for normalizing tool call `arguments`.

    Replaces null and empty-string arguments with `'{}'`, like the tokenizer,
    and converts other non-string arguments to JSON via `tojson|safe`.

    Args:
        indent: Whitespace prefix for each emitted line.

    Returns:
        Lines of Jinja2 template code for argument normalization.
    """
    return [
        f"{indent}{{%- if arguments is none or arguments == '' %}}",
        f"{indent}    {{%- set arguments = '{{}}' %}}",
        f"{indent}{{%- elif arguments is not string %}}",
        f"{indent}    {{%- set arguments = arguments|tojson|safe %}}",
        f"{indent}{{%- endif %}}",
    ]


def _emit_call_id_validation(indent: str) -> list[str]:
    r"""Generate the Jinja2 block for validating `tool['id']` in tool calls.

    Checks that `tool['id']` is defined and has exactly 9 characters,
    raising a template exception otherwise.

    Args:
        indent: Whitespace prefix for each emitted line.

    Returns:
        Lines of Jinja2 template code for call ID validation.
    """
    return [
        f"{indent}{{%- set id = tool['id']%}}",
        f"{indent}{{%- if id is not defined or id|length != 9 %}}",
        f"{indent}    {{{{- raise_exception('Tool call must have an id of 9 characters or numbers.') }}}}",
        f"{indent}{{%- endif %}}",
    ]


def _generate_reasoning_to_thinking_inline() -> list[str]:
    r"""Generate inline reasoning-to-thinking conversion inside the aggregation loop.

    Emitted inside the `for msg in ns_agg.current_group` loop when
    `config.any_thinking_support` is enabled. For each assistant message, converts
    a top-level `reasoning_content` or `reasoning` field into a leading
    `{"type": "thinking", "thinking": ...}` chunk prepended to the content,
    so that reasoning traces from third-party APIs (OpenAI, DeepSeek, vLLM, …)
    are aggregated uniformly with inline `ThinkChunk`\s.

    `reasoning_content` takes precedence over `reasoning` when both are present.

    Raises at template render time if the message already contains thinking chunks
    in its content alongside a `reasoning` or `reasoning_content` field.

    Returns:
        Lines of Jinja2 template code for the inline conversion.
    """
    return [
        "                {#- Convert reasoning / reasoning_content to a leading thinking chunk. #}",
        "                {%- set reasoning = msg['reasoning_content'] if 'reasoning_content' in msg "
        "and msg['reasoning_content'] is not none else (msg['reasoning'] if 'reasoning' in msg else none) %}",
        "                {%- if reasoning is not none and reasoning != '' %}",
        "                    {%- if msg['content'] is not none and msg['content'] is not string %}",
        "                        {%- for block in msg['content'] %}",
        "                            {%- if block['type'] == 'thinking' %}",
        "                                {{- raise_exception('Message cannot have both thinking chunks in content and a top-level `reasoning` or `reasoning_content` field.') }}",  # noqa: E501
        "                            {%- endif %}",
        "                        {%- endfor %}",
        "                    {%- endif %}",
        "                    {%- set think_chunk = {'type': 'thinking', 'thinking': reasoning} %}",
        "                    {%- if msg['content'] is string and msg['content'] != '' %}",
        "                        {%- set new_content = [think_chunk, {'type': 'text', 'text': msg['content']}] %}",
        "                    {%- elif msg['content'] is not none and msg['content'] is not string and msg['content'] | length > 0 %}",  # noqa: E501
        "                        {%- set new_content = [think_chunk] + msg['content'] | list %}",
        "                    {%- else %}",
        "                        {%- set new_content = [think_chunk] %}",
        "                    {%- endif %}",
        "                    {%- if msg['tool_calls'] is defined and msg['tool_calls'] is not none %}",
        "                        {%- set msg = {'role': msg['role'], 'content': new_content, 'tool_calls': msg['tool_calls']} %}",  # noqa: E501
        "                    {%- else %}",
        "                        {%- set msg = {'role': msg['role'], 'content': new_content} %}",
        "                    {%- endif %}",
        "                {%- endif %}",
    ]


def _generate_message_aggregation(config: TemplateConfig) -> str:
    r"""Generate message aggregation pre-processing block.

    Aggregates consecutive user and assistant messages to match the behavior of
    the mistral-common normalizer, and for v7+ validates message role ordering
    inline in the same pass:

    - **User messages**: consecutive messages merged into one, text content joined
      with `"\\n\\n"`, non-text chunks (image, audio) preserved in order.
    - **Assistant messages**: consecutive messages merged into one, text content joined
      with `"\\n\\n"`, `tool_calls` lists concatenated.
    - **System messages**: each message coalesced individually (adjacent `TextChunks`
      joined with `"\\n\\n"`), but NOT merged across consecutive messages. Before v7
      they are dropped after the aggregation, since the system prompt holds their content,
      and an empty user message is added before a system-only or assistant-first conversation.
    - **Tool messages**: passed through as-is. From v2, the number of tool results before
      each assistant message must match the preceding assistant message's tool calls.
      From v13, each run of tool messages is additionally sorted by the order of the
      preceding assistant message's tool calls, and a result with an unexpected or
      duplicate ID raises an exception. Calls left unanswered are rejected when the next
      assistant message starts; trailing unanswered calls remain valid.
    - **Developer messages**: read as system messages with the same content, as
      `ChatCompletionRequest.from_openai` does.

    Non-text chunk type validation is deferred to the message rendering loop.

    The grouping logic ensures system messages always form single-message groups
    (they break any ongoing group), so the flush logic coalesces every non-tool group
    into one output message. Tool messages form single-message groups before v13, and
    runs of consecutive tool messages from v13 so that the flush logic can sort them.

    For v7+, role-order validation runs inline whenever a new group starts,
    avoiding a second pass over `loop_messages` and rejecting misplaced tool
    messages before they enter a tool group. For v7–v11, `max_idx_user` is also
    tracked on `ns_agg` as user groups are flushed.

    Args:
        config: The template configuration.

    Returns:
        The message aggregation section of the chat template.
    """
    inline_order_validation = config.version >= TokenizerVersion.v7
    track_max_idx_user = TokenizerVersion.v7 <= config.version < TokenizerVersion.v13
    validate_tool_call_counts = TokenizerVersion.v2 <= config.version < TokenizerVersion.v13

    # From v13, tool messages are grouped into runs that the flush logic sorts.
    tool_breaks_group = "" if config.version >= TokenizerVersion.v13 else " or message['role'] == 'tool'"
    agg_comment = (
        "{#- Aggregate consecutive user and assistant messages and validate message ordering. #}"
        if inline_order_validation
        else "{#- Aggregate consecutive user and assistant messages. #}"
    )
    ns_agg_fields = ["messages=[]", "current_group=[]", "current_role=none"]
    if track_max_idx_user:
        ns_agg_fields.append("max_idx_user=-1")
    if config.version >= TokenizerVersion.v13:
        ns_agg_fields.extend(["pending_calls=[]", "unanswered_calls=0"])
    if validate_tool_call_counts:
        ns_agg_fields.append("expected_tool_messages=0")

    lines = [
        "",
        agg_comment,
        "{#- A sentinel message is appended so the last group gets flushed inside the loop. #}",
    ]
    if inline_order_validation:
        lines.append(
            "{%- set allowed_next = {'system': ['user', 'assistant', 'system'], "
            "'user': ['assistant', 'system', 'user'], "
            "'assistant': ['assistant', 'user', 'tool'], "
            "'tool': ['assistant', 'tool', 'user']} %}"
        )
    lines.extend(
        [
            "{%- set ns_agg = namespace(" + ", ".join(ns_agg_fields) + ") %}",
            "{%- for message in loop_messages + [{'role': '__sentinel__'}] %}",
            "    {#- Read the developer role as system. #}",
            "    {%- set message = {'role': 'system', 'content': message['content']} if message['role'] == 'developer' else message %}",  # noqa: E501
            "    {%- if message['role'] != ns_agg.current_role or message['role'] == 'system'"
            + tool_breaks_group
            + " %}",  # noqa: E501
        ]
    )

    lines.extend(_generate_flush_logic(config))

    lines.append("        {%- if message['role'] != '__sentinel__' %}")
    if inline_order_validation:
        lines.extend(
            [
                "            {%- if ns_agg.current_role is none %}",
                "                {%- if message['role'] not in ['user', 'system', 'assistant'] %}",
                "                    {{- raise_exception('Conversation must start with a user, system or assistant message, got ' ~ message['role'] ~ '.') }}",  # noqa: E501
                "                {%- endif %}",
                "            {%- elif message['role'] not in allowed_next[ns_agg.current_role] %}",
                "                {{- raise_exception('Unexpected role \\'' ~ message['role'] ~ '\\' after role \\'' ~ ns_agg.current_role ~ '\\'') }}",  # noqa: E501
                "            {%- endif %}",
            ]
        )
    if config.version >= TokenizerVersion.v13:
        lines.extend(
            [
                "            {%- if message['role'] == 'assistant' and ns_agg.unanswered_calls != 0 %}",
                "                {{- raise_exception('Not the same number of function calls and responses') }}",
                "            {%- endif %}",
            ]
        )
    if validate_tool_call_counts:
        lines.extend(
            [
                "            {%- if message['role'] == 'assistant' and ns_agg.expected_tool_messages != 0 %}",
                "                {{- raise_exception('Not the same number of function calls and responses') }}",
                "            {%- endif %}",
            ]
        )
    lines.extend(
        [
            "            {%- set ns_agg.current_group = [message] %}",
            "            {%- set ns_agg.current_role = message['role'] %}",
            "        {%- endif %}",
            "    {%- else %}",
            "        {%- set ns_agg.current_group = ns_agg.current_group + [message] %}",
            "    {%- endif %}",
            "{%- endfor %}",
            "{%- set loop_messages = ns_agg.messages %}",
        ]
    )

    if config.version < TokenizerVersion.v7:
        # Like the mistral-common normalizer, render an empty user message before system-only or
        # assistant-first conversations.
        # System messages are dropped here: they only split user messages, and the system prompt holds their content.
        lines.extend(
            [
                "{#- System messages split user messages but are rendered with the system prompt. #}",
                "{%- set loop_messages = loop_messages | rejectattr('role', 'equalto', 'system') | list %}",
                "{#- A conversation with only system messages or starting with an assistant message gets an empty user message first. #}",  # noqa: E501
                "{%- if loop_messages | length == 0 or loop_messages[0]['role'] == 'assistant' %}",
                "    {%- set loop_messages = [{'role': 'user', 'content': ''}] + loop_messages %}",
                "{%- endif %}",
            ]
        )

    return "\n".join(lines)


def _generate_flush_logic(config: TemplateConfig) -> list[str]:
    r"""Generate the flush logic for aggregating a group of same-role messages.

    Called when the role changes (or at end of messages) to coalesce all messages
    in the current group into a single output message. Adjacent `TextChunk`\s are
    joined with `"\\n\\n"`, non-text chunks are preserved as barriers, and
    `tool_calls` from all messages in the group are concatenated. Chunk type
    validation is deferred to the message rendering loop.

    When `config.any_thinking_support` is enabled, `reasoning_content` /
    `reasoning` fields on assistant messages are converted to a leading thinking
    chunk prepended to the message content **inside** the aggregation loop, so that
    reasoning traces are aggregated uniformly with inline `ThinkChunk`\s.

    The logic is role-agnostic for user, assistant, and system: system messages
    always form single-message groups (enforced by the grouping logic), so they
    are effectively coalesced individually. Tool messages pass through as-is to
    preserve extra fields like `tool_call_id` and `name`. From v2, the number of tool
    results is checked against the preceding assistant message's tool calls. From v13,
    a run of tool messages that follows an assistant message is also sorted by the order
    of its tool calls, a result whose ID matches none of these calls or repeats the ID
    of another result raises an exception, and `unanswered_calls` tracks calls still
    awaiting responses so any subsequent assistant turn rejects missing results.
    Trailing unanswered calls remain valid.

    Args:
        config: The template configuration.

    Returns:
        Lines of Jinja2 template code for flushing the current aggregation group.
    """
    validate_tool_call_counts = TokenizerVersion.v2 <= config.version < TokenizerVersion.v13
    if config.version >= TokenizerVersion.v13:
        # Tool results render no ID from v13. Read `tool_call_id`, the request model's field, then the
        # `call_id` alias; a null or empty field counts as absent.
        tool_id_lines = [
            "                {%- if msg['tool_call_id'] is defined and msg['tool_call_id'] %}",
            "                    {%- set tool_id = msg['tool_call_id'] %}",
            "                {%- elif msg['call_id'] is defined and msg['call_id'] %}",
            "                    {%- set tool_id = msg['call_id'] %}",
            "                {%- else %}",
            "                    {{- raise_exception('Tool message must have a call_id or tool_call_id.') }}",
            "                {%- endif %}",
        ]
        tool_flush_lines = [
            "            {#- Check the tool results against the preceding assistant's tool calls and sort them by the call order. #}",  # noqa: E501
            "            {%- set ns_t = namespace(results_tagged=[], matched=[], cur_id=none, cur_call_idx=none, cur_seen=false) %}",  # noqa: E501
            "            {%- for msg in ns_agg.current_group %}",
            *tool_id_lines,
            "                {%- set ns_t.results_tagged = ns_t.results_tagged + [{'id': tool_id, 'kind': 1, 'msg': msg}] %}",  # noqa: E501
            "            {%- endfor %}",
            "            {%- for item in (ns_agg.pending_calls + ns_t.results_tagged) | sort(attribute='id', case_sensitive=true) %}",  # noqa: E501
            "                {%- if item['id'] != ns_t.cur_id %}",
            "                    {%- set ns_t.cur_id = item['id'] %}",
            "                    {%- set ns_t.cur_call_idx = none %}",
            "                    {%- set ns_t.cur_seen = false %}",
            "                {%- endif %}",
            "                {%- if item['kind'] == 0 %}",
            "                    {%- if ns_t.cur_call_idx is none %}",
            "                        {%- set ns_t.cur_call_idx = item['idx'] %}",
            "                    {%- endif %}",
            "                {%- else %}",
            "                    {%- if ns_t.cur_seen %}",
            "                        {{- raise_exception('Duplicate tool call id in tool results') }}",
            "                    {%- elif ns_t.cur_call_idx is none %}",
            "                        {{- raise_exception('Unexpected tool call id in tool results') }}",
            "                    {%- endif %}",
            "                    {%- set ns_t.cur_seen = true %}",
            "                    {%- set ns_t.matched = ns_t.matched + [{'idx': ns_t.cur_call_idx, 'msg': item['msg']}] %}",  # noqa: E501
            "                {%- endif %}",
            "            {%- endfor %}",
            "            {%- set ns_agg.messages = ns_agg.messages + (ns_t.matched | sort(attribute='idx') | map(attribute='msg') | list) %}",  # noqa: E501
            "            {%- set ns_agg.unanswered_calls = ns_agg.unanswered_calls - (ns_t.matched | length) %}",
            "            {%- set ns_agg.pending_calls = [] %}",
        ]
        pending_calls_lines = [
            "            {%- if ns_agg.current_role == 'assistant' %}",
            "                {%- set ns_agg.unanswered_calls = ns_c.tool_calls | length %}",
            "                {%- if message['role'] == 'tool' %}",
            "                    {%- set ns_agg.pending_calls = [] %}",
            "                    {%- for tool_call in ns_c.tool_calls %}",
            "                        {%- if tool_call['id'] is defined and tool_call['id'] %}",
            "                            {%- set ns_agg.pending_calls = ns_agg.pending_calls + [{'id': tool_call['id'], 'kind': 0, 'idx': loop.index0}] %}",  # noqa: E501
            "                        {%- endif %}",
            "                    {%- endfor %}",
            "                {%- endif %}",
            "            {%- endif %}",
        ]
    else:
        if validate_tool_call_counts:
            tool_flush_lines = [
                "            {%- set ns_agg.expected_tool_messages = ns_agg.expected_tool_messages - (ns_agg.current_group | length) %}",  # noqa: E501
                "            {%- set ns_agg.messages = ns_agg.messages + ns_agg.current_group %}",
            ]
        else:
            tool_flush_lines = ["            {%- set ns_agg.messages = ns_agg.messages + ns_agg.current_group %}"]
        pending_calls_lines = []
    if validate_tool_call_counts:
        expected_tool_messages_lines = [
            "            {%- if ns_agg.current_role == 'assistant' %}",
            "                {%- set ns_agg.expected_tool_messages = ns_c.tool_calls | length %}",
            "            {%- endif %}",
        ]
    else:
        expected_tool_messages_lines = []

    lines = [
        "        {%- if ns_agg.current_role == 'tool' %}",
        *tool_flush_lines,
        "        {%- elif ns_agg.current_role is not none %}",
        "            {%- set ns_c = namespace(text_parts=[], chunks=[], has_non_text=false, tool_calls=[]) %}",
        "            {%- for msg in ns_agg.current_group %}",
    ]

    if config.any_thinking_support:
        lines.extend(_generate_reasoning_to_thinking_inline())

    # Build list-content processing block: v15+ joins intra-message TextChunks with ""
    # (no separator), pre-v15 joins all TextChunks with "\n\n" (same as inter-message).
    if config.version >= TokenizerVersion.v15:
        list_content_lines = [
            "                {%- elif msg['content'] is not none %}",
            "                    {%- set ns_msg = namespace(msg_text_parts=[]) %}",
            "                    {%- for block in msg['content'] %}",
            "                        {%- if block['type'] == 'text' %}",
            "                            {%- set ns_msg.msg_text_parts = ns_msg.msg_text_parts + ([block['text']] if block['text'] else []) %}",  # noqa: E501
            "                        {%- else %}",
            "                            {%- if ns_msg.msg_text_parts | length > 0 %}",
            "                                {%- set ns_c.text_parts = ns_c.text_parts + [ns_msg.msg_text_parts | join('')] %}",  # noqa: E501
            "                                {%- set ns_msg.msg_text_parts = [] %}",
            "                            {%- endif %}",
            "                            {%- if ns_c.text_parts | length > 0 %}",
            "                                {%- set ns_c.chunks = ns_c.chunks + [{'type': 'text', 'text': ns_c.text_parts | join('\\n\\n')}] %}",  # noqa: E501
            "                                {%- set ns_c.text_parts = [] %}",
            "                            {%- endif %}",
            "                            {%- set ns_c.chunks = ns_c.chunks + [block] %}",
            "                            {%- set ns_c.has_non_text = true %}",
            "                        {%- endif %}",
            "                    {%- endfor %}",
            "                    {%- if ns_msg.msg_text_parts | length > 0 %}",
            "                        {%- set ns_c.text_parts = ns_c.text_parts + [ns_msg.msg_text_parts | join('')] %}",
            "                    {%- endif %}",
            "                {%- endif %}",
        ]
    else:
        list_content_lines = [
            "                {%- elif msg['content'] is not none %}",
            "                    {%- for block in msg['content'] %}",
            "                        {%- if block['type'] == 'text' %}",
            "                            {%- set ns_c.text_parts = ns_c.text_parts + ([block['text']] if block['text'] else []) %}",  # noqa: E501
            "                        {%- else %}",
            "                            {%- if ns_c.text_parts | length > 0 %}",
            "                                {%- set ns_c.chunks = ns_c.chunks + [{'type': 'text', 'text': ns_c.text_parts | join('\\n\\n')}] %}",  # noqa: E501
            "                                {%- set ns_c.text_parts = [] %}",
            "                            {%- endif %}",
            "                            {%- set ns_c.chunks = ns_c.chunks + [block] %}",
            "                            {%- set ns_c.has_non_text = true %}",
            "                        {%- endif %}",
            "                    {%- endfor %}",
            "                {%- endif %}",
        ]

    lines.extend(
        [
            "                {%- if msg['content'] is string %}",
            "                    {%- set ns_c.text_parts = ns_c.text_parts + ([msg['content']] if msg['content'] else []) %}",  # noqa: E501
            *list_content_lines,
            "                {%- if msg['tool_calls'] is defined and msg['tool_calls'] is not none %}",
            "                    {%- set ns_c.tool_calls = ns_c.tool_calls + msg['tool_calls'] | list %}",
            "                {%- endif %}",
            "            {%- endfor %}",
            # Finalize: flush remaining text, build merged_content
            "            {%- if ns_c.has_non_text %}",
            "                {%- if ns_c.text_parts | length > 0 %}",
            "                    {%- set ns_c.chunks = ns_c.chunks + [{'type': 'text', 'text': ns_c.text_parts | join('\\n\\n')}] %}",  # noqa: E501
            "                {%- endif %}",
            "                {%- set merged_content = ns_c.chunks %}",
            "            {%- else %}",
            "                {%- set merged_content = ns_c.text_parts | join('\\n\\n') %}",
            "            {%- endif %}",
            # Emit the merged message with role and optional tool_calls
            "            {%- if ns_c.tool_calls | length > 0 %}",
            "                {%- set ns_agg.messages = ns_agg.messages + [{'role': ns_agg.current_role, 'content': merged_content, 'tool_calls': ns_c.tool_calls}] %}",  # noqa: E501
            "            {%- else %}",
            "                {%- set ns_agg.messages = ns_agg.messages + [{'role': ns_agg.current_role, 'content': merged_content}] %}",  # noqa: E501
            "            {%- endif %}",
            *pending_calls_lines,
            *expected_tool_messages_lines,
        ]
    )
    if TokenizerVersion.v7 <= config.version < TokenizerVersion.v13:
        lines.extend(
            [
                "            {%- if ns_agg.current_role == 'user' %}",
                "                {%- set ns_agg.max_idx_user = ns_agg.max_idx_user + 1 %}",
                "            {%- endif %}",
            ]
        )
    lines.append("        {%- endif %}")
    return lines


def _generate_system_message_handling(config: TemplateConfig) -> str:
    r"""Generate system message handling in the message loop for v7+.

    Emits `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]` for each system message
    encountered during message processing.

    Args:
        config: The template configuration.

    Returns:
        The system message handling section for the message loop, or empty string for pre-v7.
    """
    if config.version < TokenizerVersion.v7:
        return ""

    lines = [
        "",
        "    {#- System messages. #}",
        "    {%- elif message['role'] == 'system' %}",
    ]

    if config.spm and config.version >= TokenizerVersion.v7:
        # SentencePiece encodes empty text to no tokens, so there is no space before empty content.
        lines.append("        {{- '" + _BEGIN_SYSTEM + "' ~ (' ' if message['content'] else '') -}}")
    else:
        lines.append("        {{- '" + _BEGIN_SYSTEM + "' -}}")

    system_supports_thinking = config.any_thinking_support and config.version < TokenizerVersion.v15
    system_supports_audio = config.audio_support and config.version >= TokenizerVersion.v15
    if system_supports_thinking:
        sys_types_desc = "text and thinking"
    elif system_supports_audio:
        sys_types_desc = "text and audio"
    else:
        sys_types_desc = "text"

    rc = _render_content_call(
        config=config,
        content_expr="message['content']",
        context_name="system message contents",
        supported_types_desc=sys_types_desc,
        support_thinking=system_supports_thinking,
        support_images=False,
        support_audio=system_supports_audio,
        initial_prev_img="false",
    )
    lines.append("        {{- " + rc + " -}}")

    lines.append("        {{- '" + _END_SYSTEM + "' -}}")

    return "\n".join(lines)


def _generate_alternation_check(config: TemplateConfig) -> str:
    r"""Generate post-aggregation message ordering validation for pre-v7 templates.

    Validates that message roles follow a valid ordering, matching the rules
    from `mistral_common.protocol.instruct.validator._validate_message_order`.

    Pre-v7 templates drop system messages and may prepend an empty user message
    after aggregation, so ordering validation runs after that step (only `user`,
    `assistant`, and `tool` roles remain in `loop_messages`):

    - After `user`: `assistant`, `user`
    - After `assistant`: `assistant`, `user`, `tool`
    - After `tool`: `assistant`, `tool`, `user`

    For v7+, message ordering is validated inline inside
    `_generate_message_aggregation`.

    Args:
        config: The template configuration (must be pre-v7).

    Returns:
        The message ordering validation section of the chat template.
    """
    lines = [
        "",
        "{#- Validates message ordering. #}",
    ]

    ns_vars: list[str] = []
    if config.version >= TokenizerVersion.v2:
        ns_vars.append("max_idx_user=-1")
    if config.spm and config.version >= TokenizerVersion.v2:
        # SentencePiece prefixes assistant content with a space, also when the conversation starts with it.
        ns_vars.append("add_space=true")
    if config.version == TokenizerVersion.v2 and config.spm:
        ns_vars.append("prev_tool=false")

    lines.append("{%- set ns = namespace(" + ", ".join(ns_vars) + ") %}")

    # First-message constraint: system messages are extracted and a leading assistant message
    # gets an empty user message first, so first message must be user.
    lines.append("{%- if loop_messages | length > 0 and loop_messages[0]['role'] != 'user' %}")
    lines.append(
        "    {{- raise_exception('Conversation must start with a user message, got ' ~ loop_messages[0]['role'] ~ '.') }}"  # noqa: E501
    )
    lines.append("{%- endif %}")

    # Transition table validation
    lines.append("{%- set ns_order = namespace(previous_role=none) %}")
    lines.append("{%- for message in loop_messages %}")
    lines.append("    {%- set current_role = message['role'] %}")
    lines.append("    {%- if ns_order.previous_role is not none %}")

    transition_error = "                {{- raise_exception('Unexpected role \\'' ~ current_role ~ '\\' after role \\'' ~ ns_order.previous_role ~ '\\'') }}"  # noqa: E501

    lines.append("        {%- if ns_order.previous_role == 'user' %}")
    lines.append("            {%- if current_role not in ['assistant', 'user'] %}")
    lines.append(transition_error)
    lines.append("            {%- endif %}")
    lines.append("        {%- elif ns_order.previous_role == 'assistant' %}")
    lines.append("            {%- if current_role not in ['assistant', 'user', 'tool'] %}")
    lines.append(transition_error)
    lines.append("            {%- endif %}")
    lines.append("        {%- elif ns_order.previous_role == 'tool' %}")
    lines.append("            {%- if current_role not in ['assistant', 'tool', 'user'] %}")
    lines.append(transition_error)
    lines.append("            {%- endif %}")
    lines.append("        {%- endif %}")
    lines.append("    {%- endif %}")

    # Track max_idx_user in the same loop
    if config.version >= TokenizerVersion.v2:
        lines.append("    {%- if message.role == 'user' %}")
        lines.append("        {%- set ns.max_idx_user = ns.max_idx_user + 1 %}")
        lines.append("    {%- endif %}")

    lines.append("    {%- set ns_order.previous_role = current_role %}")
    lines.append("{%- endfor %}")

    return "\n".join(lines)


def _generate_user_message_handling(config: TemplateConfig) -> str:
    r"""Generate user message handling section.

    Args:
        config: Template configuration specifying version and features.

    Returns:
        Jinja2 template lines for user message processing.
    """
    lines = []

    chunk_types = ["text"]
    if config.image_support:
        chunk_types.extend(["image", "image_url"])
    if config.audio_support:
        chunk_types.extend(["input_audio", "audio_url"])

    chunk_desc = ", ".join(chunk_types[:-1]) + " and " + chunk_types[-1] if len(chunk_types) > 1 else chunk_types[0]
    comment = f"{{#- User messages supports {chunk_desc} content. #}}"

    lines.append(f"    {comment}")
    lines.append("    {%- if message['role'] == 'user' %}")

    # Tools and model settings placement
    if config.version >= TokenizerVersion.v2 and config.version < TokenizerVersion.v13:
        # Pre-v13: emit before the last user message
        lines.append("        {%- if (ns.index == ns.max_idx_user) and has_tools %}")
        lines.append("            {{- available_tools }}")
        lines.append("        {%- endif %}")
    elif config.version >= TokenizerVersion.v13:
        # v13+: emit tools and settings before the first user message
        emitted_var = (
            "available_tools_and_settings_emitted"
            if config.version.supports_model_settings
            else "available_tools_emitted"
        )
        lines.append(f"        {{%- if not ns.{emitted_var} %}}")
        lines.append("            {{- available_tools }}")
        if config.version.supports_model_settings:
            lines.append("            {{- model_settings }}")
        lines.append(f"            {{%- set ns.{emitted_var} = true %}}")
        lines.append("        {%- endif %}")

    if config.spm and not config.image_support:
        inst_open = _BEGIN_INST + " "
        inst_close = _END_INST
    else:
        inst_open = _BEGIN_INST
        inst_close = _END_INST

    if config.image_support:
        user_types_desc = "text, image and image_url"
    elif config.audio_support:
        user_types_desc = "text, input_audio and audio_url"
    else:
        user_types_desc = "text"

    if config.version >= TokenizerVersion.v7:
        # =================================================================
        # v7+ path: self-contained, no tag/render_content duplication
        # =================================================================
        needs_content_prep = (
            config.version >= TokenizerVersion.v13 and not config.image_support and not config.audio_support
        )

        if needs_content_prep:
            # --- Content preparation: v13+ non-multimodal sort blocks by type ---
            lines.append("        {%- if message['content'] is not string and message['content'] %}")
            lines.append("            {%- set user_content = message['content'] | sort(attribute='type') %}")
            lines.append("        {%- else %}")
            lines.append("            {%- set user_content = message['content'] %}")
            lines.append("        {%- endif %}")

        # --- Emit [INST] tag ---
        if config.spm and config.image_support:
            # SPM + prev_img: string content gets [INST] with a space (unless empty); list content gets [INST]
            lines.append(
                "        {{- '"
                + _BEGIN_INST
                + "' ~ (' ' if message['content'] is string and message['content'] else '') -}}"  # noqa: E501
            )
        elif config.spm:
            lines.append("        {{- '" + _BEGIN_INST + "' ~ (' ' if message['content'] else '') -}}")
        else:
            lines.append("        {{- '" + _BEGIN_INST + "' -}}")

        # --- Build unified render_content call (v7+ call site) ---
        content_var = "user_content" if needs_content_prep else "message['content']"
        rc = _render_content_call(
            config=config,
            content_expr=content_var,
            context_name="user message content",
            supported_types_desc=user_types_desc,
            support_thinking=False,
            support_images=config.image_support,
            support_audio=config.audio_support,
            initial_prev_img="not added_sp",
        )

        # --- Emit render_content + [/INST] (once each) ---
        lines.append("        {{- " + rc + " -}}")
        lines.append("        {{- '" + inst_close + "' }}")

    else:
        # =================================================================
        # Pre-v7 paths: uses_spm_prev_img_tracking (v3_image_spm) or plain
        # Keep existing structure with shared image/sorting code
        # =================================================================
        if config.spm and config.image_support:
            lines.append(f"        {{{{- '{inst_open}' }}}}")
            lines.append("        {%- set added_sp = false %}")
            lines.append("        {%- if (ns.index == ns.max_idx_user) and system_message != '' %}")
            lines.append("            {%- set added_sp = true %}")
            lines.append("            {{- ' ' ~ system_message ~ '\\n\\n' }}")
            lines.append("        {%- elif message['content'] is string and message['content'] %}")
            lines.append("            {{- ' '  }}")
            lines.append("        {%- endif %}")
            lines.append("")
            lines.append("")
            lines.append("        {%- if message['content'] is string %}")
            # Pre-v7 SPM+image string branch (call site 2): initial_prev_img irrelevant
            # for string content but added_sp is in scope so use "not added_sp" consistently.
            rc_str = _render_content_call(
                config=config,
                content_expr="message['content']",
                context_name="user message content",
                supported_types_desc=user_types_desc,
                support_thinking=False,
                support_images=config.image_support,
                support_audio=config.audio_support,
                initial_prev_img="not added_sp",
            )
            lines.append("            {{- " + rc_str + " -}}")
            lines.append("        {%- elif message['content'] | length > 0 %}")
        else:
            # v2+ SentencePiece encodes empty text to no tokens, so there is no space before empty content.
            spm_space = config.spm and config.version >= TokenizerVersion.v2
            lines.append(f"        {{{{- '{_BEGIN_INST if spm_space else inst_open}' }}}}")
            if config.version == TokenizerVersion.v1:
                lines.append("        {%- if loop.index0 == 0 and system_message != '' %}")
            else:
                lines.append("        {%- if (ns.index == ns.max_idx_user) and system_message != '' %}")
            lines.append("            {{- " + ("' ' ~ " if spm_space else "") + "system_message ~ '\\n\\n' }}")
            if spm_space:
                lines.append("        {%- elif message['content'] %}")
                lines.append("            {{- ' ' }}")
            lines.append("        {%- endif %}")
            lines.append("        {%- if message['content'] is string %}")
            # Pre-v7 plain string branch (call site 2 for non-SPM): simple text-only
            rc_str = _render_content_call(
                config=config,
                content_expr="message['content']",
                context_name="user message content",
                supported_types_desc=user_types_desc,
                support_thinking=False,
                support_images=config.image_support,
                support_audio=config.audio_support,
            )
            lines.append("            {{- " + rc_str + " -}}")
            lines.append("        {%- elif message['content'] | length > 0 %}")

        # Shared: render_content for list case (pre-v7 only, call site 3)
        rc_list = _render_content_call(
            config=config,
            content_expr="message['content']",
            context_name="user message content",
            supported_types_desc=user_types_desc,
            support_thinking=False,
            support_images=config.image_support,
            support_audio=config.audio_support,
            initial_prev_img="not added_sp",
        )
        lines.append("            {{- " + rc_list + " -}}")

        # Closing
        lines.append("        {%- else %}")
        lines.append(
            "            {{- raise_exception('User message must have a string or a list of chunks in content') }}"
        )
        lines.append("        {%- endif %}")
        lines.append(f"        {{{{- '{inst_close}' }}}}")

    if config.spm and config.version >= TokenizerVersion.v2:
        lines.append("        {%- if loop.index < loop.length %}")
        lines.append("            {%- set ns.add_space=true %}")
        lines.append("        {%- endif %}")
        lines.append("        {%- set ns.prev_tool=false %}")

    return "\n".join(lines)


def _generate_assistant_message_handling(config: TemplateConfig) -> str:
    r"""Generate assistant message handling section.

    Args:
        config: Template configuration specifying version and features.

    Returns:
        Jinja2 template lines for assistant message processing.
    """
    lines = []

    comment_parts = ["text"]
    if config.any_thinking_support:
        comment_parts.append("thinking")
    chunk_types = _join_types_desc(comment_parts)

    comment = f"{{#- Assistant messages supports {chunk_types} content. #}}"
    lines.append("")
    lines.append(f"    {comment}")
    lines.append("    {%- elif message['role'] == 'assistant' %}")
    if config.use_generation_blocks:
        lines.append(_GENERATION_START)

    if config.version in [TokenizerVersion.v2, TokenizerVersion.v3]:
        lines.append(
            "        {%- if message['content'] is not none and message['content'] | length > 0 and message['tool_calls'] is defined and message['tool_calls'] is not none and message['tool_calls']|length > 0 %}"  # noqa: E501
        )
        lines.append("            {{- raise_exception('Assistant message cannot have both content and tool calls.') }}")
        lines.append("        {%- endif %}")
        lines.append("")

    if config.version >= TokenizerVersion.v7 or (config.version >= TokenizerVersion.v3 and not config.spm):
        lines.append(
            "        {%- if (message['content'] is none or message['content'] == '' or message['content']|length == 0) and (message['tool_calls'] is not defined or message['tool_calls'] is none or message['tool_calls']|length == 0) %}"  # noqa: E501
        )
        lines.append(
            "            {{- raise_exception('Assistant message must have a string or a list of chunks in content or a list of tool calls.') }}"  # noqa: E501
        )
        lines.append("        {%- endif %}")
        lines.append("")

    asst_desc_parts: list[str] = ["text"]
    if config.any_thinking_support:
        asst_desc_parts.append("thinking")
    asst_types_desc = _join_types_desc(asst_desc_parts)

    rc = _render_content_call(
        config=config,
        content_expr="message['content']",
        context_name="assistant message contents",
        supported_types_desc=asst_types_desc,
        support_thinking=True,
        support_images=False,
        support_audio=False,
        initial_prev_img="false",
    )

    lines.append("        {%- if message['content'] %}")

    if config.spm and config.version >= TokenizerVersion.v2:
        lines.append("            {%- if ns.add_space %}")
        lines.append("                {{- ' ' }}")
        lines.append("                {%- set ns.add_space=false %}")
        lines.append("            {%- endif %}")

    lines.append("            {{- " + rc + " -}}")

    if config.version == TokenizerVersion.v2:
        lines.append("            {{- " + config.eos_expr + " }}")

    if config.version == TokenizerVersion.v2 or (config.spm and config.version == TokenizerVersion.v3):
        lines.append(_generate_tool_calls_elif_v2_v3(config))
        lines.append("        {%- else %}")
        lines.append(
            "            {{- raise_exception('Assistant message must have a string or a list of chunks in content or a list of tool calls.') }}"  # noqa: E501
        )
        lines.append("        {%- endif %}")
    else:
        lines.append("        {%- endif %}")

    if config.version >= TokenizerVersion.v2 and not (
        config.version == TokenizerVersion.v2 or (config.spm and config.version == TokenizerVersion.v3)
    ):
        lines.append("")
        lines.append(_generate_tool_calls_block(config))

    if config.version != TokenizerVersion.v2:
        lines.append("")
        lines.append("        {{- " + config.eos_expr + " }}")
    if config.use_generation_blocks:
        lines.append(_GENERATION_END)

    if config.spm and config.version >= TokenizerVersion.v2:
        lines.append("        {%- set ns.prev_tool=false %}")

    return "\n".join(lines)


def _generate_tool_calls_elif_v2_v3(config: TemplateConfig) -> str:
    r"""Generate tool calls as elif branch for v2 (SPM and non-SPM) and `v3_spm` templates.

    Args:
        config: Template configuration specifying version and features.

    Returns:
        Jinja2 template lines for v2/v3 tool call formatting.
    """
    lines = []

    if config.version == TokenizerVersion.v2:
        lines.append(
            "        {%- elif message['tool_calls'] is defined and message['tool_calls'] is not none and message['tool_calls']|length > 0 and ns.index > ns.max_idx_user %}"  # noqa: E501
        )
    else:
        lines.append(
            "        {%- elif message['tool_calls'] is defined and message['tool_calls'] is not none and message['tool_calls']|length > 0 %}"  # noqa: E501
        )

    if config.spm:
        lines.append("            {%- if ns.add_space %}")
        lines.append("                {%- set ns.add_space=false %}")
        lines.append("            {%- endif %}")
        lines.append("            {{- '" + _TOOL_CALLS + " [' }}")
    else:
        lines.append("            {{- '" + _TOOL_CALLS + "[' }}")
    lines.append("            {%- for tool in message['tool_calls'] %}")
    lines.append("                {%- set name = tool['function']['name'] %}")
    lines.append("                {%- set arguments = tool['function']['arguments'] %}")

    if config.version == TokenizerVersion.v2:
        # v2: no ID in tool calls
        lines.extend(_emit_argument_normalization("                "))
        lines.append("                {{- '{\"name\": \"' ~ name ~ '\", \"arguments\": ' ~ arguments ~ '}' }}")
    else:
        # v3_spm: has ID in tool calls
        lines.extend(_emit_call_id_validation("                "))
        lines.extend(_emit_argument_normalization("                "))
        lines.append(
            '                {{- \'{"name": "\' ~ name ~ \'", "arguments": \' ~ arguments ~ \', "id": "\' ~ id ~ \'"}\' }}'  # noqa: E501
        )

    lines.append("                {%- if loop.length > 1 and loop.index < loop.length %}")
    lines.append("                    {{- ', ' }}")
    lines.append("                {%- endif %}")
    lines.append("            {%- endfor %}")
    lines.append("            {{- ']' }}")
    # v2 has EOS inside the elif, v3_spm has EOS after the endif
    if config.version == TokenizerVersion.v2:
        lines.append("            {{- " + config.eos_expr + " }}")

    if config.version == TokenizerVersion.v2:
        # v2: additional elif for tool calls during user messages (ignored)
        lines.append(
            "        {%- elif message['tool_calls'] is defined and message['tool_calls'] is not none and message['tool_calls']|length > 0 and ns.index <= ns.max_idx_user %}"  # noqa: E501
        )

    return "\n".join(lines)


def _generate_tool_calls_block(config: TemplateConfig) -> str:
    r"""Generate tool calls block (v7+ style).

    Args:
        config: Template configuration specifying version and features.

    Returns:
        Jinja2 template lines for v7+ tool call formatting.
    """
    lines = []
    lines.append(
        "        {%- if message['tool_calls'] is defined and message['tool_calls'] is not none and message['tool_calls']|length > 0 %}"  # noqa: E501
    )

    if config.spm and config.version >= TokenizerVersion.v2:
        lines.append("            {%- if ns.add_space %}")
        lines.append("                {%- set ns.add_space=false %}")
        lines.append("            {%- endif %}")

    if config.version >= TokenizerVersion.v13:
        lines.append("            {%- for tool in message['tool_calls'] %}")
        lines.append("                {{- '" + _TOOL_CALLS + "' }}")
        lines.append("                {%- set name = tool['function']['name'] %}")
        lines.append("                {%- set arguments = tool['function']['arguments'] %}")
        lines.extend(_emit_argument_normalization("                "))
        lines.append("                {{- name ~ '" + _ARGS + "' ~ arguments }}")
        lines.append("            {%- endfor %}")
    elif config.version == TokenizerVersion.v11:
        lines.append("            {%- for tool in message['tool_calls'] %}")
        lines.append("                {{- '" + _TOOL_CALLS + "' }}")
        lines.append("                {%- set name = tool['function']['name'] %}")
        lines.append("                {%- set arguments = tool['function']['arguments'] %}")
        lines.extend(_emit_call_id_validation("                "))
        lines.extend(_emit_argument_normalization("                "))
        lines.append("                {{- name ~ '" + _CALL_ID + "' ~ id ~ '" + _ARGS + "' ~ arguments }}")
        lines.append("            {%- endfor %}")
    else:
        if config.spm:
            lines.append("            {{- '" + _TOOL_CALLS + " [' }}")
        else:
            lines.append("            {{- '" + _TOOL_CALLS + "[' }}")
        lines.append("            {%- for tool in message['tool_calls'] %}")
        lines.append("                {%- set name = tool['function']['name'] %}")
        lines.append("                {%- set arguments = tool['function']['arguments'] %}")
        lines.extend(_emit_call_id_validation("                "))
        lines.extend(_emit_argument_normalization("                "))
        lines.append(
            '                {{- \'{"name": "\' ~ name ~ \'", "arguments": \' ~ arguments ~ \', "id": "\' ~ id ~ \'"}\' }}'  # noqa: E501
        )
        lines.append("                {%- if loop.length > 1 and loop.index < loop.length %}")
        lines.append("                    {{- ', ' }}")
        lines.append("                {%- endif %}")
        lines.append("            {%- endfor %}")
        lines.append("            {{- ']' }}")

    lines.append("        {%- endif %}")

    return "\n".join(lines)


def _generate_tool_message_handling(config: TemplateConfig) -> str:
    r"""Generate tool message handling section.

    Args:
        config: Template configuration specifying version and features.

    Returns:
        Jinja2 template lines for tool result message processing.
    """
    if config.version < TokenizerVersion.v2:
        return ""

    lines = []
    lines.append("")

    if config.version == TokenizerVersion.v2:
        lines.append("    {#- Tool messages supports int, float or text content. #}")
        lines.append("    {%- elif message['role'] == 'tool' and ns.index > ns.max_idx_user %}")
    else:
        if config.version >= TokenizerVersion.v15:
            lines.append("    {#- Tool messages (multimodal). #}")
        else:
            lines.append("    {#- Tool messages only supports text content. #}")
        lines.append("    {%- elif message['role'] == 'tool' %}")

    if config.spm and config.version >= TokenizerVersion.v2:
        lines.append("        {%- if ns.add_space %}")
        lines.append("            {%- if not ns.prev_tool %}")
        lines.append("                {{- ' '}}")
        lines.append("            {%- endif %}")
        lines.append("            {%- set ns.add_space=false %}")
        lines.append("        {%- endif %}")

    if config.version == TokenizerVersion.v2:
        lines.append("        {%- if loop.index0 > 0 and loop_messages[loop.index0 - 1]['role'] == 'tool' %}")
        lines.append(
            "            {{- raise_exception('Tokenizer v2 does not support multiple tool results for one assistant turn.') }}"  # noqa: E501
        )
        lines.append("        {%- endif %}")
        lines.extend(_emit_int_float_parsing("        "))
        lines.append("        ")
        lines.append("        {%- if message['name'] is undefined or message['name'] is none %}")
        lines.append("            {{- raise_exception('Tool message must have a name.') }}")
        lines.append("        {%- endif %}")
        lines.append("")
        lines.append("        {%- set tool_message = {'name': message['name'], 'content': tool_content} %}")
        lines.append("        ")
        if config.spm:
            lines.append(
                "        {{- '" + _BEGIN_TOOL_RESULTS + " [' ~ (tool_message|tojson) ~ ']" + _END_TOOL_RESULTS + "' }}"
            )  # noqa: E501
        else:
            lines.append(
                "        {{- '" + _BEGIN_TOOL_RESULTS + "[' ~ (tool_message|tojson) ~ ']" + _END_TOOL_RESULTS + "' }}"
            )  # noqa: E501
    elif config.version == TokenizerVersion.v3 and config.spm:
        lines.extend(_emit_int_float_parsing("        "))
        lines.append("        ")
        lines.extend(_emit_call_id_resolution("        "))
        lines.append("")
        lines.append("        {%- set tool_message = {'content': tool_content, 'call_id': tool_id} %}")
        lines.append("        ")
        lines.append(
            "        {{- '" + _BEGIN_TOOL_RESULTS + " ' ~ (tool_message|tojson) ~ '" + _END_TOOL_RESULTS + "' }}"
        )  # noqa: E501
    elif config.version >= TokenizerVersion.v7 and config.version < TokenizerVersion.v13:
        lines.extend(_emit_call_id_resolution("        "))
        if config.spm:
            lines.append(
                "        {{- '"
                + _BEGIN_TOOL_RESULTS
                + " ' ~ tool_id ~ '"
                + _BEGIN_TOOL_CONTENT
                + "' ~ (' ' if message['content'] != '' else '') ~ message['content']|string ~ '"
                + _END_TOOL_RESULTS
                + "' }}"  # noqa: E501
            )
        else:
            lines.append(
                "        {{- '"
                + _BEGIN_TOOL_RESULTS
                + "' ~ tool_id ~ '"
                + _BEGIN_TOOL_CONTENT
                + "' ~ message['content']|string ~ '"
                + _END_TOOL_RESULTS
                + "' }}"  # noqa: E501
            )
    elif config.version >= TokenizerVersion.v13:
        if config.version >= TokenizerVersion.v15:
            tool_desc_parts: list[str] = ["text"]
            if config.image_support:
                tool_desc_parts.append("image")
            if config.audio_support:
                tool_desc_parts.append("audio")
            tool_types_desc = _join_types_desc(tool_desc_parts)
            tool_rc = _render_content_call(
                config=config,
                content_expr="message['content']",
                context_name="tool message contents",
                supported_types_desc=tool_types_desc,
                support_thinking=False,
                support_images=config.image_support,
                support_audio=config.audio_support,
                initial_prev_img="false",
            )
            lines.append("        {{- '" + _BEGIN_TOOL_RESULTS + "' -}}")
            # The tokenizer encodes a tool result without chunks as an empty result.
            lines.append("        {%- if message['content'] != [] -%}")
            lines.append("            {{- " + tool_rc + " -}}")
            lines.append("        {%- endif -%}")
            lines.append("        {{- '" + _END_TOOL_RESULTS + "' }}")
        else:
            lines.append(
                "        {{- '" + _BEGIN_TOOL_RESULTS + "' ~ message['content']|string ~ '" + _END_TOOL_RESULTS + "' }}"
            )  # noqa: E501
    else:
        # v3 non-spm style
        lines.extend(_emit_int_float_parsing("        "))
        lines.append("        ")
        lines.extend(_emit_call_id_resolution("        "))
        lines.append("")
        lines.append("        {%- set tool_message = {'content': tool_content, 'call_id': tool_id} %}")
        lines.append("        ")
        lines.append(
            "        {{- '" + _BEGIN_TOOL_RESULTS + "' ~ (tool_message|tojson) ~ '" + _END_TOOL_RESULTS + "' }}"
        )  # noqa: E501

    # SPM tracking
    if config.spm and config.version >= TokenizerVersion.v2:
        lines.append("        {%- set ns.prev_tool=true %}")
        lines.append("        {%- set ns.add_space=true %}")

    return "\n".join(lines)


def _generate_else_role_block(config: TemplateConfig) -> str:
    r"""Generate else block for unsupported roles.

    Args:
        config: Template configuration specifying version and features.

    Returns:
        Jinja2 template lines for the fallback error on unknown roles.
    """
    lines = []
    lines.append("")
    lines.append("    {#- Raise exception for unsupported roles. #}")

    if config.version >= TokenizerVersion.v7:
        # v7+: system messages are handled in the loop, so 'system' is a valid role.
        # v7+ always has tools (has_tools is True for v2+), but we keep the branch
        # for clarity in case the property semantics change.
        lines.append("    {%- else %}")
        if config.version >= TokenizerVersion.v2:
            lines.append(
                "        {{- raise_exception('Only user, assistant, system and tool roles are supported, got ' ~ message['role'] ~ '.') }}"  # noqa: E501
            )
        else:
            lines.append(
                "        {{- raise_exception('Only user, assistant and system roles are supported, got ' ~ message['role'] ~ '.') }}"  # noqa: E501
            )
    else:
        # pre-v7: system messages are already filtered out
        if config.version >= TokenizerVersion.v2:
            if config.version == TokenizerVersion.v2 or (config.spm and config.version == TokenizerVersion.v3):
                lines.append("    {%- elif message['role'] != 'tool' or ns.index > ns.max_idx_user %}")
            else:
                lines.append("    {%- else %}")
            lines.append(
                "        {{- raise_exception('Only user, assistant and tool roles are supported, got ' ~ message['role'] ~ '.') }}"  # noqa: E501
            )
        else:
            lines.append("    {%- else %}")
            lines.append(
                "        {{- raise_exception('Only user and assistant roles are supported, got ' ~ message['role'] ~ '.') }}"  # noqa: E501
            )

    lines.append("    {%- endif %}")

    return "\n".join(lines)


def _generate_message_loop(config: TemplateConfig) -> str:
    r"""Generate the main message processing loop.

    Args:
        config: The template configuration.

    Returns:
        A string representing the main message processing loop of the chat template.
    """
    lines = []

    if config.version >= TokenizerVersion.v7:
        ns_vars: list[str] = []
        if config.version < TokenizerVersion.v13:
            ns_vars.append("max_idx_user=ns_agg.max_idx_user")
            ns_vars.append("index=0")
        if config.spm:
            # SentencePiece prefixes assistant content with a space, also when the conversation starts with it.
            ns_vars.append("add_space=true")
        if config.version >= TokenizerVersion.v13:
            emitted_var = (
                "available_tools_and_settings_emitted"
                if config.version.supports_model_settings
                else "available_tools_emitted"
            )
            ns_vars.append(f"{emitted_var}=false")
        lines.append("{#- Handle conversation messages. #}")
        lines.append("{%- set ns = namespace(" + ", ".join(ns_vars) + ") %}")
    else:
        if config.version >= TokenizerVersion.v2:
            lines.append("")
            lines.append("{%- set ns.index = 0 %}")
        lines.append("{#- Handle conversation messages. #}")

    lines.append("{%- for message in loop_messages %}")

    lines.append(_generate_user_message_handling(config))
    lines.append(_generate_assistant_message_handling(config))
    lines.append(_generate_tool_message_handling(config))
    lines.append(_generate_system_message_handling(config))
    lines.append(_generate_else_role_block(config))

    # Index tracking for v3/v7 style
    if config.version >= TokenizerVersion.v2 and config.version < TokenizerVersion.v13:
        lines.append("    {%- if message['role'] == 'user' %}")
        lines.append("        {%- set ns.index = ns.index + 1 %}")
        lines.append("    {%- endif %}")

    lines.append("{%- endfor %}")

    return "\n".join(lines)


def _generate_v1_template(config: TemplateConfig) -> str:
    r"""Generate v1 template which has unique structure.

    Args:
        config: Template configuration specifying version and features.

    Returns:
        The complete Jinja2 template string for v1 tokenizer.
    """
    lines = []
    lines.append(_generate_header(config))
    lines.append(_generate_system_prompt_handling(config))
    lines.append(_generate_message_aggregation(config))
    lines.append("")
    lines.append("{#- Validates message ordering. #}")
    lines.append("{%- if loop_messages | length > 0 and loop_messages[0]['role'] != 'user' %}")
    lines.append(
        "    {{- raise_exception('Conversation must start with a user message, got ' ~ loop_messages[0]['role'] ~ '.') }}"  # noqa: E501
    )
    lines.append("{%- endif %}")
    lines.append("{%- set ns_order = namespace(previous_role=none) %}")
    lines.append("{%- for message in loop_messages %}")
    lines.append("    {%- set current_role = message['role'] %}")
    lines.append("    {%- if ns_order.previous_role is not none %}")
    lines.append("        {%- if ns_order.previous_role == 'user' %}")
    lines.append("            {%- if current_role not in ['assistant', 'user'] %}")
    lines.append(
        "                {{- raise_exception('Unexpected role \\'' ~ current_role ~ '\\' after role \\'' ~ ns_order.previous_role ~ '\\'') }}"  # noqa: E501
    )
    lines.append("            {%- endif %}")
    lines.append("        {%- elif ns_order.previous_role == 'assistant' %}")
    lines.append("            {%- if current_role not in ['assistant', 'user'] %}")
    lines.append(
        "                {{- raise_exception('Unexpected role \\'' ~ current_role ~ '\\' after role \\'' ~ ns_order.previous_role ~ '\\'') }}"  # noqa: E501
    )
    lines.append("            {%- endif %}")
    lines.append("        {%- endif %}")
    lines.append("    {%- endif %}")
    lines.append("    {%- set ns_order.previous_role = current_role %}")
    lines.append("{%- endfor %}")
    lines.append("")
    lines.append("{#- Handle conversation messages. #}")
    lines.append("{%- for message in loop_messages %}")
    lines.append("    {#- User messages supports text content. #}")
    lines.append("    {%- if message['role'] == 'user' %}")
    if config.spm:
        lines.append("        {{- ' " + _BEGIN_INST + " ' }}")
    else:
        lines.append("        {{- '" + _BEGIN_INST + " ' }}")
    lines.append("        {%- if loop.index0 == 0 and system_message != '' %}")
    lines.append("            {{- system_message ~ '\\n\\n' }}")
    lines.append("        {%- endif %}")
    lines.append("        {%- if message['content'] is string %}")
    lines.append("            {{- message['content']}}")
    lines.append("        {%- elif message['content'] | length > 0 %}")
    lines.append("            {%- for block in  message['content'] %}")
    lines.append("                {%- if block['type'] == 'text' %}")
    lines.append("                    {{- block['text'] }}")
    lines.append("                {%- else %}")
    lines.append(
        "                    {{- raise_exception('Only text chunks are supported in user message content.') }}"
    )
    lines.append("                {%- endif %}")
    lines.append("            {%- endfor %}")
    lines.append("        {%- else %}")
    lines.append("            {{- raise_exception('User message must have a string or a list of chunks in content') }}")
    lines.append("        {%- endif %}")
    lines.append("        {{- ' " + _END_INST + "' }}")
    if config.spm:
        # SentencePiece prefixes the assistant content with a space. A following user message has its own.
        lines.append("        {%- if loop.index < loop.length and loop_messages[loop.index]['role'] == 'assistant' %}")
        lines.append('            {{- " " }}')
        lines.append("        {%- endif %}")
    lines.append("")
    lines.append("    {#- Assistant messages supports text content or text chunks. #}")
    lines.append("    {%- elif message['role'] == 'assistant' %}")
    if config.use_generation_blocks:
        lines.append(_GENERATION_START)
    lines.append("        {%- if message['content'] is string and message['content'] != '' %}")
    lines.append("            {{- message['content'] }}")
    lines.append("        {%- elif message['content'] | length > 0 %}")
    lines.append("            {%- for block in message['content'] %}")
    lines.append("                {%- if block['type'] == 'text' %}")
    lines.append("                    {{- block['text'] }}")
    lines.append("                {%- else %}")
    lines.append(
        "                    {{- raise_exception('Only text chunks are supported in assistant message contents.') }}"
    )
    lines.append("                {%- endif %}")
    lines.append("            {%- endfor %}")
    lines.append("            {#- End of sequence token for each assistant messages. #}")
    lines.append("        {%- else %}")
    lines.append("            {{- raise_exception('Assistant message content must be non-empty.') }}")
    lines.append("        {%- endif %}")
    lines.append("        {{- " + config.eos_expr + "}}")
    if config.use_generation_blocks:
        lines.append(_GENERATION_END)
    lines.append("")
    lines.append("")
    lines.append("    {#- Raise exception for unsupported roles. #}")
    lines.append("    {%- else %}")
    lines.append(
        "        {{- raise_exception('Only user and assistant roles are supported, got ' ~ message['role'] ~ '.') }}"
    )
    lines.append("    {%- endif %}")
    lines.append("{%- endfor %}")

    return "\n".join(lines) + "\n"


def build_chat_template(config: TemplateConfig) -> str:
    r"""Generate a complete chat template based on configuration.

    Args:
        config: Template configuration specifying version and features.

    Returns:
        The complete Jinja2 template as a string.

    Examples:
        >>> config = TemplateConfig(version=TokenizerVersion.v3, image_support=True, use_special_token_variables=True)
        >>> template = build_chat_template(config)
        >>> "bos_token" in template
        True
    """
    if config.version == TokenizerVersion.v1:
        return _generate_v1_template(config)

    parts = []
    parts.append(_generate_header(config))
    parts.append(_generate_system_prompt_handling(config))
    parts.append(_generate_available_tools_definition(config))

    macros = _generate_macros(config)
    if macros:
        parts.append(macros)

    parts.append(_generate_message_aggregation(config))
    if config.version < TokenizerVersion.v7:
        parts.append(_generate_alternation_check(config))
    parts.append("")
    parts.append(_generate_message_loop(config))
    parts.append("")

    return "\n".join(parts)
