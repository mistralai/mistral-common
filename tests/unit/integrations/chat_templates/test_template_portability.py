import re
from typing import TYPE_CHECKING, Any

import pytest

from mistral_common.integrations.chat_templates.template_generator import TemplateConfig, build_chat_template
from mistral_common.protocol.instruct.request import ReasoningEffort
from mistral_common.tokens.tokenizers.base import TokenizerVersion

if TYPE_CHECKING:
    import minijinja
else:
    minijinja = pytest.importorskip("minijinja")

_REASONING_EFFORT_VALUES = tuple(str(effort) for effort in ReasoningEffort)

_RENDER_MESSAGES: list[dict[str, Any]] = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "answer", "reasoning_content": "trace"},
    {"role": "user", "content": "again"},
    {"role": "assistant", "content": "done"},
]
_RENDER_TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {"name": "f", "description": None, "parameters": {"type": "object"}}},
    {"function": {"name": "g"}},
]


def _model_settings_kwargs(version: TokenizerVersion) -> dict[str, frozenset[str] | tuple[str, ...] | str]:
    r"""Model settings arguments required when `version` supports model settings.

    Args:
        version: The tokenizer version to check.

    Returns:
        Keyword arguments enabling both model settings fields for v15+, else an empty dict.
    """
    if version.supports_model_settings:
        return {
            "model_settings_fields": frozenset({"reasoning_effort", "json_schema"}),
            "reasoning_effort_values": _REASONING_EFFORT_VALUES,
            "reasoning_effort_default": "none",
        }
    return {}


def _configs_for_version(version: TokenizerVersion) -> list[TemplateConfig]:
    r"""Build every feature variant of `version` that changes the generated template.

    Args:
        version: The tokenizer version to build variants for.

    Returns:
        One `TemplateConfig` per supported feature combination for `version`.
    """
    settings = _model_settings_kwargs(version)

    def make(**kwargs: bool) -> TemplateConfig:
        return TemplateConfig(version=version, **settings, **kwargs)  # type: ignore[arg-type]

    configs = [make()]
    if version >= TokenizerVersion.v3:
        configs.append(make(image_support=True))
    if version >= TokenizerVersion.v7:
        configs.append(make(audio_support=True))
    if version >= TokenizerVersion.v13:
        configs.append(make(thinking_support=True))
    if version == TokenizerVersion.v11:
        configs.append(make(plain_thinking_support=True))
    if version < TokenizerVersion.v11:
        configs.append(make(spm=True))
        if version >= TokenizerVersion.v3:
            configs.append(make(spm=True, image_support=True))
    configs.append(make(use_special_token_variables=True))
    return configs


def _rewrite_generation_blocks(template: str) -> str:
    r"""Rewrite HF Transformers' `{% generation %}` blocks as scoped `{% with %}` blocks.

    minijinja has no `generation` tag. Like vLLM's Rust frontend, only the keywords are
    replaced, so the delimiters and their whitespace control are kept.

    Args:
        template: The chat template source.

    Returns:
        The template with each `generation`/`endgeneration` tag replaced by `with`/`endwith`.
    """
    return re.sub(r"(\{%[-+]?\s*)(end)?generation(\s*[-+]?%\})", r"\1\2with\3", template)


def _minijinja_env() -> "minijinja.Environment":
    r"""Build a minijinja environment in non-Python-compat mode, like HF Transformers.

    `pycompat=False` disables the Python-specific methods (e.g. `dict.get`) that
    minijinja otherwise tolerates, matching the non-Python Jinja runtimes the
    templates must support. The `raise_exception` global matches what HF registers.

    Returns:
        A minijinja `Environment` with `pycompat` disabled and `raise_exception` registered.
    """

    def raise_exception(message: str) -> None:
        raise minijinja.TemplateError(message)

    env = minijinja.Environment(pycompat=False)
    env.add_global("raise_exception", raise_exception)
    return env


@pytest.mark.parametrize("version", list(TokenizerVersion))
def test_generated_template_renders_under_minijinja(version: TokenizerVersion) -> None:
    # HF Transformers renders chat templates with a non-Python Jinja runtime (minijinja
    # in Rust with pycompat off), where Python-only constructs like `dict.get()` are
    # unknown methods. Rendering must succeed for every version and feature variant.
    env = _minijinja_env()
    for config in _configs_for_version(version):
        template = _rewrite_generation_blocks(build_chat_template(config))
        render_kwargs: dict[str, Any] = {
            "messages": _RENDER_MESSAGES,
            "tools": _RENDER_TOOLS,
            "response_format": {"type": "json_object"},
            "add_generation_prompt": False,
            "bos_token": "<s>",
            "eos_token": "</s>",
        }
        if config.version.supports_model_settings:
            render_kwargs["reasoning_effort"] = "low"
        rendered = env.render_str(template, **render_kwargs)
        assert rendered.startswith("<s>")


@pytest.mark.parametrize(
    ("version", "spm"),
    [
        (TokenizerVersion.v2, False),
        (TokenizerVersion.v2, True),
        (TokenizerVersion.v3, False),
        (TokenizerVersion.v3, True),
    ],
)
@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("", '"content": {}'),
        ("true", '"content": true'),
        ("false", '"content": false'),
        ("null", '"content": null'),
        ("4", '"content": 4'),
        ("3.14", '"content": 3.14'),
        ("nan", '"content": "nan"'),
        ("NaN", '"content": "NaN"'),
        ("inf", '"content": "inf"'),
        ("-inf", '"content": "-inf"'),
        ("hello", '"content": "hello"'),
        ('{"ok": true}', '"content": "{\\"ok\\": true}"'),
        ("[1, 2]", '"content": "[1, 2]"'),
    ],
)
def test_v2_v3_tool_result_parsing_under_minijinja(
    version: TokenizerVersion,
    spm: bool,
    content: str,
    expected: str,
) -> None:
    # minijinja with pycompat=False raises on `|int` / `|float` without explicit defaults
    # when given non-numeric strings, and turns non-finite floats into JSON `null`.
    env = _minijinja_env()
    config = TemplateConfig(version=version, spm=spm)
    template = _rewrite_generation_blocks(build_chat_template(config))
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
        {"role": "tool", "tool_call_id": "abc123def", "name": "check", "content": content},
        {"role": "assistant", "content": "Done"},
    ]
    rendered = env.render_str(
        template,
        messages=messages,
        tools=[{"type": "function", "function": {"name": "check", "parameters": {"type": "object"}}}],
        add_generation_prompt=False,
        bos_token="<s>",
        eos_token="</s>",
    )
    assert expected in rendered


@pytest.mark.parametrize("version", [v for v in TokenizerVersion if v >= TokenizerVersion.v13])
def test_tool_results_sorted_under_minijinja(version: TokenizerVersion) -> None:
    # Tool results are sorted by the order of their tool calls, and results with an unexpected,
    # duplicate or missing ID raise, in non-Python Jinja runtimes too.
    tool_calls = [
        {"id": call_id, "type": "function", "function": {"name": "f", "arguments": "{}"}}
        for call_id in ("123456789", "023456789")
    ]
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None, "tool_calls": tool_calls},
        {"role": "tool", "tool_call_id": "023456789", "content": "second"},
        {"role": "tool", "tool_call_id": "123456789", "content": "first"},
    ]
    env = _minijinja_env()
    for config in _configs_for_version(version):
        template = _rewrite_generation_blocks(build_chat_template(config))
        rendered = env.render_str(
            template, messages=messages, bos_token="<s>", eos_token="</s>", add_generation_prompt=False
        )
        assert rendered.index("first") < rendered.index("second")
        case_tool_calls = [
            {"id": call_id, "type": "function", "function": {"name": "f", "arguments": "{}"}}
            for call_id in ("abc123456", "ABC123456")
        ]
        case_messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "tool_calls": case_tool_calls},
            {"role": "tool", "tool_call_id": "ABC123456", "content": "second"},
            {"role": "tool", "tool_call_id": "abc123456", "content": "first"},
        ]
        case_rendered = env.render_str(
            template, messages=case_messages, bos_token="<s>", eos_token="</s>", add_generation_prompt=False
        )
        assert case_rendered.index("first") < case_rendered.index("second")
        for result_id, error in (("923456789", "Unexpected"), ("023456789", "Duplicate")):
            invalid_messages = [*messages[:3], {"role": "tool", "tool_call_id": result_id, "content": "first"}]
            with pytest.raises(minijinja.TemplateError, match=f"{error} tool call id in tool results"):
                env.render_str(
                    template, messages=invalid_messages, bos_token="<s>", eos_token="</s>", add_generation_prompt=False
                )
        alias_messages = [*messages[:2], {"role": "tool", "tool_call_id": None, "call_id": "123456789", "content": "a"}]
        rendered = env.render_str(
            template, messages=alias_messages, bos_token="<s>", eos_token="</s>", add_generation_prompt=False
        )
        assert "a[/TOOL_RESULTS]" in rendered
        with pytest.raises(minijinja.TemplateError, match="Tool message must have a call_id or tool_call_id"):
            env.render_str(
                template,
                messages=[*messages[:2], {"role": "tool", "content": "a"}],
                bos_token="<s>",
                eos_token="</s>",
                add_generation_prompt=False,
            )
        # Missing tool results (partial or zero) before a subsequent assistant turn raise under minijinja too,
        # while trailing unanswered tool calls at conversation end are preserved.
        for missing_messages in (
            [*messages[:3], {"role": "assistant", "content": "done"}],
            [*messages[:2], {"role": "user", "content": "skip"}, {"role": "assistant", "content": "done"}],
        ):
            with pytest.raises(minijinja.TemplateError, match="Not the same number of function calls and responses"):
                env.render_str(
                    template,
                    messages=missing_messages,
                    bos_token="<s>",
                    eos_token="</s>",
                    add_generation_prompt=False,
                )
        trailing_rendered = env.render_str(
            template, messages=messages[:3], bos_token="<s>", eos_token="</s>", add_generation_prompt=False
        )
        assert "second[/TOOL_RESULTS]" in trailing_rendered


def test_v15_tool_message_image_first_under_minijinja() -> None:
    r"""V15 tool-message trailing image reordering works under minijinja (pycompat=False)."""
    env = _minijinja_env()
    config = TemplateConfig(
        version=TokenizerVersion.v15,
        image_support=True,
        **_model_settings_kwargs(version=TokenizerVersion.v15),  # type: ignore[arg-type]
    )
    template = _rewrite_generation_blocks(build_chat_template(config=config))
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Use tool"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "123456789", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
        },
        {
            "role": "tool",
            "tool_call_id": "123456789",
            "content": [
                {"type": "text", "text": "part1"},
                {"type": "text", "text": "part2"},
                {"type": "image_url", "image_url": {"url": "http://example.com/img.png"}},
            ],
        },
    ]
    rendered = env.render_str(
        template,
        messages=messages,
        tools=[{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        bos_token="<s>",
        eos_token="</s>",
        add_generation_prompt=False,
    )
    assert "[TOOL_RESULTS][IMG]part1part2[/TOOL_RESULTS]" in rendered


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
    ],
)
def test_pre_v15_tool_text_chunks_under_minijinja(version: TokenizerVersion, spm: bool) -> None:
    env = _minijinja_env()
    template = _rewrite_generation_blocks(build_chat_template(config=TemplateConfig(version=version, spm=spm)))

    def render(tool: dict[str, Any]) -> str:
        messages = [
            {"role": "user", "content": "Check status"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "abc123def", "type": "function", "function": {"name": "check", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "abc123def", "name": "check", **tool},
        ]
        return str(env.render_str(template, messages=messages, bos_token="<s>", eos_token="</s>"))

    pairs: list[tuple[list[dict[str, str]], str]] = [
        (
            [{"type": "text", "text": "Sunny"}, {"type": "text", "text": ""}, {"type": "text", "text": "22C"}],
            "Sunny\n\n22C",
        ),
        ([], ""),
        ([{"type": "text", "text": ""}], ""),
        ([{"type": "text", "text": "4"}], "4"),
    ]
    for chunks, flattened in pairs:
        rendered = render(tool={"content": chunks})
        assert rendered == render(tool={"content": flattened})

    # Non-list values retain their previous rendering, including under minijinja.
    for content, expected in [(None, "none"), (7, "7"), (True, "true"), ({"key": "value"}, "key")]:
        rendered = render(tool={"content": content})
        result = rendered.split("[TOOL_RESULTS]", 1)[1].split("[/TOOL_RESULTS]", 1)[0]
        assert expected in result.lower(), (content, result)
    assert "[TOOL_RESULTS]" in render(tool={})

    invalid: list[Any] = [
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
        {"type": "text"},
        {"type": "text", "text": 3},
        {"text": "missing type"},
        "plain string",
        None,
    ]
    for chunk in invalid:
        with pytest.raises(minijinja.TemplateError, match="Only text chunks are supported in tool message content"):
            render(tool={"content": [chunk]})
