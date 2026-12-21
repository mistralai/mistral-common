import os.path
import warnings
from collections.abc import Callable, Generator
from typing import Any

import pytest

import mistral_common.deprecation
from mistral_common.deprecation import deprecated_import, warn_once
from mistral_common.protocol.instruct.messages import AssistantMessage, ChatMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest, InstructRequest
from mistral_common.tokens.tokenizers.base import MediaEncodingPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

_TRUNCATION_REMOVAL = "is deprecated and will be removed in 2.0.0. Truncate the conversation before encoding instead."
_CHAT_FIELD_WARNING = f"`ChatCompletionRequest.truncate_for_context_length` {_TRUNCATION_REMOVAL}"
_INSTRUCT_FIELD_WARNING = f"`InstructRequest.truncate_at_max_tokens` {_TRUNCATION_REMOVAL}"
_ENCODE_ARG_WARNING = f"`MistralTokenizer.encode_chat_completion(max_model_input_len=...)` {_TRUNCATION_REMOVAL}"

_MESSAGES: list[ChatMessage] = [
    UserMessage(content="first question " * 10),
    AssistantMessage(content="first answer " * 10),
    UserMessage(content="second question"),
]
_OPENAI_MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]


@pytest.fixture(autouse=True)
def _assert_warned_keys_are_cleared() -> Generator[None, None, None]:
    yield
    assert mistral_common.deprecation._warned_keys == set()


@pytest.fixture(autouse=True)
def _clear_warned_keys(
    _assert_warned_keys_are_cleared: None,
) -> Generator[None, None, None]:
    mistral_common.deprecation._warned_keys.clear()
    try:
        yield
    finally:
        mistral_common.deprecation._warned_keys.clear()


def test_deprecated_import_returns_correct_object() -> None:
    result = deprecated_import("old.module", "os.path", "join", "99.0")
    assert result is os.path.join


def test_deprecated_import_emits_deprecation_warning() -> None:
    with pytest.warns(DeprecationWarning, match=r"Importing join from old\.mod") as record:
        deprecated_import("old.mod", "os.path", "join", "99.0")

    assert len(record) == 1
    msg = str(record[0].message)
    assert "Use os.path.join instead" in msg
    assert "Will be removed in 99.0" in msg


def test_deprecated_import_warns_only_once() -> None:
    with pytest.warns(DeprecationWarning):
        deprecated_import("old.mod", "os.path", "join", "99.0")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        deprecated_import("old.mod", "os.path", "join", "99.0")

    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep_warnings == []


def test_deprecated_import_different_pairs_each_warn() -> None:
    pairs = [("pkg.a", "join"), ("pkg.b", "exists"), ("pkg.a", "exists"), ("pkg.b", "join")]
    for old_path, name in pairs:
        with pytest.warns(DeprecationWarning, match=name):
            deprecated_import(old_path, "os.path", name, "1.0")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for old_path, name in pairs:
            deprecated_import(old_path, "os.path", name, "1.0")

    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep_warnings == []


def test_deprecated_import_raises_attribute_error() -> None:
    with pytest.raises(AttributeError):
        deprecated_import("old", "os.path", "no_such_attr_xyz", "1.0")


def test_deprecated_import_raises_module_not_found_error() -> None:
    with pytest.raises(ModuleNotFoundError):
        deprecated_import("old", "no_such_module_xyz_abc", "Foo", "1.0")


def test_warn_once_emits_warning() -> None:
    with pytest.warns(DeprecationWarning, match="something broke"):
        warn_once("k1", "something broke", DeprecationWarning, stacklevel=2)


def test_warn_once_does_not_repeat() -> None:
    with pytest.warns(DeprecationWarning):
        warn_once("k1", "msg", DeprecationWarning, stacklevel=2)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_once("k1", "msg", DeprecationWarning, stacklevel=2)

    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep_warnings == []


def test_warn_once_different_keys_each_warn() -> None:
    with pytest.warns(DeprecationWarning, match="first"):
        warn_once("a", "first", DeprecationWarning, stacklevel=2)

    with pytest.warns(DeprecationWarning, match="second"):
        warn_once("b", "second", DeprecationWarning, stacklevel=2)


def _record_deprecation_warnings(call: Callable[[], Any]) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    for warning in caught:
        assert warning.category is DeprecationWarning
        assert warning.filename == __file__
    return [str(warning.message) for warning in caught]


@pytest.mark.parametrize(
    "build",
    [
        lambda: ChatCompletionRequest(messages=_MESSAGES, truncate_for_context_length=True),
        lambda: ChatCompletionRequest(messages=_MESSAGES, truncate_for_context_length=False),
        lambda: ChatCompletionRequest.model_validate(
            {"messages": _OPENAI_MESSAGES, "truncate_for_context_length": True}
        ),
        lambda: ChatCompletionRequest.from_openai(_OPENAI_MESSAGES, truncate_for_context_length=True),
        lambda: ChatCompletionRequest.from_openai(_OPENAI_MESSAGES, truncate_for_context_length=False),
    ],
    ids=["init_true", "init_false", "model_validate", "from_openai_true", "from_openai_false"],
)
def test_truncate_for_context_length_warns(build: Callable[[], Any]) -> None:
    assert _record_deprecation_warnings(build) == [_CHAT_FIELD_WARNING]


@pytest.mark.parametrize(
    "build",
    [
        lambda: InstructRequest(messages=_MESSAGES, truncate_at_max_tokens=10),
        lambda: InstructRequest(messages=_MESSAGES, truncate_at_max_tokens=None),
        lambda: InstructRequest.model_validate({"messages": _OPENAI_MESSAGES, "truncate_at_max_tokens": 10}),
    ],
    ids=["init_int", "init_none", "model_validate"],
)
def test_truncate_at_max_tokens_warns(build: Callable[[], Any]) -> None:
    assert _record_deprecation_warnings(build) == [_INSTRUCT_FIELD_WARNING]


def test_encode_chat_completion_max_model_input_len_warns_once_per_deprecated_name() -> None:
    tokenizer = MistralTokenizer.v7()
    full = tokenizer.encode_chat_completion(
        request=ChatCompletionRequest(messages=_MESSAGES),
        media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
    )
    budget = len(full.tokens) - 10

    def encode() -> Any:
        request = ChatCompletionRequest(messages=_MESSAGES, truncate_for_context_length=True)
        return tokenizer.encode_chat_completion(
            request=request,
            max_model_input_len=budget,
            media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
        )

    # One warning per deprecated name: building the InstructRequest internally does not warn.
    assert _record_deprecation_warnings(encode) == [_CHAT_FIELD_WARNING, _ENCODE_ARG_WARNING]

    # Warnings are emitted once per process, and truncation still applies.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        truncated = encode()
    assert len(truncated.tokens) < len(full.tokens)
    assert truncated.tokens[-4:] == full.tokens[-4:]


def test_no_truncation_warning_without_deprecated_arguments() -> None:
    tokenizer = MistralTokenizer.v7()

    def use_defaults() -> None:
        request = ChatCompletionRequest(messages=_MESSAGES)
        round_trip = ChatCompletionRequest.from_openai(**request.to_openai())
        ChatCompletionRequest.from_openai(_OPENAI_MESSAGES)
        InstructRequest(messages=_MESSAGES)
        tokenizer.encode_chat_completion(
            request=round_trip,
            media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
        )
        tokenizer.encode_chat_completion(
            request=request,
            max_model_input_len=None,
            media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
        )

    assert _record_deprecation_warnings(use_defaults) == []
