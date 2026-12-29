r"""Direct formatting tests for the bundled v1 instruct tokenizer."""

from collections.abc import Callable
from functools import partial

import pytest

from mistral_common.exceptions import TokenizerException
from mistral_common.protocol.instruct.messages import ChatMessage
from mistral_common.protocol.instruct.request import InstructRequest
from mistral_common.protocol.instruct.tool_calls import Tool
from mistral_common.tokens.tokenizers.base import InstructTokenizer, MediaEncodingPolicy, Tokenized
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from tests.unit.tokens.tokenizers.instruct.request_builders import (
    build_assistant_tool_calls_request,
    build_empty_assistant_request,
    build_normal_request,
    build_prefixed_final_message_request,
    build_system_message_multiturn_request,
    build_system_message_prefixed_final_request,
    build_system_message_request,
    build_system_message_tools_multiturn_request,
    build_system_multiturn_request,
    build_system_singleturn_request,
    build_system_tools_multiturn_request,
    build_tool_message_request,
    build_tools_multiturn_request,
    build_tools_singleturn_request,
    build_trailing_spaces_assistant_request,
)
from tests.utils.tokenized import assert_tokenized_equal, decode_keep

# fmt: off
_NORMAL_TOKENS = [
    1, 733, 16289, 28793, 264, 733, 28748, 16289, 28793, 287, 2, 733, 16289, 28793, 277, 733, 28748, 16289, 28793, 281,
    2
]
_SYSTEM_SINGLETURN_TOKENS = [1, 733, 16289, 28793, 17121, 22526, 13, 13, 28708, 733, 28748, 16289, 28793]
_SYSTEM_MULTITURN_TOKENS = [
    1, 733, 16289, 28793, 17121, 22526, 13, 13, 28708, 733, 28748, 16289, 28793, 287, 2, 733, 16289, 28793, 277, 733,
    28748, 16289, 28793, 281, 2
]
_PREFIXED_FINAL_MESSAGE_TOKENS = [
    1, 733, 16289, 28793, 17121, 22526, 13, 13, 28708, 733, 28748, 16289, 28793, 287, 2, 733, 16289, 28793, 277, 733,
    28748, 16289, 28793, 281
]
_TOOLS_SINGLETURN_TOKENS = [1, 733, 16289, 28793, 264, 733, 28748, 16289, 28793]
_TRAILING_SPACES_KEPT_TOKENS = [1, 733, 16289, 28793, 264, 733, 28748, 16289, 28793, 287, 259, 2]
_PREFIX_TRAILING_SPACES_STRIPPED_TOKENS = [1, 733, 16289, 28793, 264, 733, 28748, 16289, 28793, 287]
# fmt: on

_NORMAL_EXPECTED = Tokenized(tokens=_NORMAL_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
_SYSTEM_SINGLETURN_EXPECTED = Tokenized(
    tokens=_SYSTEM_SINGLETURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SYSTEM_MULTITURN_EXPECTED = Tokenized(
    tokens=_SYSTEM_MULTITURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_PREFIXED_FINAL_MESSAGE_EXPECTED = Tokenized(
    tokens=_PREFIXED_FINAL_MESSAGE_TOKENS, prefix_ids=[281], media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TOOLS_SINGLETURN_EXPECTED = Tokenized(
    tokens=_TOOLS_SINGLETURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TRAILING_SPACES_KEPT_EXPECTED = Tokenized(
    tokens=_TRAILING_SPACES_KEPT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_PREFIX_TRAILING_SPACES_STRIPPED_EXPECTED = Tokenized(
    tokens=_PREFIX_TRAILING_SPACES_STRIPPED_TOKENS,
    prefix_ids=[287],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)

_NORMAL_TEXT = "<s>▁[INST]▁a▁[/INST]▁b</s>▁[INST]▁c▁[/INST]▁d</s>"
_SYSTEM_SINGLETURN_TEXT = "<s>▁[INST]▁SYSTEM<0x0A><0x0A>a▁[/INST]"
_SYSTEM_MULTITURN_TEXT = "<s>▁[INST]▁SYSTEM<0x0A><0x0A>a▁[/INST]▁b</s>▁[INST]▁c▁[/INST]▁d</s>"
_PREFIXED_FINAL_MESSAGE_TEXT = "<s>▁[INST]▁SYSTEM<0x0A><0x0A>a▁[/INST]▁b</s>▁[INST]▁c▁[/INST]▁d"
_TOOLS_SINGLETURN_TEXT = "<s>▁[INST]▁a▁[/INST]"
_TRAILING_SPACES_KEPT_TEXT = "<s>▁[INST]▁a▁[/INST]▁b▁▁</s>"
_PREFIX_TRAILING_SPACES_STRIPPED_TEXT = "<s>▁[INST]▁a▁[/INST]▁b"

_TOOLS_NOT_IMPLEMENTED_MESSAGE = r"^Tools not implemented for tokenizer V1$"
_SYSTEM_MESSAGE_NOT_IMPLEMENTED_MESSAGE = r"^System message encoding not implemented for InstructTokenizerV1$"


@pytest.fixture(scope="module")
def tokenizer() -> InstructTokenizer:
    r"""Provide the bundled v1 instruct tokenizer for formatting cases."""
    return MistralTokenizer.v1().instruct_tokenizer


@pytest.mark.parametrize(
    argnames="request_builder, expected, expected_text",
    argvalues=[
        pytest.param(partial(build_normal_request, settings=None), _NORMAL_EXPECTED, _NORMAL_TEXT, id="normal"),
        pytest.param(
            partial(build_system_singleturn_request, settings=None),
            _SYSTEM_SINGLETURN_EXPECTED,
            _SYSTEM_SINGLETURN_TEXT,
            id="system-singleturn",
        ),
        pytest.param(
            partial(build_system_multiturn_request, settings=None),
            _SYSTEM_MULTITURN_EXPECTED,
            _SYSTEM_MULTITURN_TEXT,
            id="system-multiturn",
        ),
        pytest.param(
            partial(build_prefixed_final_message_request, settings=None),
            _PREFIXED_FINAL_MESSAGE_EXPECTED,
            _PREFIXED_FINAL_MESSAGE_TEXT,
            id="prefixed-final-message",
        ),
        pytest.param(
            partial(build_tools_singleturn_request, settings=None),
            _TOOLS_SINGLETURN_EXPECTED,
            _TOOLS_SINGLETURN_TEXT,
            id="shared-tools-singleturn",
        ),
        pytest.param(
            partial(build_tools_multiturn_request, settings=None),
            _NORMAL_EXPECTED,
            _NORMAL_TEXT,
            id="shared-tools-multiturn",
        ),
        pytest.param(
            partial(build_system_tools_multiturn_request, settings=None),
            _SYSTEM_MULTITURN_EXPECTED,
            _SYSTEM_MULTITURN_TEXT,
            id="shared-system-tools-multiturn",
        ),
        pytest.param(
            partial(build_trailing_spaces_assistant_request, prefix=False, settings=None),
            _TRAILING_SPACES_KEPT_EXPECTED,
            _TRAILING_SPACES_KEPT_TEXT,
            id="shared-trailing-spaces-kept",
        ),
        pytest.param(
            partial(build_trailing_spaces_assistant_request, prefix=True, settings=None),
            _PREFIX_TRAILING_SPACES_STRIPPED_EXPECTED,
            _PREFIX_TRAILING_SPACES_STRIPPED_TEXT,
            id="shared-prefix-trailing-spaces-stripped",
        ),
    ],
)
def test_encode_instruct(
    tokenizer: InstructTokenizer,
    request_builder: Callable[[], InstructRequest[ChatMessage, Tool]],
    expected: Tokenized,
    expected_text: str,
) -> None:
    r"""Preserve the complete v1 instruct encoding for each request shape."""
    tokenized = tokenizer.encode_instruct(
        request=request_builder(), media_encoding_policy=MediaEncodingPolicy.TOKENIZED
    )
    assert_tokenized_equal(actual=tokenized, expected=expected)
    assert decode_keep(tokenizer=tokenizer, tokenized=tokenized) == expected_text


@pytest.mark.parametrize(
    argnames="request_builder, expected_exception, expected_message",
    argvalues=[
        pytest.param(
            partial(build_tool_message_request, settings=None),
            TokenizerException,
            _TOOLS_NOT_IMPLEMENTED_MESSAGE,
            id="tool-message",
        ),
        pytest.param(
            partial(build_assistant_tool_calls_request, settings=None),
            TokenizerException,
            _TOOLS_NOT_IMPLEMENTED_MESSAGE,
            id="assistant-tool-calls",
        ),
        pytest.param(partial(build_empty_assistant_request, settings=None), AssertionError, None, id="empty-assistant"),
        pytest.param(
            partial(build_system_message_request, settings=None),
            NotImplementedError,
            _SYSTEM_MESSAGE_NOT_IMPLEMENTED_MESSAGE,
            id="system-message",
        ),
        pytest.param(
            partial(build_system_message_multiturn_request, settings=None),
            NotImplementedError,
            _SYSTEM_MESSAGE_NOT_IMPLEMENTED_MESSAGE,
            id="system-message-multiturn",
        ),
        pytest.param(
            partial(build_system_message_prefixed_final_request, settings=None),
            NotImplementedError,
            _SYSTEM_MESSAGE_NOT_IMPLEMENTED_MESSAGE,
            id="system-message-prefixed-final",
        ),
        pytest.param(
            partial(build_system_message_tools_multiturn_request, settings=None),
            NotImplementedError,
            _SYSTEM_MESSAGE_NOT_IMPLEMENTED_MESSAGE,
            id="system-message-tools-multiturn",
        ),
    ],
)
def test_encode_instruct_rejected(
    tokenizer: InstructTokenizer,
    request_builder: Callable[[], InstructRequest[ChatMessage, Tool]],
    expected_exception: type[Exception],
    expected_message: str | None,
) -> None:
    r"""Preserve direct v1 exception types and specified messages."""
    request = request_builder()

    with pytest.raises(expected_exception=expected_exception, match=expected_message):
        tokenizer.encode_instruct(request=request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
