r"""Public chat workflow cases for the bundled SPM sample recipes.

Replaces the legacy serialized sample tests: each case builds a fresh
``ChatCompletionRequest`` from a Python recipe, encodes it through the
public ``encode_chat_completion`` entry point and compares the complete
token ids and decoded text against the reviewed manifest. Encode-rejection
cases construct the request first and then assert the project error raised
by the public call.
"""

from collections.abc import Callable

import pytest

from mistral_common.tokens.tokenizers.base import MediaEncodingPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from tests.integration.chat_cases import (
    SAMPLE_ERROR_CASES,
    SAMPLE_SUCCESS_CASES,
    PublicChatErrorCase,
    PublicChatSuccessCase,
)
from tests.integration.tokenizer_configurations import TokenizerConfiguration
from tests.integration.utils import encode_and_expect_error, encode_and_verify


@pytest.mark.parametrize(argnames="case", argvalues=SAMPLE_SUCCESS_CASES, ids=lambda case: case.case_id)
def test_public_chat_success(
    case: PublicChatSuccessCase,
    public_tokenizer: Callable[[TokenizerConfiguration], MistralTokenizer],
    media_encoding_policy: MediaEncodingPolicy,
) -> None:
    encode_and_verify(
        case=case,
        public_tokenizer=public_tokenizer,
        media_encoding_policy=media_encoding_policy,
    )


@pytest.mark.parametrize(argnames="case", argvalues=SAMPLE_ERROR_CASES, ids=lambda case: case.case_id)
def test_public_chat_rejection(
    case: PublicChatErrorCase,
    public_tokenizer: Callable[[TokenizerConfiguration], MistralTokenizer],
    media_encoding_policy: MediaEncodingPolicy,
) -> None:
    encode_and_expect_error(
        case=case,
        public_tokenizer=public_tokenizer,
        media_encoding_policy=media_encoding_policy,
    )
