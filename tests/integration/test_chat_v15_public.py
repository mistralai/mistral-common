r"""Public chat workflow cases for pinned and synthetic v15 configurations."""

from collections.abc import Callable

import pytest

from mistral_common.tokens.tokenizers.base import MediaEncodingPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from tests.integration.chat_cases import PublicChatErrorCase, PublicChatSuccessCase
from tests.integration.chat_v15_cases import V15_ERROR_CASES, V15_SUCCESS_CASES
from tests.integration.tokenizer_configurations import TokenizerConfiguration
from tests.integration.utils import encode_and_expect_error, encode_and_verify


@pytest.mark.parametrize(argnames="case", argvalues=V15_SUCCESS_CASES, ids=lambda case: case.case_id)
def test_public_chat_v15_success(
    case: PublicChatSuccessCase,
    public_tokenizer: Callable[[TokenizerConfiguration], MistralTokenizer],
    media_encoding_policy: MediaEncodingPolicy,
) -> None:
    encode_and_verify(
        case=case,
        public_tokenizer=public_tokenizer,
        media_encoding_policy=media_encoding_policy,
    )


@pytest.mark.parametrize(argnames="case", argvalues=V15_ERROR_CASES, ids=lambda case: case.case_id)
def test_public_chat_v15_error(
    case: PublicChatErrorCase,
    public_tokenizer: Callable[[TokenizerConfiguration], MistralTokenizer],
    media_encoding_policy: MediaEncodingPolicy,
) -> None:
    encode_and_expect_error(
        case=case,
        public_tokenizer=public_tokenizer,
        media_encoding_policy=media_encoding_policy,
    )
