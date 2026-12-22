r"""Public chat workflow cases for bundled v3 multimodal configurations.

Each paired row encodes both requests through the public entry point,
compares each complete result against its reviewed manifest, and only then
asserts the retained cross-output relation. Image and ordering rows compare
their complete outputs against reviewed manifests and keep the legacy
image-span and placement relations as additional assertions.
"""

from collections.abc import Callable

import pytest

from mistral_common.tokens.tokenizers.base import MediaEncodingPolicy
from mistral_common.tokens.tokenizers.image import SpecialImageIDs
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from tests.integration.chat_cases import PublicChatSuccessCase
from tests.integration.chat_v3_cases import (
    AGREEMENT_PAIRS,
    IMAGE_CASES,
    LEADING_IMAGE_CASE,
    MULTI_IMAGE_ORDER_CASES,
    SWAP_PAIRS,
    TRAILING_IMAGE_CASE,
    V3_REVERSED_RESULTS_CASE,
    PairedChatCase,
    TokenRelation,
)
from tests.integration.tokenizer_configurations import TokenizerConfiguration
from tests.integration.utils import encode_and_verify


@pytest.mark.parametrize(
    argnames="pair",
    argvalues=(*AGREEMENT_PAIRS, *SWAP_PAIRS),
    ids=lambda pair: pair.pair_id,
)
def test_public_chat_pair(
    pair: PairedChatCase,
    public_tokenizer: Callable[[TokenizerConfiguration], MistralTokenizer],
    media_encoding_policy: MediaEncodingPolicy,
) -> None:
    _, first = encode_and_verify(
        case=pair.first,
        public_tokenizer=public_tokenizer,
        media_encoding_policy=media_encoding_policy,
    )
    _, second = encode_and_verify(
        case=pair.second,
        public_tokenizer=public_tokenizer,
        media_encoding_policy=media_encoding_policy,
    )
    match pair.token_relation:
        case TokenRelation.EQUAL:
            assert first.tokens == second.tokens, f"Pair {pair.pair_id!r}: expected equal token sequences"
        case TokenRelation.DIFFERENT:
            assert first.tokens != second.tokens, f"Pair {pair.pair_id!r}: expected different token sequences"


@pytest.mark.parametrize(argnames="case", argvalues=IMAGE_CASES, ids=lambda case: case.case_id)
def test_public_chat_image_case(
    case: PublicChatSuccessCase,
    public_tokenizer: Callable[[TokenizerConfiguration], MistralTokenizer],
    media_encoding_policy: MediaEncodingPolicy,
) -> None:
    encode_and_verify(
        case=case,
        public_tokenizer=public_tokenizer,
        media_encoding_policy=media_encoding_policy,
    )


def _image_tokens(width: int, height: int, special_ids: SpecialImageIDs) -> list[int]:
    image_tokens = ([special_ids.img] * width + [special_ids.img_break]) * height
    image_tokens[-1] = special_ids.img_end
    return image_tokens


def _image_tokenizer_spans(tokens: list[int], special_ids: SpecialImageIDs) -> list[list[int]]:
    spans: list[list[int]] = []
    start_idx: int | None = None
    for idx, token in enumerate(tokens):
        if start_idx is None:
            if token == special_ids.img:
                start_idx = idx
        elif token == special_ids.img_end:
            spans.append(tokens[start_idx : idx + 1])
            start_idx = None
    return spans


def _patch2_special_ids(tokenizer: MistralTokenizer) -> SpecialImageIDs:
    image_encoder = tokenizer.instruct_tokenizer.image_encoder
    assert image_encoder is not None
    return image_encoder.special_ids


@pytest.mark.parametrize(argnames="case", argvalues=MULTI_IMAGE_ORDER_CASES, ids=lambda case: case.case_id)
def test_public_chat_multi_image_order(
    case: PublicChatSuccessCase,
    public_tokenizer: Callable[[TokenizerConfiguration], MistralTokenizer],
    media_encoding_policy: MediaEncodingPolicy,
) -> None:
    tokenizer, tokenized = encode_and_verify(
        case=case,
        public_tokenizer=public_tokenizer,
        media_encoding_policy=media_encoding_policy,
    )
    special_ids = _patch2_special_ids(tokenizer=tokenizer)
    if media_encoding_policy is MediaEncodingPolicy.TOKENIZED:
        assert _image_tokenizer_spans(tokens=tokenized.tokens, special_ids=special_ids) == [
            _image_tokens(width=2, height=2, special_ids=special_ids),
            _image_tokens(width=3, height=2, special_ids=special_ids),
        ]
    else:
        media_tokens = [
            token
            for token in tokenized.tokens
            if token in (special_ids.img, special_ids.img_break, special_ids.img_end)
        ]
        assert media_tokens == [special_ids.img, special_ids.img]


@pytest.mark.parametrize(
    argnames="case",
    argvalues=(TRAILING_IMAGE_CASE, LEADING_IMAGE_CASE),
    ids=lambda case: case.case_id,
)
def test_public_chat_single_image_precedes_text(
    case: PublicChatSuccessCase,
    public_tokenizer: Callable[[TokenizerConfiguration], MistralTokenizer],
    media_encoding_policy: MediaEncodingPolicy,
) -> None:
    tokenizer, tokenized = encode_and_verify(
        case=case,
        public_tokenizer=public_tokenizer,
        media_encoding_policy=media_encoding_policy,
    )
    special_ids = _patch2_special_ids(tokenizer=tokenizer)
    if media_encoding_policy is MediaEncodingPolicy.TOKENIZED:
        assert _image_tokenizer_spans(tokens=tokenized.tokens, special_ids=special_ids) == [
            _image_tokens(width=2, height=2, special_ids=special_ids)
        ]
    else:
        media_tokens = [
            token
            for token in tokenized.tokens
            if token in (special_ids.img, special_ids.img_break, special_ids.img_end)
        ]
        assert media_tokens == [special_ids.img]
    x_token = tokenizer.instruct_tokenizer.tokenizer.encode(s="x", bos=False, eos=False)[0]
    assert tokenized.tokens.index(special_ids.img) < tokenized.tokens.index(x_token)


def test_public_chat_v3_reversed_results(
    public_tokenizer: Callable[[TokenizerConfiguration], MistralTokenizer],
    media_encoding_policy: MediaEncodingPolicy,
) -> None:
    encode_and_verify(
        case=V3_REVERSED_RESULTS_CASE,
        public_tokenizer=public_tokenizer,
        media_encoding_policy=media_encoding_policy,
    )
