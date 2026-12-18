r"""Public chat workflow integration tests for `MediaEncodingPolicy.PLACEHOLDER`.

Derives expected placeholder token IDs and decoded text directly from the
reviewed `TOKENIZED` manifests for every registered public chat case, verifies
zero media I/O or decoding via `forbid_media_io`, and exercises unreachable
`https://` and `file://` media URLs across all multimodal cases.
"""

import re
from collections.abc import Callable

import pytest

from mistral_common.protocol.instruct.chunk import (
    AudioChunk,
    AudioURL,
    AudioURLChunk,
    ImageChunk,
    ImageURL,
    ImageURLChunk,
)
from mistral_common.protocol.instruct.messages import ChatMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.base import MediaEncodingPolicy, Tokenized
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from tests.integration.chat_cases import PublicChatErrorCase, PublicChatSuccessCase
from tests.integration.chat_registry import ALL_PUBLIC_CASES, ALL_SUCCESS_CASES
from tests.integration.expected_results import ExpectedSuccess, assert_public_success, load_expected_success
from tests.integration.tokenizer_configurations import TokenizerConfiguration
from tests.utils.tokenized import decode_keep

_IMAGE_SPAN_RE = re.compile(r"(?:\[IMG\]|\[IMG_BREAK\])+\[IMG_END\]")
_AUDIO_SPAN_RE = re.compile(r"\[BEGIN_AUDIO\](?:\[AUDIO\])+")

_ALL_ERROR_CASES: tuple[PublicChatErrorCase, ...] = tuple(
    case for case in ALL_PUBLIC_CASES if isinstance(case, PublicChatErrorCase)
)


def _has_url_replaceable_media(request: ChatCompletionRequest[ChatMessage]) -> bool:
    for message in request.messages:
        content = getattr(message, "content", None)
        if not isinstance(content, list):
            continue
        allowed = message._allowed_content_chunks
        if any(
            (isinstance(chunk, (ImageChunk, ImageURLChunk)) and ImageURLChunk in allowed)
            or (isinstance(chunk, (AudioChunk, AudioURLChunk)) and AudioURLChunk in allowed)
            for chunk in content
        ):
            return True
    return False


_MEDIA_SUCCESS_CASES: tuple[PublicChatSuccessCase, ...] = tuple(
    case for case in ALL_SUCCESS_CASES if _has_url_replaceable_media(case.recipe.build())
)


def _collapse_media_tokens(tokens: list[int], tokenizer: MistralTokenizer) -> list[int]:
    image_encoder = tokenizer.instruct_tokenizer.image_encoder
    audio_encoder = tokenizer.instruct_tokenizer.audio_encoder
    collapsed: list[int] = []
    idx = 0
    n = len(tokens)
    while idx < n:
        token = tokens[idx]
        if image_encoder is not None and token == image_encoder.special_ids.img:
            span_end = idx
            while span_end < n and tokens[span_end] in (
                image_encoder.special_ids.img,
                image_encoder.special_ids.img_break,
            ):
                span_end += 1
            if span_end < n and tokens[span_end] == image_encoder.special_ids.img_end:
                collapsed.append(image_encoder.special_ids.img)
                idx = span_end + 1
                continue
        if (
            audio_encoder is not None
            and token == audio_encoder.special_ids.begin_audio
            and idx + 1 < n
            and tokens[idx + 1] == audio_encoder.special_ids.audio
        ):
            span_end = idx + 1
            while span_end < n and tokens[span_end] == audio_encoder.special_ids.audio:
                span_end += 1
            collapsed.append(audio_encoder.special_ids.audio)
            idx = span_end
            continue
        collapsed.append(token)
        idx += 1
    return collapsed


def _expected_placeholder(case: PublicChatSuccessCase, tokenizer: MistralTokenizer) -> ExpectedSuccess:
    expected = load_expected_success(
        case_id=case.case_id,
        tokenizer_configuration_id=case.configuration.configuration_id,
    )
    collapsed_tokens = _collapse_media_tokens(expected.tokenized.tokens, tokenizer)
    collapsed_text = _AUDIO_SPAN_RE.sub("[AUDIO]", _IMAGE_SPAN_RE.sub("[IMG]", expected.decoded_text))
    return ExpectedSuccess(
        tokenized=Tokenized(tokens=collapsed_tokens, images=[], audios=[]),
        decoded_text=collapsed_text,
    )


def _replace_media_with_urls(
    request: ChatCompletionRequest[ChatMessage], *, url_prefix: str
) -> ChatCompletionRequest[ChatMessage]:
    for message in request.messages:
        content = getattr(message, "content", None)
        if not isinstance(content, list):
            continue
        allowed = message._allowed_content_chunks
        for idx, chunk in enumerate(content):
            if isinstance(chunk, (ImageChunk, ImageURLChunk)) and ImageURLChunk in allowed:
                content[idx] = ImageURLChunk(image_url=ImageURL(url=f"{url_prefix}image-{idx}.png"))
            elif isinstance(chunk, (AudioChunk, AudioURLChunk)) and AudioURLChunk in allowed:
                content[idx] = AudioURLChunk(audio_url=AudioURL(url=f"{url_prefix}audio-{idx}.wav"))
    return request


@pytest.mark.parametrize(argnames="case", argvalues=ALL_SUCCESS_CASES, ids=lambda case: case.case_id)
@pytest.mark.usefixtures("forbid_media_io")
def test_public_chat_placeholder_success(
    case: PublicChatSuccessCase,
    public_tokenizer: Callable[[TokenizerConfiguration], MistralTokenizer],
) -> None:
    r"""Encode every public chat success case in `PLACEHOLDER` mode with zero media I/O."""
    request = case.recipe.build()
    tokenizer = public_tokenizer(case.configuration)
    tokenized = tokenizer.encode_chat_completion(
        request=request,
        media_encoding_policy=MediaEncodingPolicy.PLACEHOLDER,
    )
    decoded_text = decode_keep(tokenizer=tokenizer, tokenized=tokenized)
    assert_public_success(
        expected=_expected_placeholder(case=case, tokenizer=tokenizer),
        tokenized=tokenized,
        decoded_text=decoded_text,
    )


@pytest.mark.parametrize(argnames="case", argvalues=_MEDIA_SUCCESS_CASES, ids=lambda case: case.case_id)
@pytest.mark.parametrize(
    argnames="url_prefix",
    argvalues=[
        pytest.param("https://nonexistent.invalid/", id="https"),
        pytest.param("file:///nonexistent/", id="file"),
    ],
)
@pytest.mark.usefixtures("forbid_media_io")
def test_public_chat_placeholder_media_urls_skip_io(
    case: PublicChatSuccessCase,
    url_prefix: str,
    public_tokenizer: Callable[[TokenizerConfiguration], MistralTokenizer],
) -> None:
    r"""Encode unreachable `https://` and `file://` media URLs in `PLACEHOLDER` mode without touching I/O."""
    request = _replace_media_with_urls(case.recipe.build(), url_prefix=url_prefix)
    tokenizer = public_tokenizer(case.configuration)
    tokenized = tokenizer.encode_chat_completion(
        request=request,
        media_encoding_policy=MediaEncodingPolicy.PLACEHOLDER,
    )
    decoded_text = decode_keep(tokenizer=tokenizer, tokenized=tokenized)
    assert_public_success(
        expected=_expected_placeholder(case=case, tokenizer=tokenizer),
        tokenized=tokenized,
        decoded_text=decoded_text,
    )


@pytest.mark.parametrize(argnames="case", argvalues=_ALL_ERROR_CASES, ids=lambda case: case.case_id)
@pytest.mark.usefixtures("forbid_media_io")
def test_public_chat_placeholder_rejection(
    case: PublicChatErrorCase,
    public_tokenizer: Callable[[TokenizerConfiguration], MistralTokenizer],
) -> None:
    r"""Preserve every public chat rejection case under `PLACEHOLDER` mode with zero media I/O."""
    request = case.recipe.build()
    tokenizer = public_tokenizer(case.configuration)
    with pytest.raises(expected_exception=case.expected_exception, match=case.message_pattern):
        tokenizer.encode_chat_completion(
            request=request,
            media_encoding_policy=MediaEncodingPolicy.PLACEHOLDER,
        )
