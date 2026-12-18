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
from tests.integration.expected_results import assert_public_success, load_expected_success
from tests.integration.tokenizer_configurations import TokenizerConfiguration
from tests.utils.tokenized import decode_keep

_UNREACHABLE_MEDIA_URL_PREFIXES = ("https://nonexistent.invalid/", "file:///nonexistent/")


def _replace_media_with_urls(
    request: ChatCompletionRequest[ChatMessage], *, url_prefix: str
) -> ChatCompletionRequest[ChatMessage] | None:
    replaced = False
    for message in request.messages:
        content = getattr(message, "content", None)
        if not isinstance(content, list):
            continue
        allowed = message._allowed_content_chunks
        for idx, chunk in enumerate(content):
            if isinstance(chunk, (ImageChunk, ImageURLChunk)) and ImageURLChunk in allowed:
                content[idx] = ImageURLChunk(image_url=ImageURL(url=f"{url_prefix}image-{idx}.png"))
                replaced = True
            elif isinstance(chunk, (AudioChunk, AudioURLChunk)) and AudioURLChunk in allowed:
                content[idx] = AudioURLChunk(audio_url=AudioURL(url=f"{url_prefix}audio-{idx}.wav"))
                replaced = True
    return request if replaced else None


def encode_and_expect_error(
    *,
    case: PublicChatErrorCase,
    public_tokenizer: Callable[[TokenizerConfiguration], MistralTokenizer],
    media_encoding_policy: MediaEncodingPolicy = MediaEncodingPolicy.TOKENIZED,
) -> None:
    r"""Encode a fresh public chat request and assert its expected error.

    Args:
        case: Error case pairing a recipe, tokenizer configuration and expectation.
        public_tokenizer: Session-cached loader for verified configurations.
        media_encoding_policy: Media encoding policy passed to `encode_chat_completion`.
    """
    request = case.recipe.build()
    tokenizer = public_tokenizer(case.configuration)
    with pytest.raises(expected_exception=case.expected_exception, match=case.message_pattern):
        tokenizer.encode_chat_completion(request=request, media_encoding_policy=media_encoding_policy)


def encode_and_verify(
    *,
    case: PublicChatSuccessCase,
    public_tokenizer: Callable[[TokenizerConfiguration], MistralTokenizer],
    media_encoding_policy: MediaEncodingPolicy = MediaEncodingPolicy.TOKENIZED,
) -> tuple[MistralTokenizer, Tokenized]:
    r"""Encode a fresh public chat request and check its reviewed full result.

    Under `MediaEncodingPolicy.PLACEHOLDER`, also verifies that rewriting any
    URL-allowed media chunks to unreachable ``https://`` and ``file://`` URLs
    produces the exact same placeholder result without triggering media I/O.

    Args:
        case: Success case pairing a recipe, tokenizer configuration and manifest.
        public_tokenizer: Session-cached loader for verified configurations.
        media_encoding_policy: Media encoding policy passed to `encode_chat_completion`.

    Returns:
        The loaded tokenizer and tokenized result for additional case-specific assertions.
    """
    request = case.recipe.build()
    tokenizer = public_tokenizer(case.configuration)
    tokenized = tokenizer.encode_chat_completion(request=request, media_encoding_policy=media_encoding_policy)
    decoded_text = decode_keep(tokenizer=tokenizer, tokenized=tokenized)
    expected = load_expected_success(
        case_id=case.case_id,
        tokenizer_configuration_id=case.configuration.configuration_id,
        media_encoding_policy=media_encoding_policy,
    )
    assert_public_success(expected=expected, tokenized=tokenized, decoded_text=decoded_text)
    if media_encoding_policy is MediaEncodingPolicy.PLACEHOLDER:
        for url_prefix in _UNREACHABLE_MEDIA_URL_PREFIXES:
            url_request = _replace_media_with_urls(case.recipe.build(), url_prefix=url_prefix)
            if url_request is None:
                break
            url_tokenized = tokenizer.encode_chat_completion(
                request=url_request, media_encoding_policy=media_encoding_policy
            )
            url_decoded = decode_keep(tokenizer=tokenizer, tokenized=url_tokenized)
            assert_public_success(expected=expected, tokenized=url_tokenized, decoded_text=url_decoded)
    return tokenizer, tokenized
