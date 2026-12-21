r"""HuggingFace transformers/tokenizers utilities for chat template tests.

This module contains helpers that depend on `transformers` and
`tokenizers`.  General-purpose helpers live in `helpers.py`.
"""

import base64
import json
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeGuard

from tokenizers import Regex, decoders, pre_tokenizers, processors
from tokenizers import Tokenizer as HFTokenizer
from tokenizers.models import BPE
from transformers import AddedToken, PreTrainedTokenizerFast
from transformers.integrations.mistral.tokenizer import MistralConverter
from transformers.utils.chat_template_utils import render_jinja_template

from mistral_common.protocol.instruct.request import ChatCompletionRequest


def _to_openai_request(chat_request: ChatCompletionRequest, keep_name_for_tools: bool = False) -> dict[str, Any]:
    r"""Convert a ChatCompletionRequest to OpenAI format.

    Args:
        chat_request: The chat completion request to convert.
        keep_name_for_tools: If True, preserve tool message `name` fields
            that `to_openai` strips by default.

    Returns:
        OpenAI-format request dictionary.
    """
    openai_request = chat_request.to_openai()
    if keep_name_for_tools:
        for openai_message, chat_message in zip(openai_request["messages"], chat_request.messages):
            if chat_message.role == "tool":
                openai_message["name"] = chat_message.name
    return openai_request


def _model_settings_template_kwargs(openai_request: dict[str, Any]) -> dict[str, Any]:
    r"""Select model-settings inputs to forward as template variables."""
    template_kwargs: dict[str, Any] = {}
    reasoning_effort = openai_request.get("reasoning_effort")
    if reasoning_effort is not None:
        template_kwargs["reasoning_effort"] = reasoning_effort
    if "response_format" in openai_request:
        template_kwargs["response_format"] = openai_request["response_format"]
    return template_kwargs


def encode_transformers(
    chat_template: str, chat_request: ChatCompletionRequest, keep_name_for_tools: bool = False
) -> str:
    r"""Encode a chat request using the transformers render_jinja_template.

    Converts a ChatCompletionRequest to OpenAI format and renders through
    the HuggingFace transformers rendering pipeline.
    """
    openai_request = _to_openai_request(chat_request, keep_name_for_tools)
    return _render_via_transformers(chat_template, openai_request)


def encode_transformers_from_openai(chat_template: str, openai_request: dict[str, Any]) -> str:
    r"""Encode a raw OpenAI-format dict using the transformers render_jinja_template.

    Use this for tests with hand-crafted dicts (e.g., invalid input tests)
    that cannot be represented as a ChatCompletionRequest.
    """
    return _render_via_transformers(chat_template, openai_request)


@lru_cache(maxsize=4)
def _build_base_bpe(
    token_bytes_b64: tuple[str, ...], num_special: int
) -> tuple[MappingProxyType[str, int], tuple[tuple[str, str], ...]]:
    r"""Extract immutable base BPE token-to-ID mapping and merges from Tekken vocab bytes.

    Args:
        token_bytes_b64: Base64-encoded token byte strings from the Tekken vocabulary.
        num_special: Number of reserved special token slots offsetting regular token IDs.

    Returns:
        Immutable base vocab mapping (offset by `num_special`) and ordered BPE merge pairs.
    """
    bpe_ranks = {base64.b64decode(token_b64): rank + num_special for rank, token_b64 in enumerate(token_bytes_b64)}
    base_vocab, bpe_merges = MistralConverter._extract_merges(bpe_ranks)
    return MappingProxyType(base_vocab), tuple(bpe_merges)


def build_hf_tokenizer(tekken_path: Path, chat_template: str) -> PreTrainedTokenizerFast:
    r"""Build a `PreTrainedTokenizerFast` from a tekken.json file.

    Converts the Tekken BPE vocabulary to a HuggingFace tokenizers format,
    preserving the Tekkenizer's ID scheme: special tokens at IDs 0 to
    `num_special - 1`, regular BPE tokens at IDs `num_special` and above.

    All special tokens in the file are unconditionally registered as
    `AddedToken` objects, matching Tekkenizer behavior where every token
    in the special range is treated as special.

    .. note::

        TODO: The ID-offset conversion done here should be fixed upstream
        in transformers' `MistralConverter` so that it produces IDs matching
        the Tekkenizer natively. Until then, we apply the offset manually to
        ensure a fair token-level comparison.

    Args:
        tekken_path: Path to the tekken.json file.
        chat_template: Jinja chat template string to set on the tokenizer.

    Returns:
        A configured `PreTrainedTokenizerFast` with matching token IDs.
    """
    with open(tekken_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    pattern: str = data["config"]["pattern"]
    special_tokens_list: list[dict[str, Any]] = data["special_tokens"]
    num_special: int = data["config"]["default_num_special_tokens"]
    vocab_size: int = data["config"]["default_vocab_size"]
    inner_vocab_size = vocab_size - num_special
    vocab_entries: list[dict[str, Any]] = data["vocab"][:inner_vocab_size]

    token_bytes_b64 = tuple(entry["token_bytes"] for entry in vocab_entries)
    base_bpe_vocab, bpe_merges = _build_base_bpe(token_bytes_b64=token_bytes_b64, num_special=num_special)

    # Build BPE vocab with regular tokens at IDs num_special+ and special tokens at 0..num_special-1.
    # All special token slots (active and filler) must appear in the BPE vocab so the
    # HuggingFace tokenizer recognizes IDs 0 through num_special-1.
    bpe_vocab: dict[str, int] = {}
    defined_ids: set[int] = set()
    for st in special_tokens_list:
        bpe_vocab[st["token_str"]] = st["rank"]
        defined_ids.add(st["rank"])
    for i in range(num_special):
        if i not in defined_ids:
            bpe_vocab[f"<SPECIAL_{i}>"] = i
    bpe_vocab.update(base_bpe_vocab)

    # Create tokenizer with BPE model
    tokenizer = HFTokenizer(BPE(bpe_vocab, bpe_merges, fuse_unk=False))
    if hasattr(tokenizer.model, "ignore_merges"):
        tokenizer.model.ignore_merges = True

    # Set pre-tokenizer, decoder, and post-processor
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    # Register all special tokens in added_tokens_decoder, matching Tekkenizer
    # behavior where every token in the special range is treated as special.
    added_tokens_decoder: dict[int, AddedToken] = {}
    for st in special_tokens_list:
        added_tokens_decoder[st["rank"]] = AddedToken(st["token_str"], special=True, normalized=False)
    for i in range(num_special):
        if i not in defined_ids:
            added_tokens_decoder[i] = AddedToken(f"<SPECIAL_{i}>", special=True, normalized=False)

    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        added_tokens_decoder=added_tokens_decoder,
        bos_token="<s>",
        eos_token="</s>",
        chat_template=chat_template,
    )


def encode_hf_tokens(
    hf_tokenizer: PreTrainedTokenizerFast, chat_request: ChatCompletionRequest, keep_name_for_tools: bool = False
) -> list[int]:
    r"""Get token IDs from a standard HuggingFace tokenizer.

    Converts the `ChatCompletionRequest` to OpenAI format and encodes via
    `apply_chat_template(tokenize=True)`.

    Args:
        hf_tokenizer: A `PreTrainedTokenizerFast` instance.
        chat_request: The chat completion request to encode.
        keep_name_for_tools: If True, preserve tool message `name` fields.

    Returns:
        Token IDs produced by the HuggingFace tokenizer.
    """
    result = _apply_chat_template(hf_tokenizer, chat_request, keep_name_for_tools, return_dict=False)
    assert _is_token_ids(result), type(result)
    return result


def _is_token_ids(value: object) -> TypeGuard[list[int]]:
    r"""Check that `value` is a flat list of token IDs."""
    return isinstance(value, list) and all(isinstance(token_id, int) for token_id in value)


def encode_hf_assistant_tokens(
    hf_tokenizer: PreTrainedTokenizerFast, chat_request: ChatCompletionRequest, keep_name_for_tools: bool = False
) -> list[int]:
    r"""Get the token IDs a HuggingFace tokenizer masks as assistant tokens.

    Encodes via `apply_chat_template(return_assistant_tokens_mask=True)`, which masks the
    tokens rendered inside the template's `{% generation %}` blocks.

    Args:
        hf_tokenizer: A `PreTrainedTokenizerFast` instance.
        chat_request: The chat completion request to encode.
        keep_name_for_tools: If True, preserve tool message `name` fields.

    Returns:
        The masked token IDs, in order.
    """
    result = _apply_chat_template(
        hf_tokenizer, chat_request, keep_name_for_tools, return_dict=True, return_assistant_tokens_mask=True
    )
    return [token for token, mask in zip(result["input_ids"], result["assistant_masks"]) if mask]


def _apply_chat_template(
    hf_tokenizer: PreTrainedTokenizerFast,
    chat_request: ChatCompletionRequest,
    keep_name_for_tools: bool,
    **kwargs: Any,
) -> Any:
    r"""Tokenize a chat request with `apply_chat_template`, forwarding extra keyword arguments."""
    openai_request = _to_openai_request(chat_request, keep_name_for_tools)
    return hf_tokenizer.apply_chat_template(
        conversation=openai_request["messages"],
        tools=openai_request.get("tools", None),
        tokenize=True,
        padding=False,
        truncation=False,
        **_model_settings_template_kwargs(openai_request),
        **kwargs,
    )


def _render_via_transformers(chat_template: str, openai_request: dict[str, Any]) -> str:
    r"""Shared rendering logic for transformers-based encoding."""
    encoded = render_jinja_template(
        [openai_request["messages"]],
        tools=openai_request.get("tools", None),
        chat_template=chat_template,
        bos_token="<s>",
        eos_token="</s>",
        **_model_settings_template_kwargs(openai_request),
    )[0][0]
    assert isinstance(encoded, str), type(encoded)
    return encoded
