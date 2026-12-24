import json
import random
import string
from typing import Annotated, Any

import requests
from fastapi import APIRouter, Body, Depends, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import TypeAdapter

from mistral_common.exceptions import MistralCommonException
from mistral_common.experimental.app.models import (
    EngineBackend,
    OpenAIChatCompletionRequest,
    Settings,
    get_settings,
)
from mistral_common.experimental.think import _split_content_and_think_chunks
from mistral_common.experimental.tools import _decode_tool_calls, _split_content_and_tool_calls
from mistral_common.protocol.instruct.chunk import ContentChunk, TextChunk, ThinkChunk
from mistral_common.protocol.instruct.messages import AssistantMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.validator import _NULL_TOOL_CALL_ID
from mistral_common.tokens.tokenizers.base import MediaEncodingPolicy, SpecialTokenPolicy, Tokenized, TokenizerVersion
from mistral_common.tokens.tokenizers.instruct import InstructTokenizerV13

main_router = APIRouter(tags=["app"])
tokenize_router = APIRouter(prefix="/v1/tokenize", tags=["tokenizer", "tokenize"])
decode_router = APIRouter(prefix="/v1/detokenize", tags=["tokenizer", "detokenize"])

# What request conversion and tokenization raise when the request itself is at fault.
_REQUEST_ERRORS = (MistralCommonException, ValueError)


@main_router.get("/")
async def redirect_to_docs() -> RedirectResponse:
    r"""Redirect to the documentation."""
    return RedirectResponse(url="docs")


def _convert_openai_request(request: OpenAIChatCompletionRequest) -> tuple[ChatCompletionRequest, dict[str, Any]]:
    r"""Convert an OpenAI chat completion request to a Mistral one.

    Args:
        request: The request in OpenAI format.

    Returns:
        The converted request and the extra fields that were dropped from the OpenAI request.

    Raises:
        HTTPException: 400 if the request cannot be converted.
    """
    try:
        extra_fields = request.drop_extra_fields()
        return ChatCompletionRequest.from_openai(**request.model_dump()), extra_fields
    except _REQUEST_ERRORS as e:
        raise HTTPException(status_code=400, detail=str(e))


@tokenize_router.post("/")
def tokenize_request(
    request: ChatCompletionRequest | OpenAIChatCompletionRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> list[int]:
    r"""Tokenize a chat completion request.

    Args:
        request: The chat completion request, in Mistral or OpenAI format.
        settings: The app settings providing the tokenizer.

    Returns:
        The token IDs of the encoded request.

    Raises:
        HTTPException: 400 if the request cannot be converted from the OpenAI
            format, has no messages, or is rejected by the tokenizer.
    """
    if isinstance(request, OpenAIChatCompletionRequest):
        request = _convert_openai_request(request=request)[0]

    if request.messages == []:
        raise HTTPException(status_code=400, detail="Messages list cannot be empty.")

    try:
        tokenized = settings.tokenizer.encode_chat_completion(
            request=request,
            media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
        )
    except _REQUEST_ERRORS as e:
        raise HTTPException(status_code=400, detail=str(e))
    assert isinstance(tokenized, Tokenized), type(tokenized)
    return tokenized.tokens


@decode_router.post("/string")
def detokenize_to_string(
    settings: Annotated[Settings, Depends(get_settings)],
    tokens: list[int] = Body(default_factory=list),
    special_token_policy: SpecialTokenPolicy = Body(default=SpecialTokenPolicy.IGNORE),
) -> str:
    r"""Detokenize a list of tokens to a string.

    Args:
        tokens: The token IDs to detokenize. Must be non-empty.
        special_token_policy: The policy to use for special tokens
            (IGNORE, KEEP, or RAISE).
        settings: The app settings providing the tokenizer.

    Returns:
        The detokenized string.

    Raises:
        HTTPException: 400 if the tokens list is empty.
    """
    if len(tokens) == 0:
        raise HTTPException(status_code=400, detail="Tokens list cannot be empty.")
    try:
        return settings.tokenizer.decode(tokens, special_token_policy=special_token_policy)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@decode_router.post("/")
def detokenize_to_assistant_message(
    settings: Annotated[Settings, Depends(get_settings)],
    tokens: list[int] = Body(default_factory=list),
) -> AssistantMessage:
    r"""Detokenize a list of tokens to an assistant message.

    Parse tool calls from the tokens and extract content before the first
    tool call. Requires a tokenizer version > v1 for tool call parsing.

    Args:
        tokens: The token IDs to detokenize. Must be non-empty.
        settings: The app settings providing the tokenizer.

    Returns:
        The detokenized assistant message with content and tool calls.

    Raises:
        HTTPException: 400 if the tokens list is empty.
    """
    if len(tokens) == 0:
        raise HTTPException(status_code=400, detail="Tokens list cannot be empty.")

    if settings.tokenizer.instruct_tokenizer.tokenizer.version > TokenizerVersion.v1:
        content_tokens, tool_calls_tokens = _split_content_and_tool_calls(
            tokens, settings.tokenizer.instruct_tokenizer.tokenizer.get_special_token("[TOOL_CALLS]")
        )
    else:
        content_tokens, tool_calls_tokens = tokens, ()

    content: str | list[ContentChunk] | None = None

    if settings.tokenizer.instruct_tokenizer.tokenizer.version >= TokenizerVersion.v13:
        assert isinstance(settings.tokenizer.instruct_tokenizer, InstructTokenizerV13)

        begin_think = settings.tokenizer.instruct_tokenizer.BEGIN_THINK
        end_think = settings.tokenizer.instruct_tokenizer.END_THINK
    else:
        begin_think = end_think = None

    if begin_think is not None and end_think is not None:
        try:
            content_or_think_tokens = _split_content_and_think_chunks(content_tokens, begin_think, end_think)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        eos = settings.tokenizer.instruct_tokenizer.tokenizer.eos_id

        if content_or_think_tokens:
            content = [
                TextChunk(text=settings.tokenizer.decode(chunk, special_token_policy=SpecialTokenPolicy.IGNORE))
                if not is_think
                else ThinkChunk(
                    thinking=settings.tokenizer.decode(chunk, special_token_policy=SpecialTokenPolicy.IGNORE),
                )
                for chunk, is_think in content_or_think_tokens
                if chunk != [eos]  # Don't add a TextChunk with just the EOS token
            ]
            if len(content) == 1 and isinstance(content[0], TextChunk):
                content = content[0].text

    elif content_tokens:
        content = settings.tokenizer.decode(content_tokens, special_token_policy=SpecialTokenPolicy.IGNORE)

    if tool_calls_tokens:
        try:
            tool_calls = _decode_tool_calls(tool_calls_tokens, settings.tokenizer.instruct_tokenizer.tokenizer)
        except (ValueError, json.JSONDecodeError) as e:
            raise HTTPException(status_code=400, detail=str(e))
    else:
        tool_calls = None

    has_eos = tokens[-1] == settings.tokenizer.instruct_tokenizer.tokenizer.eos_id

    return AssistantMessage(content=content, tool_calls=tool_calls, prefix=not has_eos)


def _set_missing_tool_call_ids(message: AssistantMessage) -> None:
    r"""Give an ID to every tool call that was generated without one.

    From v13 on, the model does not generate tool call IDs, but the next request
    needs them to pair each tool result with its tool call.

    Args:
        message: The generated message, updated in place.
    """
    for tool_call in message.tool_calls or []:
        if tool_call.id == _NULL_TOOL_CALL_ID:
            tool_call.id = "".join(random.choices(string.ascii_letters + string.digits, k=9))


@main_router.post("/v1/chat/completions", tags=["chat", "completions"])
def generate(
    request: ChatCompletionRequest | OpenAIChatCompletionRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> AssistantMessage:
    r"""Generate a chat completion by proxying to the configured engine.

    The request is validated and tokenized locally, then forwarded to the
    engine, and the returned tokens are detokenized into an assistant message.
    Tool calls that the model generated without an ID receive a random one.
    If an API key is set, it is sent to the engine as a bearer token.

    Args:
        request: The chat completion request, in Mistral or OpenAI format.
        settings: The settings for the Mistral-common API, providing the
            tokenizer and engine configuration.

    Returns:
        The generated assistant message.

    Raises:
        HTTPException: 400 on invalid request or empty messages; 502 if the
            engine fails.
    """
    extra_fields: dict[str, Any] = {}
    if isinstance(request, OpenAIChatCompletionRequest):
        request, extra_fields = _convert_openai_request(request=request)
    tokens_ids = tokenize_request(request=request, settings=settings)

    exclude_fields = {"messages", "tools"}

    request_json = request.model_dump()
    # llama.cpp reads the sampling seed from `seed` and ignores `random_seed`.
    request_json["seed"] = request_json.pop("random_seed")
    request_json.update(extra_fields)

    request_json = {k: v for k, v in request_json.items() if k not in exclude_fields}

    if request_json.get("stream", False):
        raise HTTPException(status_code=400, detail="Streaming is not supported.")

    try:
        if settings.engine_backend == EngineBackend.llama_cpp:
            response = requests.post(
                f"{settings.engine_url}/completions",
                json={
                    "prompt": tokens_ids,
                    "return_tokens": True,
                    **request_json,
                },
                headers={"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else None,
                timeout=settings.timeout,
            )
        else:
            raise ValueError(f"Unsupported engine backend: {settings.engine_backend}")
    except requests.exceptions.Timeout:
        raise HTTPException(status_code=504, detail="Timeout")
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=500, detail=str(e))

    if response.status_code != 200:
        raise HTTPException(status_code=response.status_code, detail=response.text)

    try:
        tokens = TypeAdapter(list[int]).validate_python(response.json()["tokens"], strict=True)
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(status_code=502, detail=f"Engine returned an invalid response: {e!r}")
    message = detokenize_to_assistant_message(settings=settings, tokens=tokens)
    _set_missing_tool_call_ids(message=message)
    return message
