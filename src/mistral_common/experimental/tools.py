import json
from typing import Sequence

from mistral_common.experimental.utils import (
    _split_integer_list_by_value,
    _split_tokens_by_one_occurrence_control_token,
)
from mistral_common.protocol.instruct.tool_calls import FunctionCall, ToolCall
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy, Tokenizer, TokenizerVersion


class InvalidToolCallError(ValueError):
    r"""Raised when tool call tokens cannot be decoded into a valid tool call."""


class InvalidArgsToolCallError(InvalidToolCallError):
    r"""Raised when a tool call's arguments are invalid, e.g. not valid JSON."""


def _split_content_and_tool_calls(
    tokens: list[int], tool_call_token_id: int
) -> tuple[list[int], tuple[list[int], ...]]:
    r"""Split the content and tool calls from a list of tokens.

    The content is the first sequence of tokens that does not start with the
    tool call token ID. The tool calls are the remaining sequences, each
    starting with the tool call token ID.

    Args:
        tokens: The token IDs to split.
        tool_call_token_id: The token ID that indicates the start of a tool
            call.

    Returns:
        A tuple of (`content_tokens`, `tool_call_tokens`): the content token IDs
        and a tuple of per-tool-call token ID sequences. Both are empty when
        tokens is empty.
    """
    if not tokens:
        return [], ()

    maybe_content_and_tools_calls = _split_integer_list_by_value(tokens, tool_call_token_id)

    has_content = maybe_content_and_tools_calls[0][0] != tool_call_token_id
    if has_content:
        content_tokens = maybe_content_and_tools_calls[0]
        tools_calls_tokens = maybe_content_and_tools_calls[1:]
    else:
        content_tokens = []
        tools_calls_tokens = maybe_content_and_tools_calls

    return content_tokens, tools_calls_tokens


def _decode_tool_call_arguments(args_tokens: list[int], tokenizer: Tokenizer) -> str:
    r"""Decode and validate JSON object arguments for a v11+ tool call.

    Args:
        args_tokens: The token IDs representing the tool call arguments.
        tokenizer: The tokenizer to use for decoding.

    Returns:
        The validated arguments serialized as a JSON object string.

    Raises:
        InvalidArgsToolCallError: If the decoded arguments are not valid JSON or
            are not a JSON object.
    """
    decoded_args = tokenizer.decode(tokens=args_tokens, special_token_policy=SpecialTokenPolicy.IGNORE)
    try:
        arguments = json.loads(decoded_args)
    except (ValueError, RecursionError) as e:  # JSONDecodeError, an integer over the int digit limit, or deep nesting
        raise InvalidArgsToolCallError("Invalid tokenized tool call arguments.") from e

    if not isinstance(arguments, dict):
        raise InvalidArgsToolCallError("Invalid tool call arguments tokenization. Expected a dict.")

    return json.dumps(arguments)


def _decode_tool_calls_v2_up_to_v7(tool_call_tokens: list[int], tokenizer: Tokenizer) -> list[ToolCall]:
    r"""Decode a list of tool call tokens into a list of tool calls for tokenizer versions v2 to v7.

    Note:
        Expects the tool call tokens to be in the format:

        `[TOOL_CALLS][{"id": "call_id", "name": "name", "arguments": {"arg1": "value1", "arg2": "value2"}}, ...]`
        or

        `[TOOL_CALLS][{"name": "name", "arguments": {"arg1": "value1", "arg2": "value2"}}, ...]`

    Args:
        tool_call_tokens: The token IDs to decode.
        tokenizer: The tokenizer to use for decoding.

    Returns:
        The decoded tool calls.

    Raises:
        InvalidToolCallError: If the decoded payload is not valid JSON, not a JSON list,
            or contains an entry missing a string name or with a non-string id.
        InvalidArgsToolCallError: If a tool call's arguments are missing or not a dict.
    """
    tool_calls_list_string = tokenizer.decode(tool_call_tokens, special_token_policy=SpecialTokenPolicy.IGNORE)
    try:
        tool_calls_decoded_list = json.loads(tool_calls_list_string)
    except (ValueError, RecursionError) as e:  # JSONDecodeError, an integer over the int digit limit, or deep nesting
        raise InvalidToolCallError(
            "Invalid tool call tokenization. Expected a JSON list of tool calls.",
        ) from e

    if not isinstance(tool_calls_decoded_list, list):
        raise InvalidToolCallError("Invalid tool call tokenization. Expected a list of tool calls.")

    for tool_call in tool_calls_decoded_list:
        if not isinstance(tool_call, dict) or not isinstance(tool_call.get("name"), str):
            raise InvalidToolCallError("Invalid tool call tokenization. Expected a dict with a name.")
        if "id" in tool_call and not isinstance(tool_call["id"], str):
            raise InvalidToolCallError("Invalid tool call tokenization. Expected a string id.")
        if "arguments" not in tool_call or not isinstance(tool_call["arguments"], dict):
            raise InvalidArgsToolCallError("Invalid tool call arguments tokenization. Expected a dict.")

    return [
        ToolCall(
            id=tool_call.get("id", "null"),
            function=FunctionCall(name=tool_call["name"], arguments=tool_call["arguments"]),
        )
        for tool_call in tool_calls_decoded_list
    ]


def _decode_tool_call_v11_with_call_id(tool_call_tokens: list[int], tokenizer: Tokenizer) -> ToolCall:
    r"""Decode a list of tool call tokens into a tool call for tokenizer version v11 with call ID.

    Note:
        Expects the tool call tokens to be in the format:

        `[TOOL_CALLS]name[CALL_ID]call_id[ARGS]{"arg1": "value1", "arg2": "value2"}`

    Args:
        tool_call_tokens: The token IDs to decode.
        tokenizer: The tokenizer to use for decoding.

    Returns:
        The decoded tool call with its call ID.

    Raises:
        InvalidToolCallError: If [CALL_ID] or [ARGS] is missing or appears more than once.
        InvalidArgsToolCallError: If the arguments are not valid JSON or not a dict.
    """
    try:
        name, call_id_and_args = _split_tokens_by_one_occurrence_control_token(
            list_=tool_call_tokens, tokenizer=tokenizer, control_token="[CALL_ID]"
        )

        call_id, args = _split_tokens_by_one_occurrence_control_token(
            list_=call_id_and_args, tokenizer=tokenizer, control_token="[ARGS]"
        )
    except ValueError as e:
        raise InvalidToolCallError(str(e)) from e

    arguments = _decode_tool_call_arguments(args_tokens=args, tokenizer=tokenizer)
    return ToolCall(
        id=tokenizer.decode(tokens=call_id, special_token_policy=SpecialTokenPolicy.IGNORE),
        function=FunctionCall(
            name=tokenizer.decode(tokens=name, special_token_policy=SpecialTokenPolicy.IGNORE),
            arguments=arguments,
        ),
    )


def _decode_tool_call_v11(tool_call_tokens: list[int], tokenizer: Tokenizer) -> ToolCall:
    r"""Decode a list of tool call tokens into a tool call for tokenizer version v11 without call ID.

    Note:
        Expects the tool call tokens to be in the format:

        `[TOOL_CALLS]name[ARGS]{"arg1": "value1", "arg2": "value2"}`

    Args:
        tool_call_tokens: The token IDs to decode.
        tokenizer: The tokenizer to use for decoding.

    Returns:
        The decoded tool call.

    Raises:
        InvalidToolCallError: If [ARGS] is missing or appears more than once.
        InvalidArgsToolCallError: If the arguments are not valid JSON or not a dict.
    """
    try:
        name, args = _split_tokens_by_one_occurrence_control_token(
            list_=tool_call_tokens, tokenizer=tokenizer, control_token="[ARGS]"
        )
    except ValueError as e:
        raise InvalidToolCallError(str(e)) from e
    arguments = _decode_tool_call_arguments(args_tokens=args, tokenizer=tokenizer)
    return ToolCall(
        function=FunctionCall(
            name=tokenizer.decode(tokens=name, special_token_policy=SpecialTokenPolicy.IGNORE),
            arguments=arguments,
        ),
    )


def _decode_tool_calls(tool_call_tokens: Sequence[list[int]], tokenizer: Tokenizer) -> list[ToolCall]:
    r"""Decode a list of tool call tokens into a list of tool calls.

    Dispatches to the version-specific decoder.

    Note:
        Each list of tool call tokens is expected to be in the format:
        - v2 to v7: `[TOOL_CALLS][{"name": "name", "arguments": {"arg1": "value1", "arg2": "value2"}}, ...]`
        - v11+ without call ID: `[TOOL_CALLS]name[ARGS]{"arg1": "value1", "arg2": "value2"}`
        - v11+ with call ID: `[TOOL_CALLS]name[CALL_ID]call_id[ARGS]{"arg1": "value1", "arg2": "value2"}`

    Args:
        tool_call_tokens: A list of tool call token ID lists, one per tool call.
        tokenizer: The tokenizer to use for decoding.

    Returns:
        The list of decoded tool calls.

    Raises:
        ValueError: If the tokenizer version is v1 (no tool call support).
        InvalidToolCallError: If a tool call cannot be decoded for the tokenizer version.
    """
    tools_calls = []
    for tool_call in tool_call_tokens:
        if not tokenizer.version.has_tools:
            raise ValueError("Tool calls are not supported for tokenizer version v1.")
        elif tokenizer.version.uses_pre_v11_tool_format:
            tools_calls.extend(_decode_tool_calls_v2_up_to_v7(tool_call, tokenizer))
        elif tokenizer.version == TokenizerVersion.v11 and tokenizer.get_special_token("[CALL_ID]") in tool_call:
            tools_calls.append(_decode_tool_call_v11_with_call_id(tool_call, tokenizer))
        else:
            tools_calls.append(_decode_tool_call_v11(tool_call, tokenizer))

    return tools_calls
