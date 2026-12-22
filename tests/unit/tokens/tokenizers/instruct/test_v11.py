r"""Direct formatting tests for the v11 instruct tokenizer."""

from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

from mistral_common.exceptions import InvalidMessageStructureException, TokenizerException
from mistral_common.protocol.instruct.messages import ChatMessage
from mistral_common.protocol.instruct.request import InstructRequest
from mistral_common.protocol.instruct.tool_calls import Tool
from mistral_common.tokens.tokenizers.audio import (
    Audio,
    AudioConfig,
    AudioEncoder,
    AudioSpectrogramConfig,
    SpecialAudioIDs,
)
from mistral_common.tokens.tokenizers.base import (
    MediaEncodingPolicy,
    SpecialTokens,
    Tokenized,
    TokenizerVersion,
)
from mistral_common.tokens.tokenizers.image import DATASET_MEAN, DATASET_STD, ImageConfig, ImageEncoder, SpecialImageIDs
from mistral_common.tokens.tokenizers.instruct import InstructTokenizerV11
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
from tests.unit.tokens.tokenizers.instruct.request_builders import (
    build_arbitrary_tool_call_id_request,
    build_assistant_list_content_request,
    build_assistant_think_request,
    build_assistant_tool_calls_request,
    build_audio_user_request,
    build_call_with_id_before_last_user_request,
    build_empty_assistant_request,
    build_empty_content_empty_calls_request,
    build_empty_content_no_calls_request,
    build_empty_content_one_call_request,
    build_image_user_request,
    build_multi_audio_user_request,
    build_multi_image_user_request,
    build_multiturn_audio_request,
    build_multiturn_image_request,
    build_non_ascii_call_arguments_request,
    build_none_content_empty_calls_request,
    build_none_content_no_calls_request,
    build_none_content_one_call_request,
    build_normal_request,
    build_one_call_without_id_request,
    build_prefixed_text_request,
    build_prefixed_tool_call_and_content_request,
    build_system_and_user_words_request,
    build_system_audio_request,
    build_system_list_content_request,
    build_system_message_multiturn_request,
    build_system_message_prefixed_final_request,
    build_system_message_request,
    build_system_message_tools_multiturn_request,
    build_system_then_audio_url_user_request,
    build_system_then_audio_user_request,
    build_system_tools_and_call_request,
    build_text_then_audio_user_request,
    build_text_then_image_user_request,
    build_tool_call_and_content_request,
    build_tool_calls_with_two_results_request,
    build_tool_message_request,
    build_tool_result_after_history_request,
    build_tools_multiturn_request,
    build_tools_singleturn_request,
    build_trailing_spaces_assistant_chunk_request,
    build_trailing_spaces_assistant_request,
    build_truncation_drop_by_chunk_1_request,
    build_truncation_drop_by_chunk_2_request,
    build_truncation_drop_first_assistant_request,
    build_truncation_full_convo_request,
    build_truncation_keep_sys_and_last_message_request,
    build_truncation_last_user_at_limit_request,
    build_truncation_last_user_one_over_request,
    build_truncation_last_user_too_long_request,
    build_truncation_start_with_assistant_request,
    build_truncation_system_prompt_too_long_request,
    build_two_calls_without_id_request,
    build_user_audio_url_request,
    build_user_image_url_request,
)
from tests.utils.special_tokens import get_special_tokens, quick_vocab
from tests.utils.tokenized import assert_tokenized_equal, decode_keep

# fmt: off
_ONE_CALL_WITHOUT_ID_TOKENS = [1, 3, 197, 4, 9, 197, 195, 197, 195, 197, 32, 134, 198, 208, 197, 198, 208, 197, 134, 2]
_PREFIXED_TEXT_TOKENS = [1, 3, 197, 4, 134, 198, 208, 197, 198, 208, 197, 134]
_PREFIXED_TEXT_PREFIX_IDS = [134, 198, 208, 197, 198, 208, 197, 134]
_TWO_CALLS_WITHOUT_ID_TOKENS = [
    1, 3, 197, 4, 9, 197, 195, 197, 195, 197, 32, 134, 198, 208, 197, 198, 208, 197, 134, 9, 198, 32, 134, 198, 208,
    217, 134, 2
]
_CALL_WITH_ID_BEFORE_LAST_USER_TOKENS = [
    1, 3, 197, 4, 9, 197, 195, 197, 195, 197, 33, 165, 166, 167, 32, 134, 198, 208, 197, 198, 208, 197, 134, 2, 3,
    199, 4
]
_NON_ASCII_CALL_ARGUMENTS_TOKENS = [
    1, 3, 197, 4, 9, 202, 32, 223, 134, 220, 134, 158, 132, 134, 295, 269, 134, 225, 2
]
# fmt: on

_ONE_CALL_WITHOUT_ID_EXPECTED = Tokenized(
    tokens=_ONE_CALL_WITHOUT_ID_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_PREFIXED_TEXT_EXPECTED = Tokenized(
    tokens=_PREFIXED_TEXT_TOKENS,
    prefix_ids=_PREFIXED_TEXT_PREFIX_IDS,
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_TWO_CALLS_WITHOUT_ID_EXPECTED = Tokenized(
    tokens=_TWO_CALLS_WITHOUT_ID_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_CALL_WITH_ID_BEFORE_LAST_USER_EXPECTED = Tokenized(
    tokens=_CALL_WITH_ID_BEFORE_LAST_USER_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_NON_ASCII_CALL_ARGUMENTS_EXPECTED = Tokenized(
    tokens=_NON_ASCII_CALL_ARGUMENTS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)

_ONE_CALL_WITHOUT_ID_TEXT = '<s>[INST]a[/INST][TOOL_CALLS]a_a_a[ARGS]"blabla"</s>'
_PREFIXED_TEXT_TEXT = '<s>[INST]a[/INST]"blabla"'
_TWO_CALLS_WITHOUT_ID_TEXT = '<s>[INST]a[/INST][TOOL_CALLS]a_a_a[ARGS]"blabla"[TOOL_CALLS]b[ARGS]"blu"</s>'
_CALL_WITH_ID_BEFORE_LAST_USER_TEXT = '<s>[INST]a[/INST][TOOL_CALLS]a_a_a[CALL_ID]ABC[ARGS]"blabla"</s>[INST]c[/INST]'
_NON_ASCII_CALL_ARGUMENTS_TEXT = '<s>[INST]a[/INST][TOOL_CALLS]f[ARGS]{"x": "é"}</s>'

# fmt: off
_NORMAL_TOKENS = [1, 3, 197, 4, 198, 2, 3, 199, 4, 200, 2]
_TOOLS_SINGLETURN_TOKENS = [
    1, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144,
    132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132, 134,
    216, 211, 211, 208, 149, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132,
    134, 149, 134, 144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225,
    193, 6, 3, 197, 4]
_TOOLS_MULTITURN_TOKENS = [
    1, 3, 197, 4, 198, 2, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211,
    210, 134, 144, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134,
    158, 132, 134, 216, 211, 211, 208, 149, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210,
    134, 158, 132, 134, 149, 134, 144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223,
    225, 225, 225, 144, 132, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210,
    134, 144, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158,
    132, 134, 216, 211, 211, 208, 150, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134,
    158, 132, 134, 150, 134, 144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225,
    225, 225, 193, 6, 3, 199, 4, 200, 2]
_SYSTEM_MESSAGE_TOKENS = [1, 17, 215, 18, 3, 197, 4]
_SYSTEM_MESSAGE_MULTITURN_TOKENS = [
    1, 17, 183, 189, 183, 184, 169, 177, 18, 3, 197, 4, 198, 2, 3, 199, 4, 200, 2
]
_SYSTEM_MESSAGE_PREFIXED_FINAL_TOKENS = [
    1, 17, 183, 189, 183, 184, 169, 177, 18, 3, 197, 4, 198, 2, 3, 199, 4, 200
]
_SYSTEM_MESSAGE_TOOLS_MULTITURN_TOKENS = [
    1, 17, 183, 189, 183, 184, 169, 177, 18, 3, 197, 4, 198, 2, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132,
    134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134,
    158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132, 134, 216, 211, 211, 208, 149, 134, 144, 132, 134, 200,
    201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132, 134, 149, 134, 144, 132, 134, 212, 197, 214,
    197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 193, 6, 3, 199, 4, 200, 2
]
_TOOL_MESSAGE_TOKENS = [1, 3, 197, 4, 7, 149, 150, 151, 152, 153, 154, 155, 156, 157, 19, 200, 8]
_ASSISTANT_TOOL_CALLS_TOKENS = [1, 3, 197, 4, 9, 198, 33, 149, 150, 151, 152, 153, 154, 155, 156, 157, 32, 223, 225, 2]
_ASSISTANT_LIST_CONTENT_TOKENS = [1, 3, 197, 4, 198, 2]
_TRAILING_SPACES_KEPT_TOKENS = [1, 3, 197, 4, 198, 132, 132, 2]
_PREFIX_TRAILING_SPACES_STRIPPED_TOKENS = [1, 3, 197, 4, 198]
_PREFIX_CHUNK_TRAILING_SPACES_KEPT_TOKENS = [1, 3, 197, 4, 198, 132, 132]
_SYSTEM_AND_USER_WORDS_TOKENS = [
    1, 17, 204, 201, 208, 208, 211, 132, 219, 211, 214, 208, 200, 18, 3, 203, 211, 211, 200, 132, 200, 197, 221, 4
]
_TRUNCATION_LAST_USER_AT_LIMIT_TOKENS = [1, 3, 197, 197, 197, 197, 197, 197, 197, 4]
_ARBITRARY_TOOL_CALL_ID_X_TOKENS = [1, 3, 197, 4, 9, 202, 33, 220, 32, 223, 225, 2, 7, 220, 19, 198, 8]
_ARBITRARY_TOOL_CALL_ID_CALL_ID_TOKENS = [
    1, 3, 197, 4, 9, 202, 33, 199, 197, 208, 208, 147, 205, 200, 145, 149, 32, 223, 225, 2, 7, 199, 197,
    208, 208, 147, 205, 200, 145, 149, 19, 198, 8
]
_SYSTEM_AUDIO_TOKENS = [
    1, 17, 183, 221, 215, 216, 201, 209, 132, 219, 205, 216, 204, 132, 199, 211, 210, 216, 201, 210, 216,
    25, 24, 24, 18, 3, 172, 201, 208, 208, 211, 4
]
_USER_AUDIO_URL_TOKENS = [
    1, 3, 172, 201, 214, 201, 132, 205, 215, 132, 199, 211, 210, 216, 201, 210, 216, 25, 24, 24, 4
]
_USER_IMAGE_URL_TOKENS = [
    1, 3, 10, 10, 12, 10, 10, 13, 172, 201, 214, 201, 132, 205, 215, 132, 199, 211, 210, 216, 201, 210, 216, 4
]
_TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_TOKENS = [
    1, 17, 197, 18, 17, 197, 18, 3, 198, 198, 198, 198, 198, 198, 198, 4
]
_TRUNCATION_DROP_FIRST_ASSISTANT_TOKENS = [
    1, 3, 198, 4, 3, 197, 4, 3, 197, 197, 197, 197, 197, 197, 197, 4
]
_TRUNCATION_START_WITH_ASSISTANT_TOKENS = [
    1, 198, 2, 3, 197, 4, 3, 197, 197, 197, 197, 197, 197, 197, 4
]
_TRUNCATION_DROP_BY_CHUNK_1_TOKENS = [1, 3, 197, 4, 198, 198, 198, 198, 198, 198, 198, 2]
_TRUNCATION_DROP_BY_CHUNK_2_TOKENS = [1, 3, 197, 197, 197, 197, 197, 197, 197, 4]
_TRUNCATION_FULL_CONVO_TOKENS = [
    1, 17, 197, 18, 3, 197, 4, 197, 2, 17, 198, 18, 3, 197, 4
]
_EMPTY_CONTENT_ONE_CALL_TOKENS = [1, 9, 216, 201, 215, 216, 195, 202, 210, 32, 223, 225]
_EMPTY_CONTENT_ONE_CALL_PREFIX_IDS = [9, 216, 201, 215, 216, 195, 202, 210, 32, 223, 225]
_NONE_CONTENT_ONE_CALL_TOKENS = [1, 9, 216, 201, 215, 216, 195, 202, 210, 32, 223, 225]
_NONE_CONTENT_ONE_CALL_PREFIX_IDS = [9, 216, 201, 215, 216, 195, 202, 210, 32, 223, 225]
_PREFIXED_TOOL_CALL_AND_CONTENT_TOKENS = [
    1, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211,
    210, 134, 144, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210,
    197, 209, 201, 134, 158, 132, 134, 216, 149, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205,
    212, 216, 205, 211, 210, 134, 158, 132, 134, 134, 144, 132, 134, 212, 197, 214, 197, 209, 201,
    216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 144, 132, 223, 134, 216, 221, 212, 201,
    134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144, 132, 134, 202, 217, 210,
    199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132, 134, 216,
    150, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132,
    134, 134, 144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223,
    225, 225, 225, 193, 6, 3, 197, 4, 198, 149, 198, 150, 9, 216, 149, 33, 148, 148, 148, 148, 148,
    148, 148, 148, 148, 32, 223, 225, 9, 216, 150, 33, 149, 149, 149, 149, 149, 149, 149, 149, 149,
    32, 223, 225
]
_PREFIXED_TOOL_CALL_AND_CONTENT_PREFIX_IDS = [
    198, 149, 198, 150, 9, 216, 149, 33, 148, 148, 148, 148, 148, 148, 148, 148, 148, 32, 223, 225,
    9, 216, 150, 33, 149, 149, 149, 149, 149, 149, 149, 149, 149, 32, 223, 225
]
_TOOL_CALL_AND_CONTENT_TOKENS = [
    1, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211,
    210, 134, 144, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210,
    197, 209, 201, 134, 158, 132, 134, 216, 149, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205,
    212, 216, 205, 211, 210, 134, 158, 132, 134, 134, 144, 132, 134, 212, 197, 214, 197, 209, 201,
    216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 144, 132, 223, 134, 216, 221, 212, 201,
    134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144, 132, 134, 202, 217, 210,
    199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132, 134, 216,
    150, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132,
    134, 134, 144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223,
    225, 225, 225, 193, 6, 3, 197, 4, 198, 149, 198, 150, 9, 216, 149, 33, 148, 148, 148, 148, 148,
    148, 148, 148, 148, 32, 223, 225, 9, 216, 150, 33, 149, 149, 149, 149, 149, 149, 149, 149, 149,
    32, 223, 225, 2
]
_TOOL_CALLS_WITH_TWO_RESULTS_TOKENS = [
    1, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211,
    210, 134, 144, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210,
    197, 209, 201, 134, 158, 132, 134, 216, 149, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205,
    212, 216, 205, 211, 210, 134, 158, 132, 134, 134, 144, 132, 134, 212, 197, 214, 197, 209, 201,
    216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 144, 132, 223, 134, 216, 221, 212, 201,
    134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144, 132, 134, 202, 217, 210,
    199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132, 134, 216,
    150, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132,
    134, 134, 144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223,
    225, 225, 225, 193, 6, 3, 197, 4, 198, 149, 198, 150, 9, 216, 149, 33, 148, 148, 148, 148, 148,
    148, 148, 148, 148, 32, 223, 225, 9, 216, 150, 33, 149, 149, 149, 149, 149, 149, 149, 149, 149,
    32, 223, 225, 2, 7, 148, 148, 148, 148, 148, 148, 148, 148, 148, 19, 214, 149, 8, 7, 149, 149,
    149, 149, 149, 149, 149, 149, 149, 19, 214, 150, 8
]
_TOOL_RESULT_AFTER_HISTORY_TOKENS = [
    1, 17, 197, 18, 3, 197, 4, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217,
    210, 199, 216, 205, 211, 210, 134, 144, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134,
    158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132, 134, 216, 134, 144, 132, 134, 200, 201,
    215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132, 134, 134, 144, 132, 134, 212, 197,
    214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 134, 216, 221, 212, 201, 134, 158,
    132, 134, 211, 198, 206, 201, 199, 216, 134, 144, 132, 134, 212, 214, 211, 212, 201, 214, 216,
    205, 201, 215, 134, 158, 132, 223, 134, 203, 134, 158, 132, 223, 134, 216, 221, 212, 201, 134,
    158, 132, 134, 215, 216, 214, 205, 210, 203, 134, 225, 144, 132, 134, 204, 134, 158, 132, 223,
    134, 216, 221, 212, 201, 134, 158, 132, 134, 215, 216, 214, 205, 210, 203, 134, 225, 225, 225,
    225, 225, 193, 6, 3, 199, 4, 198, 9, 216, 32, 223, 134, 203, 134, 158, 132, 134, 204, 134, 225,
    2, 7, 149, 150, 151, 152, 19, 198, 8
]
_SYSTEM_TOOLS_AND_CALL_TOKENS = [
    1, 17, 197, 18, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199,
    216, 205, 211, 210, 134, 144, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132,
    223, 134, 210, 197, 209, 201, 134, 158, 132, 134, 216, 134, 144, 132, 134, 200, 201, 215, 199,
    214, 205, 212, 216, 205, 211, 210, 134, 158, 132, 134, 134, 144, 132, 134, 212, 197, 214, 197,
    209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134,
    211, 198, 206, 201, 199, 216, 134, 144, 132, 134, 212, 214, 211, 212, 201, 214, 216, 205, 201,
    215, 134, 158, 132, 223, 134, 203, 134, 158, 132, 223, 134, 216, 221, 212, 201, 134, 158, 132,
    134, 215, 216, 214, 205, 210, 203, 134, 225, 144, 132, 134, 204, 134, 158, 132, 223, 134, 216,
    221, 212, 201, 134, 158, 132, 134, 215, 216, 214, 205, 210, 203, 134, 225, 225, 225, 225, 225,
    193, 6, 3, 197, 4, 198, 9, 216, 32, 223, 134, 203, 134, 158, 132, 134, 204, 134, 225, 2
]
# fmt: on

_NORMAL_EXPECTED = Tokenized(tokens=_NORMAL_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
_TOOLS_SINGLETURN_EXPECTED = Tokenized(
    tokens=_TOOLS_SINGLETURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TOOLS_MULTITURN_EXPECTED = Tokenized(
    tokens=_TOOLS_MULTITURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SYSTEM_MESSAGE_EXPECTED = Tokenized(tokens=_SYSTEM_MESSAGE_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
_SYSTEM_MESSAGE_MULTITURN_EXPECTED = Tokenized(
    tokens=_SYSTEM_MESSAGE_MULTITURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SYSTEM_MESSAGE_PREFIXED_FINAL_EXPECTED = Tokenized(
    tokens=_SYSTEM_MESSAGE_PREFIXED_FINAL_TOKENS, prefix_ids=[200], media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SYSTEM_MESSAGE_TOOLS_MULTITURN_EXPECTED = Tokenized(
    tokens=_SYSTEM_MESSAGE_TOOLS_MULTITURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TOOL_MESSAGE_EXPECTED = Tokenized(tokens=_TOOL_MESSAGE_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
_ASSISTANT_TOOL_CALLS_EXPECTED = Tokenized(
    tokens=_ASSISTANT_TOOL_CALLS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_ASSISTANT_LIST_CONTENT_EXPECTED = Tokenized(
    tokens=_ASSISTANT_LIST_CONTENT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TRAILING_SPACES_KEPT_EXPECTED = Tokenized(
    tokens=_TRAILING_SPACES_KEPT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_PREFIX_TRAILING_SPACES_STRIPPED_EXPECTED = Tokenized(
    tokens=_PREFIX_TRAILING_SPACES_STRIPPED_TOKENS,
    prefix_ids=[198],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_PREFIX_CHUNK_TRAILING_SPACES_KEPT_EXPECTED = Tokenized(
    tokens=_PREFIX_CHUNK_TRAILING_SPACES_KEPT_TOKENS,
    prefix_ids=[198, 132, 132],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_SYSTEM_AND_USER_WORDS_EXPECTED = Tokenized(
    tokens=_SYSTEM_AND_USER_WORDS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TRUNCATION_LAST_USER_AT_LIMIT_EXPECTED = Tokenized(
    tokens=_TRUNCATION_LAST_USER_AT_LIMIT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_ARBITRARY_TOOL_CALL_ID_X_EXPECTED = Tokenized(
    tokens=_ARBITRARY_TOOL_CALL_ID_X_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_ARBITRARY_TOOL_CALL_ID_CALL_ID_EXPECTED = Tokenized(
    tokens=_ARBITRARY_TOOL_CALL_ID_CALL_ID_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)

_NORMAL_TEXT = "<s>[INST]a[/INST]b</s>[INST]c[/INST]d</s>"
_TOOLS_SINGLETURN_TEXT = (
    '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "tool1", "description": "1", "parameters": {}}}]'
    "[/AVAILABLE_TOOLS][INST]a[/INST]"
)
_TOOLS_MULTITURN_TEXT = (
    '<s>[INST]a[/INST]b</s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "tool1", "description": "1", '
    '"parameters": {}}}, {"type": "function", "function": {"name": "tool2", "description": "2", "parameters": {}}}]'
    "[/AVAILABLE_TOOLS][INST]c[/INST]d</s>"
)
_SYSTEM_MESSAGE_TEXT = "<s>[SYSTEM_PROMPT]s[/SYSTEM_PROMPT][INST]a[/INST]"
_SYSTEM_MESSAGE_MULTITURN_TEXT = "<s>[SYSTEM_PROMPT]SYSTEM[/SYSTEM_PROMPT][INST]a[/INST]b</s>[INST]c[/INST]d</s>"
_SYSTEM_MESSAGE_PREFIXED_FINAL_TEXT = "<s>[SYSTEM_PROMPT]SYSTEM[/SYSTEM_PROMPT][INST]a[/INST]b</s>[INST]c[/INST]d"
_SYSTEM_MESSAGE_TOOLS_MULTITURN_TEXT = (
    "<s>[SYSTEM_PROMPT]SYSTEM[/SYSTEM_PROMPT][INST]a[/INST]b</s>"
    '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "tool1", "description": "1", "parameters": {}}}]'
    "[/AVAILABLE_TOOLS][INST]c[/INST]d</s>"
)
_TOOL_MESSAGE_TEXT = "<s>[INST]a[/INST][TOOL_RESULTS]123456789[TOOL_CONTENT]d[/TOOL_RESULTS]"
_ASSISTANT_TOOL_CALLS_TEXT = "<s>[INST]a[/INST][TOOL_CALLS]b[CALL_ID]123456789[ARGS]{}</s>"
_ASSISTANT_LIST_CONTENT_TEXT = "<s>[INST]a[/INST]b</s>"
_TRAILING_SPACES_KEPT_TEXT = "<s>[INST]a[/INST]b  </s>"
_PREFIX_TRAILING_SPACES_STRIPPED_TEXT = "<s>[INST]a[/INST]b"
_PREFIX_CHUNK_TRAILING_SPACES_KEPT_TEXT = "<s>[INST]a[/INST]b  "
_SYSTEM_AND_USER_WORDS_TEXT = "<s>[SYSTEM_PROMPT]hello world[/SYSTEM_PROMPT][INST]good day[/INST]"
_TRUNCATION_LAST_USER_AT_LIMIT_TEXT = "<s>[INST]aaaaaaa[/INST]"
_ARBITRARY_TOOL_CALL_ID_X_TEXT = (
    "<s>[INST]a[/INST][TOOL_CALLS]f[CALL_ID]x[ARGS]{}</s>[TOOL_RESULTS]x[TOOL_CONTENT]b[/TOOL_RESULTS]"
)
_ARBITRARY_TOOL_CALL_ID_CALL_ID_TEXT = (
    "<s>[INST]a[/INST][TOOL_CALLS]f[CALL_ID]call/id-1[ARGS]{}</s>[TOOL_RESULTS]call/id-1[TOOL_CONTENT]b[/TOOL_RESULTS]"
)
_SYSTEM_AUDIO_TEXT = (
    "<s>[SYSTEM_PROMPT]System with content[BEGIN_AUDIO][AUDIO][AUDIO][/SYSTEM_PROMPT][INST]Hello[/INST]"
)
_USER_AUDIO_URL_TEXT = "<s>[INST]Here is content[BEGIN_AUDIO][AUDIO][AUDIO][/INST]"
_USER_IMAGE_URL_TEXT = "<s>[INST][IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]Here is content[/INST]"

_TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_TEXT = (
    "<s>[SYSTEM_PROMPT]a[/SYSTEM_PROMPT][SYSTEM_PROMPT]a[/SYSTEM_PROMPT][INST]bbbbbbb[/INST]"
)
_TRUNCATION_DROP_FIRST_ASSISTANT_TEXT = "<s>[INST]b[/INST][INST]a[/INST][INST]aaaaaaa[/INST]"
_TRUNCATION_START_WITH_ASSISTANT_TEXT = "<s>b</s>[INST]a[/INST][INST]aaaaaaa[/INST]"
_TRUNCATION_DROP_BY_CHUNK_1_TEXT = "<s>[INST]a[/INST]bbbbbbb</s>"
_TRUNCATION_DROP_BY_CHUNK_2_TEXT = "<s>[INST]aaaaaaa[/INST]"
_TRUNCATION_FULL_CONVO_TEXT = (
    "<s>[SYSTEM_PROMPT]a[/SYSTEM_PROMPT][INST]a[/INST]a</s>[SYSTEM_PROMPT]b[/SYSTEM_PROMPT][INST]a[/INST]"
)
_EMPTY_CONTENT_ONE_CALL_TEXT = "<s>[TOOL_CALLS]test_fn[ARGS]{}"
_NONE_CONTENT_ONE_CALL_TEXT = "<s>[TOOL_CALLS]test_fn[ARGS]{}"
_PREFIXED_TOOL_CALL_AND_CONTENT_TEXT = (
    '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "t1", "description": "", '
    '"parameters": {}}}, {"type": "function", "function": {"name": "t2", "description": "", '
    '"parameters": {}}}][/AVAILABLE_TOOLS][INST]a[/INST]b1b2[TOOL_CALLS]t1[CALL_ID]000000000[ARGS]'
    "{}[TOOL_CALLS]t2[CALL_ID]111111111[ARGS]{}"
)
_TOOL_CALL_AND_CONTENT_TEXT = (
    '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "t1", "description": "", '
    '"parameters": {}}}, {"type": "function", "function": {"name": "t2", "description": "", '
    '"parameters": {}}}][/AVAILABLE_TOOLS][INST]a[/INST]b1b2[TOOL_CALLS]t1[CALL_ID]000000000[ARGS]'
    "{}[TOOL_CALLS]t2[CALL_ID]111111111[ARGS]{}</s>"
)
_TOOL_CALLS_WITH_TWO_RESULTS_TEXT = (
    '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "t1", "description": "", '
    '"parameters": {}}}, {"type": "function", "function": {"name": "t2", "description": "", '
    '"parameters": {}}}][/AVAILABLE_TOOLS][INST]a[/INST]b1b2[TOOL_CALLS]t1[CALL_ID]000000000[ARGS]'
    "{}[TOOL_CALLS]t2[CALL_ID]111111111[ARGS]{}</s>[TOOL_RESULTS]000000000[TOOL_CONTENT]r1[/"
    "TOOL_RESULTS][TOOL_RESULTS]111111111[TOOL_CONTENT]r2[/TOOL_RESULTS]"
)
_TOOL_RESULT_AFTER_HISTORY_TEXT = (
    '<s>[SYSTEM_PROMPT]a[/SYSTEM_PROMPT][INST]a[/INST][AVAILABLE_TOOLS][{"type": "function", '
    '"function": {"name": "t", "description": "", "parameters": {"type": "object", '
    '"properties": {"g": {"type": "string"}, "h": {"type": "string"}}}}}][/AVAILABLE_TOOLS]['
    'INST]c[/INST]b[TOOL_CALLS]t[ARGS]{"g": "h"}</s>[TOOL_RESULTS]1234[TOOL_CONTENT]b[/TOOL_RESULTS]'
)
_SYSTEM_TOOLS_AND_CALL_TEXT = (
    '<s>[SYSTEM_PROMPT]a[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", "function": {"name": "t", '
    '"description": "", "parameters": {"type": "object", "properties": {"g": {"type": "string"}, "h"'
    ': {"type": "string"}}}}}][/AVAILABLE_TOOLS][INST]a[/INST]b[TOOL_CALLS]t[ARGS]{"g": "h"}</s>'
)

_RED_4X4_IMAGE = np.broadcast_to(
    array=(
        (
            np.array(object=(255, 0, 0), dtype=np.float32) / np.float32(255.0)
            - np.array(object=DATASET_MEAN, dtype=np.float32)
        )
        / np.array(object=DATASET_STD, dtype=np.float32)
    )[:, None, None],
    shape=(3, 4, 4),
)
_BLUE_4X4_IMAGE = np.broadcast_to(
    array=(
        (
            np.array(object=(0, 0, 255), dtype=np.float32) / np.float32(255.0)
            - np.array(object=DATASET_MEAN, dtype=np.float32)
        )
        / np.array(object=DATASET_STD, dtype=np.float32)
    )[:, None, None],
    shape=(3, 4, 4),
)
_SILENT_AUDIO = Audio(audio_array=np.zeros(shape=2400, dtype=np.float32), sampling_rate=24_000, format="wav")

_IMAGE_USER_TOKENS = [1, 3, 10, 10, 12, 10, 10, 13, 197, 4]
_AUDIO_USER_TOKENS = [1, 3, 25, 24, 24, 4]
_TEXT_THEN_AUDIO_USER_TOKENS = [1, 3, 197, 25, 24, 24, 4]
_MULTI_IMAGE_USER_TOKENS = [1, 3, 10, 10, 12, 10, 10, 13, 10, 10, 12, 10, 10, 13, 4]
_MULTITURN_IMAGE_TOKENS = [1, 3, 10, 10, 12, 10, 10, 13, 4, 198, 2, 3, 10, 10, 12, 10, 10, 13, 4, 200, 2]
_MULTI_AUDIO_USER_TOKENS = [1, 3, 25, 24, 24, 25, 24, 24, 4]
_MULTITURN_AUDIO_TOKENS = [1, 3, 25, 24, 24, 4, 198, 2, 3, 25, 24, 24, 4, 200, 2]

_IMAGE_USER_EXPECTED = Tokenized(
    tokens=_IMAGE_USER_TOKENS, images=[_RED_4X4_IMAGE], media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_AUDIO_USER_EXPECTED = Tokenized(
    tokens=_AUDIO_USER_TOKENS, audios=[_SILENT_AUDIO], media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEXT_THEN_AUDIO_USER_EXPECTED = Tokenized(
    tokens=_TEXT_THEN_AUDIO_USER_TOKENS, audios=[_SILENT_AUDIO], media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_MULTI_IMAGE_USER_EXPECTED = Tokenized(
    tokens=_MULTI_IMAGE_USER_TOKENS,
    images=[_RED_4X4_IMAGE, _BLUE_4X4_IMAGE],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_MULTITURN_IMAGE_EXPECTED = Tokenized(
    tokens=_MULTITURN_IMAGE_TOKENS,
    images=[_RED_4X4_IMAGE, _RED_4X4_IMAGE],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_MULTI_AUDIO_USER_EXPECTED = Tokenized(
    tokens=_MULTI_AUDIO_USER_TOKENS,
    audios=[_SILENT_AUDIO, _SILENT_AUDIO],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_MULTITURN_AUDIO_EXPECTED = Tokenized(
    tokens=_MULTITURN_AUDIO_TOKENS,
    audios=[_SILENT_AUDIO, _SILENT_AUDIO],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_SYSTEM_AUDIO_EXPECTED = Tokenized(
    tokens=_SYSTEM_AUDIO_TOKENS, audios=[_SILENT_AUDIO], media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_USER_AUDIO_URL_EXPECTED = Tokenized(
    tokens=_USER_AUDIO_URL_TOKENS, audios=[_SILENT_AUDIO], media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_USER_IMAGE_URL_EXPECTED = Tokenized(
    tokens=_USER_IMAGE_URL_TOKENS, images=[_RED_4X4_IMAGE], media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)

_TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_EXPECTED = Tokenized(
    tokens=_TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TRUNCATION_DROP_FIRST_ASSISTANT_EXPECTED = Tokenized(
    tokens=_TRUNCATION_DROP_FIRST_ASSISTANT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TRUNCATION_START_WITH_ASSISTANT_EXPECTED = Tokenized(
    tokens=_TRUNCATION_START_WITH_ASSISTANT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TRUNCATION_DROP_BY_CHUNK_1_EXPECTED = Tokenized(
    tokens=_TRUNCATION_DROP_BY_CHUNK_1_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TRUNCATION_DROP_BY_CHUNK_2_EXPECTED = Tokenized(
    tokens=_TRUNCATION_DROP_BY_CHUNK_2_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TRUNCATION_FULL_CONVO_EXPECTED = Tokenized(
    tokens=_TRUNCATION_FULL_CONVO_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_EMPTY_CONTENT_ONE_CALL_EXPECTED = Tokenized(
    tokens=_EMPTY_CONTENT_ONE_CALL_TOKENS,
    prefix_ids=_EMPTY_CONTENT_ONE_CALL_PREFIX_IDS,
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_NONE_CONTENT_ONE_CALL_EXPECTED = Tokenized(
    tokens=_NONE_CONTENT_ONE_CALL_TOKENS,
    prefix_ids=_NONE_CONTENT_ONE_CALL_PREFIX_IDS,
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_PREFIXED_TOOL_CALL_AND_CONTENT_EXPECTED = Tokenized(
    tokens=_PREFIXED_TOOL_CALL_AND_CONTENT_TOKENS,
    prefix_ids=_PREFIXED_TOOL_CALL_AND_CONTENT_PREFIX_IDS,
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_TOOL_CALL_AND_CONTENT_EXPECTED = Tokenized(
    tokens=_TOOL_CALL_AND_CONTENT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TOOL_CALLS_WITH_TWO_RESULTS_EXPECTED = Tokenized(
    tokens=_TOOL_CALLS_WITH_TWO_RESULTS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TOOL_RESULT_AFTER_HISTORY_EXPECTED = Tokenized(
    tokens=_TOOL_RESULT_AFTER_HISTORY_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SYSTEM_TOOLS_AND_CALL_EXPECTED = Tokenized(
    tokens=_SYSTEM_TOOLS_AND_CALL_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)

_IMAGE_USER_TEXT = "<s>[INST][IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]a[/INST]"
_AUDIO_USER_TEXT = "<s>[INST][BEGIN_AUDIO][AUDIO][AUDIO][/INST]"
_TEXT_THEN_AUDIO_USER_TEXT = "<s>[INST]a[BEGIN_AUDIO][AUDIO][AUDIO][/INST]"
_MULTI_IMAGE_USER_TEXT = (
    "<s>[INST][IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END][IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END][/INST]"
)
_MULTITURN_IMAGE_TEXT = (
    "<s>[INST][IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END][/INST]b</s>"
    "[INST][IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END][/INST]d</s>"
)
_MULTI_AUDIO_USER_TEXT = "<s>[INST][BEGIN_AUDIO][AUDIO][AUDIO][BEGIN_AUDIO][AUDIO][AUDIO][/INST]"
_MULTITURN_AUDIO_TEXT = "<s>[INST][BEGIN_AUDIO][AUDIO][AUDIO][/INST]b</s>[INST][BEGIN_AUDIO][AUDIO][AUDIO][/INST]d</s>"

_INVALID_ASSISTANT_MESSAGE = r"^Invalid assistant message:"
_THINK_NOT_IMPLEMENTED_MESSAGE = r"^Think not implemented for tokenizer < V13\.$"
_SYSTEM_AUDIO_NOT_ALLOWED_MESSAGE = r"^System messages are not yet allowed when audio is present$"
_TRUNCATION_FAILED_MESSAGE = r"^Input couldn't fit in truncate_at_max_token$"


@pytest.fixture(scope="module")
def default_tokenizer() -> InstructTokenizerV11:
    r"""Synthetic formatting-only tokenizer; its IDs are not released-vocabulary evidence."""
    tekkenizer = Tekkenizer(
        vocab=quick_vocab(extra_toks=[b"a", b"b", b"c", b"f", b"de"]),
        special_tokens=get_special_tokens(tokenizer_version=TokenizerVersion.v11),
        pattern=r".+",
        vocab_size=256 + 100,
        num_special_tokens=100,
        version=TokenizerVersion.v11,
    )
    return InstructTokenizerV11(tokenizer=tekkenizer)


@pytest.fixture(scope="module")
def image_tokenizer() -> InstructTokenizerV11:
    r"""Synthetic v11 tokenizer with an image encoder; its IDs are not released-vocabulary evidence."""
    tekkenizer = Tekkenizer(
        vocab=quick_vocab(extra_toks=[b"a", b"b", b"c", b"f", b"de"]),
        special_tokens=get_special_tokens(tokenizer_version=TokenizerVersion.v11),
        pattern=r".+",
        vocab_size=256 + 100,
        num_special_tokens=100,
        version=TokenizerVersion.v11,
    )
    return InstructTokenizerV11(
        tokenizer=tekkenizer,
        image_encoder=ImageEncoder(
            image_config=ImageConfig(image_patch_size=2, max_image_size=1024),
            special_ids=SpecialImageIDs(
                img=tekkenizer.get_special_token("[IMG]"),
                img_break=tekkenizer.get_special_token("[IMG_BREAK]"),
                img_end=tekkenizer.get_special_token("[IMG_END]"),
            ),
        ),
    )


@pytest.fixture(scope="module")
def audio_tokenizer() -> InstructTokenizerV11:
    r"""Synthetic v11 tokenizer with an audio encoder; its IDs are not released-vocabulary evidence."""
    tekkenizer = Tekkenizer(
        vocab=quick_vocab(extra_toks=[b"a", b"b", b"c", b"f", b"de"]),
        special_tokens=get_special_tokens(tokenizer_version=TokenizerVersion.v11, add_audio=True),
        pattern=r".+",
        vocab_size=256 + 100,
        num_special_tokens=100,
        version=TokenizerVersion.v11,
    )
    return InstructTokenizerV11(
        tokenizer=tekkenizer,
        audio_encoder=AudioEncoder(
            audio_config=AudioConfig(
                sampling_rate=24_000,
                frame_rate=12.5,
                encoding_config=AudioSpectrogramConfig(num_mel_bins=128, window_size=400, hop_length=160),
            ),
            special_ids=SpecialAudioIDs(
                audio=tekkenizer.get_special_token(SpecialTokens.audio.value),
                begin_audio=tekkenizer.get_special_token(SpecialTokens.begin_audio.value),
                streaming_pad=None,
                text_to_audio=None,
                audio_to_text=None,
            ),
        ),
    )


@pytest.mark.parametrize(
    argnames="config, request_builder, expected, expected_text",
    argvalues=[
        pytest.param(
            "default",
            partial(build_one_call_without_id_request, settings=None),
            _ONE_CALL_WITHOUT_ID_EXPECTED,
            _ONE_CALL_WITHOUT_ID_TEXT,
            id="default-one-call-without-id",
        ),
        pytest.param(
            "default",
            partial(build_prefixed_text_request, '"blabla"', settings=None),
            _PREFIXED_TEXT_EXPECTED,
            _PREFIXED_TEXT_TEXT,
            id="default-prefixed-text",
        ),
        pytest.param(
            "default",
            partial(build_two_calls_without_id_request, settings=None),
            _TWO_CALLS_WITHOUT_ID_EXPECTED,
            _TWO_CALLS_WITHOUT_ID_TEXT,
            id="default-two-calls-without-id",
        ),
        pytest.param(
            "default",
            partial(build_call_with_id_before_last_user_request, settings=None),
            _CALL_WITH_ID_BEFORE_LAST_USER_EXPECTED,
            _CALL_WITH_ID_BEFORE_LAST_USER_TEXT,
            id="default-call-with-id-before-last-user",
        ),
        pytest.param(
            "default",
            partial(build_non_ascii_call_arguments_request, settings=None),
            _NON_ASCII_CALL_ARGUMENTS_EXPECTED,
            _NON_ASCII_CALL_ARGUMENTS_TEXT,
            id="default-non-ascii-call-arguments",
        ),
        pytest.param(
            "default",
            partial(build_normal_request, settings=None),
            _NORMAL_EXPECTED,
            _NORMAL_TEXT,
            id="default-shared-normal",
        ),
        pytest.param(
            "default",
            partial(build_tools_singleturn_request, settings=None),
            _TOOLS_SINGLETURN_EXPECTED,
            _TOOLS_SINGLETURN_TEXT,
            id="default-shared-tools-singleturn",
        ),
        pytest.param(
            "default",
            partial(build_tools_multiturn_request, settings=None),
            _TOOLS_MULTITURN_EXPECTED,
            _TOOLS_MULTITURN_TEXT,
            id="default-shared-tools-multiturn",
        ),
        pytest.param(
            "default",
            partial(build_system_message_request, settings=None),
            _SYSTEM_MESSAGE_EXPECTED,
            _SYSTEM_MESSAGE_TEXT,
            id="default-shared-system-message",
        ),
        pytest.param(
            "default",
            partial(build_system_message_multiturn_request, settings=None),
            _SYSTEM_MESSAGE_MULTITURN_EXPECTED,
            _SYSTEM_MESSAGE_MULTITURN_TEXT,
            id="default-shared-system-message-multiturn",
        ),
        pytest.param(
            "default",
            partial(build_system_message_prefixed_final_request, settings=None),
            _SYSTEM_MESSAGE_PREFIXED_FINAL_EXPECTED,
            _SYSTEM_MESSAGE_PREFIXED_FINAL_TEXT,
            id="default-shared-system-message-prefixed-final",
        ),
        pytest.param(
            "default",
            partial(build_system_message_tools_multiturn_request, settings=None),
            _SYSTEM_MESSAGE_TOOLS_MULTITURN_EXPECTED,
            _SYSTEM_MESSAGE_TOOLS_MULTITURN_TEXT,
            id="default-shared-system-message-tools-multiturn",
        ),
        pytest.param(
            "default",
            partial(build_tool_message_request, settings=None),
            _TOOL_MESSAGE_EXPECTED,
            _TOOL_MESSAGE_TEXT,
            id="default-shared-tool-message",
        ),
        pytest.param(
            "default",
            partial(build_assistant_tool_calls_request, settings=None),
            _ASSISTANT_TOOL_CALLS_EXPECTED,
            _ASSISTANT_TOOL_CALLS_TEXT,
            id="default-shared-assistant-tool-calls",
        ),
        pytest.param(
            "default",
            partial(build_assistant_list_content_request, settings=None),
            _ASSISTANT_LIST_CONTENT_EXPECTED,
            _ASSISTANT_LIST_CONTENT_TEXT,
            id="default-shared-assistant-list-content",
        ),
        pytest.param(
            "default",
            partial(build_system_and_user_words_request, settings=None),
            _SYSTEM_AND_USER_WORDS_EXPECTED,
            _SYSTEM_AND_USER_WORDS_TEXT,
            id="default-shared-system-and-user-words",
        ),
        pytest.param(
            "default",
            partial(build_truncation_last_user_at_limit_request, settings=None),
            _TRUNCATION_LAST_USER_AT_LIMIT_EXPECTED,
            _TRUNCATION_LAST_USER_AT_LIMIT_TEXT,
            id="default-shared-truncation-last-user-at-limit",
        ),
        pytest.param(
            "image",
            partial(build_image_user_request, settings=None),
            _IMAGE_USER_EXPECTED,
            _IMAGE_USER_TEXT,
            id="image-shared-image-user",
        ),
        pytest.param(
            "image",
            partial(build_text_then_image_user_request, settings=None),
            _IMAGE_USER_EXPECTED,
            _IMAGE_USER_TEXT,
            id="image-shared-text-then-image-user",
        ),
        pytest.param(
            "audio",
            partial(build_audio_user_request, settings=None),
            _AUDIO_USER_EXPECTED,
            _AUDIO_USER_TEXT,
            id="audio-shared-audio-user",
        ),
        pytest.param(
            "audio",
            partial(build_text_then_audio_user_request, settings=None),
            _TEXT_THEN_AUDIO_USER_EXPECTED,
            _TEXT_THEN_AUDIO_USER_TEXT,
            id="audio-shared-text-then-audio-user",
        ),
        pytest.param(
            "image",
            partial(build_multi_image_user_request, settings=None),
            _MULTI_IMAGE_USER_EXPECTED,
            _MULTI_IMAGE_USER_TEXT,
            id="image-shared-multi-image-user",
        ),
        pytest.param(
            "image",
            partial(build_multiturn_image_request, settings=None),
            _MULTITURN_IMAGE_EXPECTED,
            _MULTITURN_IMAGE_TEXT,
            id="image-shared-multiturn-image",
        ),
        pytest.param(
            "audio",
            partial(build_multi_audio_user_request, settings=None),
            _MULTI_AUDIO_USER_EXPECTED,
            _MULTI_AUDIO_USER_TEXT,
            id="audio-shared-multi-audio-user",
        ),
        pytest.param(
            "audio",
            partial(build_multiturn_audio_request, settings=None),
            _MULTITURN_AUDIO_EXPECTED,
            _MULTITURN_AUDIO_TEXT,
            id="audio-shared-multiturn-audio",
        ),
        pytest.param(
            "default",
            partial(build_arbitrary_tool_call_id_request, "x", settings=None),
            _ARBITRARY_TOOL_CALL_ID_X_EXPECTED,
            _ARBITRARY_TOOL_CALL_ID_X_TEXT,
            id="default-shared-arbitrary-tool-call-id-x",
        ),
        pytest.param(
            "default",
            partial(build_arbitrary_tool_call_id_request, "call/id-1", settings=None),
            _ARBITRARY_TOOL_CALL_ID_CALL_ID_EXPECTED,
            _ARBITRARY_TOOL_CALL_ID_CALL_ID_TEXT,
            id="default-shared-arbitrary-tool-call-id-call-slash-id-1",
        ),
        pytest.param(
            "audio",
            partial(build_system_audio_request, settings=None),
            _SYSTEM_AUDIO_EXPECTED,
            _SYSTEM_AUDIO_TEXT,
            id="audio-shared-system-audio",
        ),
        pytest.param(
            "audio",
            partial(build_user_audio_url_request, settings=None),
            _USER_AUDIO_URL_EXPECTED,
            _USER_AUDIO_URL_TEXT,
            id="audio-shared-user-audio-url",
        ),
        pytest.param(
            "image",
            partial(build_user_image_url_request, settings=None),
            _USER_IMAGE_URL_EXPECTED,
            _USER_IMAGE_URL_TEXT,
            id="image-shared-user-image-url",
        ),
        pytest.param(
            "default",
            partial(build_truncation_keep_sys_and_last_message_request, settings=None),
            _TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_EXPECTED,
            _TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_TEXT,
            id="default-shared-truncation-keep-sys-and-last-message",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_keep_sys_and_last_message_request, settings=None),
            _TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_EXPECTED,
            _TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_TEXT,
            id="audio-shared-truncation-keep-sys-and-last-message",
        ),
        pytest.param(
            "default",
            partial(build_truncation_drop_first_assistant_request, settings=None),
            _TRUNCATION_DROP_FIRST_ASSISTANT_EXPECTED,
            _TRUNCATION_DROP_FIRST_ASSISTANT_TEXT,
            id="default-shared-truncation-drop-first-assistant",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_drop_first_assistant_request, settings=None),
            _TRUNCATION_DROP_FIRST_ASSISTANT_EXPECTED,
            _TRUNCATION_DROP_FIRST_ASSISTANT_TEXT,
            id="audio-shared-truncation-drop-first-assistant",
        ),
        pytest.param(
            "default",
            partial(build_truncation_start_with_assistant_request, settings=None),
            _TRUNCATION_START_WITH_ASSISTANT_EXPECTED,
            _TRUNCATION_START_WITH_ASSISTANT_TEXT,
            id="default-shared-truncation-start-with-assistant",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_start_with_assistant_request, settings=None),
            _TRUNCATION_START_WITH_ASSISTANT_EXPECTED,
            _TRUNCATION_START_WITH_ASSISTANT_TEXT,
            id="audio-shared-truncation-start-with-assistant",
        ),
        pytest.param(
            "default",
            partial(build_truncation_drop_by_chunk_1_request, settings=None),
            _TRUNCATION_DROP_BY_CHUNK_1_EXPECTED,
            _TRUNCATION_DROP_BY_CHUNK_1_TEXT,
            id="default-shared-truncation-drop-by-chunk-1",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_drop_by_chunk_1_request, settings=None),
            _TRUNCATION_DROP_BY_CHUNK_1_EXPECTED,
            _TRUNCATION_DROP_BY_CHUNK_1_TEXT,
            id="audio-shared-truncation-drop-by-chunk-1",
        ),
        pytest.param(
            "default",
            partial(build_truncation_drop_by_chunk_2_request, settings=None),
            _TRUNCATION_DROP_BY_CHUNK_2_EXPECTED,
            _TRUNCATION_DROP_BY_CHUNK_2_TEXT,
            id="default-shared-truncation-drop-by-chunk-2",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_drop_by_chunk_2_request, settings=None),
            _TRUNCATION_DROP_BY_CHUNK_2_EXPECTED,
            _TRUNCATION_DROP_BY_CHUNK_2_TEXT,
            id="audio-shared-truncation-drop-by-chunk-2",
        ),
        pytest.param(
            "default",
            partial(build_truncation_full_convo_request, settings=None),
            _TRUNCATION_FULL_CONVO_EXPECTED,
            _TRUNCATION_FULL_CONVO_TEXT,
            id="default-shared-truncation-full-convo",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_full_convo_request, settings=None),
            _TRUNCATION_FULL_CONVO_EXPECTED,
            _TRUNCATION_FULL_CONVO_TEXT,
            id="audio-shared-truncation-full-convo",
        ),
        pytest.param(
            "default",
            partial(build_empty_content_one_call_request, settings=None),
            _EMPTY_CONTENT_ONE_CALL_EXPECTED,
            _EMPTY_CONTENT_ONE_CALL_TEXT,
            id="default-shared-empty-content-one-call",
        ),
        pytest.param(
            "default",
            partial(build_none_content_one_call_request, settings=None),
            _NONE_CONTENT_ONE_CALL_EXPECTED,
            _NONE_CONTENT_ONE_CALL_TEXT,
            id="default-shared-none-content-one-call",
        ),
        pytest.param(
            "default",
            partial(build_prefixed_tool_call_and_content_request, settings=None),
            _PREFIXED_TOOL_CALL_AND_CONTENT_EXPECTED,
            _PREFIXED_TOOL_CALL_AND_CONTENT_TEXT,
            id="default-shared-prefixed-tool-call-and-content",
        ),
        pytest.param(
            "audio",
            partial(build_prefixed_tool_call_and_content_request, settings=None),
            _PREFIXED_TOOL_CALL_AND_CONTENT_EXPECTED,
            _PREFIXED_TOOL_CALL_AND_CONTENT_TEXT,
            id="audio-shared-prefixed-tool-call-and-content",
        ),
        pytest.param(
            "default",
            partial(build_tool_call_and_content_request, settings=None),
            _TOOL_CALL_AND_CONTENT_EXPECTED,
            _TOOL_CALL_AND_CONTENT_TEXT,
            id="default-shared-tool-call-and-content",
        ),
        pytest.param(
            "audio",
            partial(build_tool_call_and_content_request, settings=None),
            _TOOL_CALL_AND_CONTENT_EXPECTED,
            _TOOL_CALL_AND_CONTENT_TEXT,
            id="audio-shared-tool-call-and-content",
        ),
        pytest.param(
            "default",
            partial(build_tool_calls_with_two_results_request, settings=None),
            _TOOL_CALLS_WITH_TWO_RESULTS_EXPECTED,
            _TOOL_CALLS_WITH_TWO_RESULTS_TEXT,
            id="default-shared-tool-calls-with-two-results",
        ),
        pytest.param(
            "audio",
            partial(build_tool_calls_with_two_results_request, settings=None),
            _TOOL_CALLS_WITH_TWO_RESULTS_EXPECTED,
            _TOOL_CALLS_WITH_TWO_RESULTS_TEXT,
            id="audio-shared-tool-calls-with-two-results",
        ),
        pytest.param(
            "default",
            partial(build_tool_result_after_history_request, settings=None),
            _TOOL_RESULT_AFTER_HISTORY_EXPECTED,
            _TOOL_RESULT_AFTER_HISTORY_TEXT,
            id="default-shared-tool-result-after-history",
        ),
        pytest.param(
            "default",
            partial(build_system_tools_and_call_request, settings=None),
            _SYSTEM_TOOLS_AND_CALL_EXPECTED,
            _SYSTEM_TOOLS_AND_CALL_TEXT,
            id="default-shared-system-tools-and-call",
        ),
        pytest.param(
            "default",
            partial(build_system_list_content_request, settings=None),
            _SYSTEM_MESSAGE_EXPECTED,
            _SYSTEM_MESSAGE_TEXT,
            id="default-shared-system-list-content",
        ),
        pytest.param(
            "default",
            partial(build_trailing_spaces_assistant_request, prefix=False, settings=None),
            _TRAILING_SPACES_KEPT_EXPECTED,
            _TRAILING_SPACES_KEPT_TEXT,
            id="default-shared-trailing-spaces-kept",
        ),
        pytest.param(
            "default",
            partial(build_trailing_spaces_assistant_request, prefix=True, settings=None),
            _PREFIX_TRAILING_SPACES_STRIPPED_EXPECTED,
            _PREFIX_TRAILING_SPACES_STRIPPED_TEXT,
            id="default-shared-prefix-trailing-spaces-stripped",
        ),
        pytest.param(
            "default",
            partial(build_trailing_spaces_assistant_chunk_request, prefix=False, settings=None),
            _TRAILING_SPACES_KEPT_EXPECTED,
            _TRAILING_SPACES_KEPT_TEXT,
            id="default-shared-chunk-trailing-spaces-kept",
        ),
        pytest.param(
            "default",
            partial(build_trailing_spaces_assistant_chunk_request, prefix=True, settings=None),
            _PREFIX_CHUNK_TRAILING_SPACES_KEPT_EXPECTED,
            _PREFIX_CHUNK_TRAILING_SPACES_KEPT_TEXT,
            id="default-shared-prefix-chunk-trailing-spaces-kept",
        ),
    ],
)
def test_encode_instruct(
    request: pytest.FixtureRequest,
    config: str,
    request_builder: Callable[[], InstructRequest[ChatMessage, Tool]],
    expected: Tokenized,
    expected_text: str,
) -> None:
    r"""Preserve complete v11 instruct encodings for each configuration and request."""
    tokenizer: InstructTokenizerV11 = request.getfixturevalue(argname=f"{config}_tokenizer")
    tokenized = tokenizer.encode_instruct(
        request=request_builder(), media_encoding_policy=MediaEncodingPolicy.TOKENIZED
    )
    assert_tokenized_equal(actual=tokenized, expected=expected)
    assert decode_keep(tokenizer=tokenizer, tokenized=tokenized) == expected_text


@pytest.mark.parametrize(
    argnames="config, request_builder, expected_exception, expected_message",
    argvalues=[
        pytest.param(
            "default",
            partial(build_none_content_no_calls_request, settings=None),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="default-shared-none-content-no-calls",
        ),
        pytest.param(
            "default",
            partial(build_none_content_empty_calls_request, settings=None),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="default-shared-none-content-empty-calls",
        ),
        pytest.param(
            "default",
            partial(build_empty_content_no_calls_request, settings=None),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="default-shared-empty-content-no-calls",
        ),
        pytest.param(
            "default",
            partial(build_empty_content_empty_calls_request, settings=None),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="default-shared-empty-content-empty-calls",
        ),
        pytest.param(
            "default",
            partial(build_truncation_system_prompt_too_long_request, settings=None),
            TokenizerException,
            _TRUNCATION_FAILED_MESSAGE,
            id="default-shared-truncation-system-prompt-too-long",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_system_prompt_too_long_request, settings=None),
            TokenizerException,
            _TRUNCATION_FAILED_MESSAGE,
            id="audio-shared-truncation-system-prompt-too-long",
        ),
        pytest.param(
            "default",
            partial(build_truncation_last_user_too_long_request, settings=None),
            TokenizerException,
            _TRUNCATION_FAILED_MESSAGE,
            id="default-shared-truncation-last-user-too-long",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_last_user_too_long_request, settings=None),
            TokenizerException,
            _TRUNCATION_FAILED_MESSAGE,
            id="audio-shared-truncation-last-user-too-long",
        ),
        pytest.param(
            "default",
            partial(build_truncation_last_user_one_over_request, settings=None),
            TokenizerException,
            _TRUNCATION_FAILED_MESSAGE,
            id="default-shared-truncation-last-user-one-over",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_last_user_one_over_request, settings=None),
            TokenizerException,
            _TRUNCATION_FAILED_MESSAGE,
            id="audio-shared-truncation-last-user-one-over",
        ),
        pytest.param(
            "default",
            partial(build_assistant_think_request, settings=None),
            TokenizerException,
            _THINK_NOT_IMPLEMENTED_MESSAGE,
            id="default-shared-assistant-think",
        ),
        pytest.param(
            "default",
            partial(build_empty_assistant_request, settings=None),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="default-shared-empty-assistant",
        ),
        pytest.param(
            "audio",
            partial(build_empty_assistant_request, settings=None),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="audio-shared-empty-assistant",
        ),
        pytest.param(
            "audio",
            partial(build_system_then_audio_user_request, settings=None),
            InvalidMessageStructureException,
            _SYSTEM_AUDIO_NOT_ALLOWED_MESSAGE,
            id="audio-shared-system-then-audio-user-rejected",
        ),
        pytest.param(
            "audio",
            partial(build_system_then_audio_url_user_request, settings=None),
            InvalidMessageStructureException,
            _SYSTEM_AUDIO_NOT_ALLOWED_MESSAGE,
            id="audio-shared-system-then-audio-url-user-rejected",
        ),
    ],
)
@pytest.mark.parametrize(argnames="media_encoding_policy", argvalues=list(MediaEncodingPolicy))
def test_encode_instruct_rejected(
    request: pytest.FixtureRequest,
    config: str,
    request_builder: Callable[[], InstructRequest[ChatMessage, Tool]],
    expected_exception: type[Exception],
    expected_message: str | None,
    media_encoding_policy: MediaEncodingPolicy,
) -> None:
    r"""Preserve direct v11 exception types and specified messages across media encoding policies."""
    tokenizer: InstructTokenizerV11 = request.getfixturevalue(argname=f"{config}_tokenizer")
    instruct_request = request_builder()

    with pytest.raises(expected_exception=expected_exception, match=expected_message):
        tokenizer.encode_instruct(request=instruct_request, media_encoding_policy=media_encoding_policy)
