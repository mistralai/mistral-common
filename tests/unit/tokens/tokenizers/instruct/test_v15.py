r"""Direct formatting tests for the v15 instruct tokenizer."""

from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import pytest

from mistral_common.exceptions import InvalidRequestException, TokenizerException
from mistral_common.protocol.instruct.chunk import ContentChunk, TextChunk
from mistral_common.protocol.instruct.messages import ChatMessage
from mistral_common.protocol.instruct.request import InstructRequest, ModelSettings, ReasoningEffort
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
from mistral_common.tokens.tokenizers.instruct import InstructTokenizerV15
from mistral_common.tokens.tokenizers.model_settings_builder import (
    JSONSchemaBuilder,
    ModelSettingsBuilder,
    ReasoningEffortEnumBuilder,
)
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
from tests.unit.tokens.tokenizers.instruct.request_builders import (
    build_arbitrary_tool_call_id_request,
    build_assistant_list_content_request,
    build_assistant_tool_calls_request,
    build_audio_user_request,
    build_call_with_id_before_last_user_request,
    build_empty_assistant_request,
    build_empty_content_empty_calls_request,
    build_empty_content_no_calls_request,
    build_hi_user_request,
    build_image_user_request,
    build_multi_audio_user_request,
    build_multi_image_user_request,
    build_multiturn_audio_request,
    build_multiturn_image_request,
    build_no_tools_pipeline_request,
    build_non_ascii_call_arguments_request,
    build_none_content_empty_calls_request,
    build_none_content_no_calls_request,
    build_normal_request,
    build_prefixed_text_request,
    build_prefixed_tool_call_and_content_request,
    build_red_image_chunk,
    build_system_and_user_words_request,
    build_system_audio_request,
    build_system_list_content_request,
    build_system_message_multiturn_request,
    build_system_message_prefixed_final_request,
    build_system_message_request,
    build_system_message_tools_multiturn_request,
    build_system_text_chunk_request,
    build_system_text_request,
    build_system_text_then_think_request,
    build_system_then_audio_user_request,
    build_system_think_chunk_request,
    build_system_think_request,
    build_text_then_audio_user_request,
    build_text_then_image_user_request,
    build_tool_call_and_content_request,
    build_tool_calls_with_two_results_request,
    build_tool_message_request,
    build_tool_result_image_request,
    build_tool_result_request,
    build_tool_result_text_chunks_request,
    build_tool_result_text_request,
    build_tools_before_first_user_request,
    build_tools_multiturn_request,
    build_tools_pipeline_request,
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
    build_user_audio_url_request,
    build_user_image_url_request,
)
from tests.utils.special_tokens import get_special_tokens, quick_vocab
from tests.utils.tokenized import assert_tokenized_equal, decode_keep

# fmt: off
_SYSTEM_TEXT_TOKENS = [
    1, 17, 183, 149, 18, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216,
    134, 158, 132, 134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4
]
# fmt: on

_SYSTEM_TEXT_EXPECTED = Tokenized(tokens=_SYSTEM_TEXT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
_SYSTEM_TEXT_TEXT = (
    '<s>[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]a[/INST]'
)
_SYSTEM_THINK_MESSAGE = r"^ThinkChunk in system message is not supported for this model$"
_INVALID_ASSISTANT_MESSAGE = r"^Invalid assistant message:"
_REASONING_EFFORT_REQUIRED_MESSAGE = r"^reasoning_effort should be set for this model\.$"
_TRUNCATION_FAILED_MESSAGE = r"^Input couldn't fit in truncate_at_max_token$"

_SETTINGS = ModelSettings(reasoning_effort=ReasoningEffort.high)
_SETTINGS_JSON = '{"reasoning_effort": "high"}'

# fmt: off
_SHARED_NORMAL_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 198, 2, 3, 199, 4, 200, 2]
_SHARED_TOOLS_SINGLETURN_TOKENS = [
    1, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144,
    132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132, 134,
    216, 211, 211, 208, 149, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132,
    134, 149, 134, 144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225,
    193, 6, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158,
    132, 134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4]
_SHARED_TOOLS_MULTITURN_TOKENS = [
    1, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144,
    132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132, 134,
    216, 211, 211, 208, 149, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132,
    134, 149, 134, 144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225,
    144, 132, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144, 132,
    134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132, 134, 216,
    211, 211, 208, 150, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132, 134,
    150, 134, 144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 193,
    6, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132, 134,
    204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 198, 2, 3, 199, 4, 200, 2]
_SHARED_SYSTEM_MESSAGE_TOKENS = [
    1, 17, 215, 18, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216,
    134, 158, 132, 134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4]
_SHARED_SYSTEM_MESSAGE_MULTITURN_TOKENS = [
    1, 17, 183, 189, 183, 184, 169, 177, 18, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201,
    202, 202, 211, 214, 216, 134, 158, 132, 134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 198, 2, 3, 199, 4,
    200, 2]
_SHARED_SYSTEM_MESSAGE_PREFIXED_FINAL_TOKENS = [
    1, 17, 183, 189, 183, 184, 169, 177, 18, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201,
    202, 202, 211, 214, 216, 134, 158, 132, 134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 198, 2, 3, 199, 4,
    200]
_SHARED_SYSTEM_MESSAGE_TOOLS_MULTITURN_TOKENS = [
    1, 17, 183, 189, 183, 184, 169, 177, 18, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217,
    210, 199, 216, 205, 211, 210, 134, 144, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134,
    210, 197, 209, 201, 134, 158, 132, 134, 216, 211, 211, 208, 149, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205,
    212, 216, 205, 211, 210, 134, 158, 132, 134, 149, 134, 144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214,
    215, 134, 158, 132, 223, 225, 225, 225, 193, 6, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195,
    201, 202, 202, 211, 214, 216, 134, 158, 132, 134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 198, 2, 3, 199,
    4, 200, 2]
_SHARED_TOOL_MESSAGE_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 7, 200, 8]
_SHARED_ASSISTANT_TOOL_CALLS_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 9, 198, 32, 223, 225, 2]
_SHARED_ASSISTANT_LIST_CONTENT_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 198, 2]
_SHARED_TRAILING_SPACES_KEPT_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 198, 132, 132, 2]
_SHARED_PREFIX_TRAILING_SPACES_STRIPPED_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 198]
_SHARED_PREFIX_CHUNK_TRAILING_SPACES_KEPT_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 198, 132, 132]
_SHARED_SYSTEM_AND_USER_WORDS_TOKENS = [
    1, 17, 204, 201, 208, 208, 211, 132, 219, 211, 214, 208, 200, 18, 37, 223, 134, 214, 201, 197, 215, 211, 210,
    205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132, 134, 204, 205, 203, 204, 134, 225, 38, 3, 203,
    211, 211, 200, 132, 200, 197, 221, 4]
_SHARED_TRUNCATION_LAST_USER_AT_LIMIT_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 197, 197, 197, 197, 197, 197, 4]
_ARBITRARY_TOOL_CALL_ID_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 9, 202, 32, 223, 225, 2, 7, 198, 8
]
_SYSTEM_AUDIO_TOKENS = [
    1, 17, 183, 221, 215, 216, 201, 209, 132, 219, 205, 216, 204, 132, 199, 211, 210, 216, 201, 210, 216,
    25, 24, 24, 18, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214,
    216, 134, 158, 132, 134, 204, 205, 203, 204, 134, 225, 38, 3, 172, 201, 208, 208, 211, 4
]
_USER_AUDIO_URL_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 172, 201, 214, 201, 132, 205, 215, 132, 199, 211, 210, 216, 201,
    210, 216, 25, 24, 24, 4
]
_USER_IMAGE_URL_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 10, 10, 12, 10, 10, 13, 172, 201, 214, 201, 132, 205, 215, 132,
    199, 211, 210, 216, 201, 210, 216, 4
]
_SYSTEM_THEN_AUDIO_USER_TOKENS = [
    1, 17, 204, 201, 208, 208, 211, 18, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201,
    202, 202, 211, 214, 216, 134, 158, 132, 134, 204, 205, 203, 204, 134, 225, 38, 3, 25, 24, 24, 4
]
_SHARED_TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_TOKENS = [
    1, 17, 197, 18, 17, 197, 18, 3, 198, 198, 198, 198, 198, 198, 198, 4
]
_SHARED_TRUNCATION_DROP_FIRST_ASSISTANT_TOKENS = [1, 3, 197, 4, 3, 197, 197, 197, 197, 197, 197, 197, 4]
_SHARED_TRUNCATION_START_WITH_ASSISTANT_TOKENS = [1, 3, 197, 197, 197, 197, 197, 197, 197, 4]
_SHARED_TRUNCATION_DROP_BY_CHUNK_1_TOKENS = [1, 3, 197, 4, 198, 198, 198, 198, 198, 198, 198, 2]
_SHARED_TRUNCATION_DROP_BY_CHUNK_2_TOKENS = [1, 3, 197, 197, 197, 197, 197, 197, 197, 4]
_SHARED_TRUNCATION_FULL_CONVO_TOKENS = [1, 17, 197, 18, 3, 197, 4, 197, 2, 17, 198, 18, 3, 197, 4]
_SHARED_TOOL_CALL_AND_CONTENT_TOKENS = [
    1, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144,
    132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132,
    134, 216, 149, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132, 134,
    134, 144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 144,
    132, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144, 132,
    134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132, 134,
    216, 150, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132, 134, 134,
    144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 193, 6, 37,
    223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132, 134,
    204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 198, 149, 198, 150, 9, 216, 149, 32, 223, 225, 9, 216, 150, 32, 223,
    225, 2
]
_SHARED_PREFIXED_TOOL_CALL_AND_CONTENT_TOKENS = [
    1, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144,
    132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132,
    134, 216, 149, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132, 134,
    134, 144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 144,
    132, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144, 132,
    134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132, 134,
    216, 150, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132, 134, 134,
    144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 193, 6, 37,
    223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132, 134,
    204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 198, 149, 198, 150, 9, 216, 149, 32, 223, 225, 9, 216, 150, 32, 223,
    225
]
_SHARED_TOOL_CALLS_WITH_TWO_RESULTS_TOKENS = [
    1, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144,
    132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132,
    134, 216, 149, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132, 134,
    134, 144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 144,
    132, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144, 132,
    134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132, 134,
    216, 150, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132, 134, 134,
    144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 193, 6, 37,
    223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132, 134,
    204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 198, 149, 198, 150, 9, 216, 149, 32, 223, 225, 9, 216, 150, 32, 223,
    225, 2, 7, 214, 149, 8, 7, 214, 150, 8
]
_SHARED_SYSTEM_LIST_CONTENT_TOKENS = [
    1, 17, 215, 18, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216,
    134, 158, 132, 134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4
]
_SHARED_CALL_WITH_ID_BEFORE_LAST_USER_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 9, 197, 195, 197, 195, 197, 32, 134, 198, 208, 197, 198, 208,
    197, 134, 2, 3, 199, 4
]
_SHARED_PREFIXED_TEXT_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 204, 201, 208, 208, 211
]
_TOOL_RESULT_TEXT_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 9, 170, 149, 32, 223, 225, 2, 7, 182, 149, 8
]
_TOOL_RESULT_TEXT_CHUNKS_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 9, 170, 149, 32, 223, 225, 2, 7, 182, 149, 182, 150, 8
]
_TOOL_RESULT_IMAGE_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 9, 170, 149, 32, 223, 225, 2, 7, 10, 10, 12, 10, 10, 13, 8
]
_NON_ASCII_CALL_ARGUMENTS_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 9, 202, 32, 223, 134, 220, 134, 158, 132, 134, 295, 269, 134,
    225, 2
]
_TOOLS_BEFORE_FIRST_USER_TOKENS = [
    1, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144,
    132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132,
    134, 202, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132, 134, 134,
    144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 193, 6, 37,
    223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132, 134,
    204, 205, 203, 204, 134, 225, 38, 3, 197, 4, 198, 2, 3, 199, 4
]
# fmt: on

_SHARED_NORMAL_EXPECTED = Tokenized(tokens=_SHARED_NORMAL_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
_SHARED_TOOLS_SINGLETURN_EXPECTED = Tokenized(
    tokens=_SHARED_TOOLS_SINGLETURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_TOOLS_MULTITURN_EXPECTED = Tokenized(
    tokens=_SHARED_TOOLS_MULTITURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_SYSTEM_MESSAGE_EXPECTED = Tokenized(
    tokens=_SHARED_SYSTEM_MESSAGE_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_SYSTEM_MESSAGE_MULTITURN_EXPECTED = Tokenized(
    tokens=_SHARED_SYSTEM_MESSAGE_MULTITURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_SYSTEM_MESSAGE_PREFIXED_FINAL_EXPECTED = Tokenized(
    tokens=_SHARED_SYSTEM_MESSAGE_PREFIXED_FINAL_TOKENS,
    prefix_ids=[200],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_SHARED_SYSTEM_MESSAGE_TOOLS_MULTITURN_EXPECTED = Tokenized(
    tokens=_SHARED_SYSTEM_MESSAGE_TOOLS_MULTITURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_TOOL_MESSAGE_EXPECTED = Tokenized(
    tokens=_SHARED_TOOL_MESSAGE_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_ASSISTANT_TOOL_CALLS_EXPECTED = Tokenized(
    tokens=_SHARED_ASSISTANT_TOOL_CALLS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_ASSISTANT_LIST_CONTENT_EXPECTED = Tokenized(
    tokens=_SHARED_ASSISTANT_LIST_CONTENT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_TRAILING_SPACES_KEPT_EXPECTED = Tokenized(
    tokens=_SHARED_TRAILING_SPACES_KEPT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_PREFIX_TRAILING_SPACES_STRIPPED_EXPECTED = Tokenized(
    tokens=_SHARED_PREFIX_TRAILING_SPACES_STRIPPED_TOKENS,
    prefix_ids=[198],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_SHARED_PREFIX_CHUNK_TRAILING_SPACES_KEPT_EXPECTED = Tokenized(
    tokens=_SHARED_PREFIX_CHUNK_TRAILING_SPACES_KEPT_TOKENS,
    prefix_ids=[198, 132, 132],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_SHARED_SYSTEM_AND_USER_WORDS_EXPECTED = Tokenized(
    tokens=_SHARED_SYSTEM_AND_USER_WORDS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_TRUNCATION_LAST_USER_AT_LIMIT_EXPECTED = Tokenized(
    tokens=_SHARED_TRUNCATION_LAST_USER_AT_LIMIT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)

_SETTINGS_BLOCK = f"[MODEL_SETTINGS]{_SETTINGS_JSON}[/MODEL_SETTINGS]"
_SHARED_NORMAL_TEXT = f"<s>{_SETTINGS_BLOCK}[INST]a[/INST]b</s>[INST]c[/INST]d</s>"
_SHARED_TOOLS_SINGLETURN_TEXT = (
    '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "tool1", "description": "1", "parameters": {}}}]'
    f"[/AVAILABLE_TOOLS]{_SETTINGS_BLOCK}[INST]a[/INST]"
)
_SHARED_TOOLS_MULTITURN_TEXT = (
    '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "tool1", "description": "1", "parameters": {}}}, '
    '{"type": "function", "function": {"name": "tool2", "description": "2", "parameters": {}}}]'
    f"[/AVAILABLE_TOOLS]{_SETTINGS_BLOCK}[INST]a[/INST]b</s>[INST]c[/INST]d</s>"
)
_SHARED_SYSTEM_MESSAGE_TEXT = f"<s>[SYSTEM_PROMPT]s[/SYSTEM_PROMPT]{_SETTINGS_BLOCK}[INST]a[/INST]"
_SHARED_SYSTEM_MESSAGE_MULTITURN_TEXT = (
    f"<s>[SYSTEM_PROMPT]SYSTEM[/SYSTEM_PROMPT]{_SETTINGS_BLOCK}[INST]a[/INST]b</s>[INST]c[/INST]d</s>"
)
_SHARED_SYSTEM_MESSAGE_PREFIXED_FINAL_TEXT = (
    f"<s>[SYSTEM_PROMPT]SYSTEM[/SYSTEM_PROMPT]{_SETTINGS_BLOCK}[INST]a[/INST]b</s>[INST]c[/INST]d"
)
_SHARED_SYSTEM_MESSAGE_TOOLS_MULTITURN_TEXT = (
    "<s>[SYSTEM_PROMPT]SYSTEM[/SYSTEM_PROMPT]"
    '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "tool1", "description": "1", "parameters": {}}}]'
    f"[/AVAILABLE_TOOLS]{_SETTINGS_BLOCK}[INST]a[/INST]b</s>[INST]c[/INST]d</s>"
)
_SHARED_TOOL_MESSAGE_TEXT = f"<s>{_SETTINGS_BLOCK}[INST]a[/INST][TOOL_RESULTS]d[/TOOL_RESULTS]"
_SHARED_ASSISTANT_TOOL_CALLS_TEXT = f"<s>{_SETTINGS_BLOCK}[INST]a[/INST][TOOL_CALLS]b[ARGS]{{}}</s>"
_SHARED_ASSISTANT_LIST_CONTENT_TEXT = f"<s>{_SETTINGS_BLOCK}[INST]a[/INST]b</s>"
_SHARED_TRAILING_SPACES_KEPT_TEXT = f"<s>{_SETTINGS_BLOCK}[INST]a[/INST]b  </s>"
_SHARED_PREFIX_TRAILING_SPACES_STRIPPED_TEXT = f"<s>{_SETTINGS_BLOCK}[INST]a[/INST]b"
_SHARED_PREFIX_CHUNK_TRAILING_SPACES_KEPT_TEXT = f"<s>{_SETTINGS_BLOCK}[INST]a[/INST]b  "
_SHARED_SYSTEM_AND_USER_WORDS_TEXT = (
    f"<s>[SYSTEM_PROMPT]hello world[/SYSTEM_PROMPT]{_SETTINGS_BLOCK}[INST]good day[/INST]"
)
_SHARED_TRUNCATION_LAST_USER_AT_LIMIT_TEXT = f"<s>{_SETTINGS_BLOCK}[INST]aaaaaaa[/INST]"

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

# fmt: off
_IMAGE_USER_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 10, 10, 12, 10, 10, 13, 197, 4]
_AUDIO_USER_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 25, 24, 24, 4]
_TEXT_THEN_AUDIO_USER_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 197, 25, 24, 24, 4]
_MULTI_IMAGE_USER_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 10, 10, 12, 10, 10, 13, 10, 10, 12, 10, 10, 13, 4]
_MULTITURN_IMAGE_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 10, 10, 12, 10, 10, 13, 4, 198, 2, 3, 10, 10, 12, 10, 10, 13, 4, 200, 2]
_MULTI_AUDIO_USER_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 25, 24, 24, 25, 24, 24, 4]
_MULTITURN_AUDIO_TOKENS = [
    1, 37, 223, 134, 214, 201, 197, 215, 211, 210, 205, 210, 203, 195, 201, 202, 202, 211, 214, 216, 134, 158, 132,
    134, 204, 205, 203, 204, 134, 225, 38, 3, 25, 24, 24, 4, 198, 2, 3, 25, 24, 24, 4, 200, 2]
# fmt: on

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
_ARBITRARY_TOOL_CALL_ID_EXPECTED = Tokenized(
    tokens=_ARBITRARY_TOOL_CALL_ID_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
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
_SYSTEM_THEN_AUDIO_USER_EXPECTED_V2 = Tokenized(
    tokens=_SYSTEM_THEN_AUDIO_USER_TOKENS, audios=[_SILENT_AUDIO], media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_EXPECTED = Tokenized(
    tokens=_SHARED_TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_TRUNCATION_DROP_FIRST_ASSISTANT_EXPECTED = Tokenized(
    tokens=_SHARED_TRUNCATION_DROP_FIRST_ASSISTANT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_TRUNCATION_START_WITH_ASSISTANT_EXPECTED = Tokenized(
    tokens=_SHARED_TRUNCATION_START_WITH_ASSISTANT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_TRUNCATION_DROP_BY_CHUNK_1_EXPECTED = Tokenized(
    tokens=_SHARED_TRUNCATION_DROP_BY_CHUNK_1_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_TRUNCATION_DROP_BY_CHUNK_2_EXPECTED = Tokenized(
    tokens=_SHARED_TRUNCATION_DROP_BY_CHUNK_2_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_TRUNCATION_FULL_CONVO_EXPECTED = Tokenized(
    tokens=_SHARED_TRUNCATION_FULL_CONVO_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_TOOL_CALL_AND_CONTENT_EXPECTED = Tokenized(
    tokens=_SHARED_TOOL_CALL_AND_CONTENT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_PREFIXED_TOOL_CALL_AND_CONTENT_EXPECTED = Tokenized(
    tokens=_SHARED_PREFIXED_TOOL_CALL_AND_CONTENT_TOKENS,
    prefix_ids=[198, 149, 198, 150, 9, 216, 149, 32, 223, 225, 9, 216, 150, 32, 223, 225],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_SHARED_TOOL_CALLS_WITH_TWO_RESULTS_EXPECTED = Tokenized(
    tokens=_SHARED_TOOL_CALLS_WITH_TWO_RESULTS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_SYSTEM_LIST_CONTENT_EXPECTED = Tokenized(
    tokens=_SHARED_SYSTEM_LIST_CONTENT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_CALL_WITH_ID_BEFORE_LAST_USER_EXPECTED = Tokenized(
    tokens=_SHARED_CALL_WITH_ID_BEFORE_LAST_USER_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SHARED_PREFIXED_TEXT_EXPECTED = Tokenized(
    tokens=_SHARED_PREFIXED_TEXT_TOKENS,
    prefix_ids=[204, 201, 208, 208, 211],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_TOOL_RESULT_TEXT_EXPECTED = Tokenized(
    tokens=_TOOL_RESULT_TEXT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TOOL_RESULT_TEXT_CHUNKS_EXPECTED = Tokenized(
    tokens=_TOOL_RESULT_TEXT_CHUNKS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TOOL_RESULT_IMAGE_EXPECTED = Tokenized(
    tokens=_TOOL_RESULT_IMAGE_TOKENS, images=[_RED_4X4_IMAGE], media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_NON_ASCII_CALL_ARGUMENTS_EXPECTED = Tokenized(
    tokens=_NON_ASCII_CALL_ARGUMENTS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TOOLS_BEFORE_FIRST_USER_EXPECTED = Tokenized(
    tokens=_TOOLS_BEFORE_FIRST_USER_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)

_IMAGE_USER_TEXT = f"<s>{_SETTINGS_BLOCK}[INST][IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]a[/INST]"
_AUDIO_USER_TEXT = f"<s>{_SETTINGS_BLOCK}[INST][BEGIN_AUDIO][AUDIO][AUDIO][/INST]"
_TEXT_THEN_AUDIO_USER_TEXT = f"<s>{_SETTINGS_BLOCK}[INST]a[BEGIN_AUDIO][AUDIO][AUDIO][/INST]"
_MULTI_IMAGE_USER_TEXT = (
    f"<s>{_SETTINGS_BLOCK}[INST][IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END][IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END][/INST]"
)
_MULTITURN_IMAGE_TEXT = (
    f"<s>{_SETTINGS_BLOCK}[INST][IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END][/INST]b</s>"
    f"[INST][IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END][/INST]d</s>"
)
_MULTI_AUDIO_USER_TEXT = f"<s>{_SETTINGS_BLOCK}[INST][BEGIN_AUDIO][AUDIO][AUDIO][BEGIN_AUDIO][AUDIO][AUDIO][/INST]"
_MULTITURN_AUDIO_TEXT = (
    f"<s>{_SETTINGS_BLOCK}[INST][BEGIN_AUDIO][AUDIO][AUDIO][/INST]b</s>[INST][BEGIN_AUDIO][AUDIO][AUDIO][/INST]d</s>"
)
_ARBITRARY_TOOL_CALL_ID_TEXT = (
    f"<s>{_SETTINGS_BLOCK}[INST]a[/INST][TOOL_CALLS]f[ARGS]{{}}</s>[TOOL_RESULTS]b[/TOOL_RESULTS]"
)
_SYSTEM_AUDIO_TEXT = (
    f"<s>[SYSTEM_PROMPT]System with content[BEGIN_AUDIO][AUDIO][AUDIO][/SYSTEM_PROMPT]"
    f"{_SETTINGS_BLOCK}[INST]Hello[/INST]"
)
_USER_AUDIO_URL_TEXT = f"<s>{_SETTINGS_BLOCK}[INST]Here is content[BEGIN_AUDIO][AUDIO][AUDIO][/INST]"
_USER_IMAGE_URL_TEXT = f"<s>{_SETTINGS_BLOCK}[INST][IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]Here is content[/INST]"
_SYSTEM_THEN_AUDIO_USER_TEXT = (
    f"<s>[SYSTEM_PROMPT]hello[/SYSTEM_PROMPT]{_SETTINGS_BLOCK}[INST][BEGIN_AUDIO][AUDIO][AUDIO][/INST]"
)


_SHARED_TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_TEXT = (
    "<s>[SYSTEM_PROMPT]a[/SYSTEM_PROMPT][SYSTEM_PROMPT]a[/SYSTEM_PROMPT][INST]bbbbbbb[/INST]"
)
_SHARED_TRUNCATION_DROP_FIRST_ASSISTANT_TEXT = "<s>[INST]a[/INST][INST]aaaaaaa[/INST]"
_SHARED_TRUNCATION_START_WITH_ASSISTANT_TEXT = "<s>[INST]aaaaaaa[/INST]"
_SHARED_TRUNCATION_DROP_BY_CHUNK_1_TEXT = "<s>[INST]a[/INST]bbbbbbb</s>"
_SHARED_TRUNCATION_DROP_BY_CHUNK_2_TEXT = "<s>[INST]aaaaaaa[/INST]"
_SHARED_TRUNCATION_FULL_CONVO_TEXT = (
    "<s>[SYSTEM_PROMPT]a[/SYSTEM_PROMPT][INST]a[/INST]a</s>[SYSTEM_PROMPT]b[/SYSTEM_PROMPT][INST]a[/INST]"
)
_SHARED_TOOL_CALL_AND_CONTENT_TEXT = (
    '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "t1", "description": "", "parameters": {}'
    '}}, {"type": "function", "function": {"name": "t2", "description": "", "parameters": {}'
    '}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
    "[INST]a[/INST]b1b2[TOOL_CALLS]t1[ARGS]{}[TOOL_CALLS]t2[ARGS]{}</s>"
)
_SHARED_PREFIXED_TOOL_CALL_AND_CONTENT_TEXT = (
    '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "t1", "description": "", "parameters": {}'
    '}}, {"type": "function", "function": {"name": "t2", "description": "", "parameters": {}'
    '}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
    "[INST]a[/INST]b1b2[TOOL_CALLS]t1[ARGS]{}[TOOL_CALLS]t2[ARGS]{}"
)
_SHARED_TOOL_CALLS_WITH_TWO_RESULTS_TEXT = (
    '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "t1", "description": "", "parameters": {}'
    '}}, {"type": "function", "function": {"name": "t2", "description": "", "parameters": {}'
    '}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
    "[INST]a[/INST]b1b2[TOOL_CALLS]t1[ARGS]{}[TOOL_CALLS]t2[ARGS]{}</s>[TOOL_RESULTS]r1[/"
    "TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]"
)
_SHARED_SYSTEM_LIST_CONTENT_TEXT = (
    '<s>[SYSTEM_PROMPT]s[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]a[/INST]'
)
_SHARED_CALL_WITH_ID_BEFORE_LAST_USER_TEXT = (
    '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]a[/INST]['
    'TOOL_CALLS]a_a_a[ARGS]"blabla"</s>[INST]c[/INST]'
)
_SHARED_PREFIXED_TEXT_TEXT = '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]a[/INST]hello'
_TOOL_RESULT_TEXT_TEXT = (
    f"<s>{_SETTINGS_BLOCK}[INST]a[/INST][TOOL_CALLS]F1[ARGS]{{}}</s>[TOOL_RESULTS]R1[/TOOL_RESULTS]"
)
_TOOL_RESULT_TEXT_CHUNKS_TEXT = (
    f"<s>{_SETTINGS_BLOCK}[INST]a[/INST][TOOL_CALLS]F1[ARGS]{{}}</s>[TOOL_RESULTS]R1R2[/TOOL_RESULTS]"
)
_TOOL_RESULT_IMAGE_TEXT = (
    f"<s>{_SETTINGS_BLOCK}[INST]a[/INST][TOOL_CALLS]F1[ARGS]{{}}</s>"
    "[TOOL_RESULTS][IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END][/TOOL_RESULTS]"
)
_NON_ASCII_CALL_ARGUMENTS_TEXT = f'<s>{_SETTINGS_BLOCK}[INST]a[/INST][TOOL_CALLS]f[ARGS]{{"x": "é"}}</s>'
_TOOLS_BEFORE_FIRST_USER_TEXT = (
    '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "", '
    f'"parameters": {{}}}}}}][/AVAILABLE_TOOLS]{_SETTINGS_BLOCK}[INST]a[/INST]b</s>[INST]c[/INST]'
)


@pytest.fixture(scope="module")
def default_tokenizer() -> InstructTokenizerV15:
    r"""Synthetic formatting-only tokenizer; its IDs are not released-vocabulary evidence."""
    model_settings_builder = ModelSettingsBuilder(
        reasoning_effort=ReasoningEffortEnumBuilder(
            values=list(ReasoningEffort),
            default=list(ReasoningEffort)[0],
        )
    )
    tekkenizer = Tekkenizer(
        vocab=quick_vocab(extra_toks=[b"a", b"b", b"c", b"f", b"de"]),
        special_tokens=get_special_tokens(tokenizer_version=TokenizerVersion.v15, add_think=True),
        pattern=r".+",
        vocab_size=256 + 100,
        num_special_tokens=100,
        version=TokenizerVersion.v15,
        model_settings_builder=model_settings_builder,
    )
    return InstructTokenizerV15(tokenizer=tekkenizer)


@pytest.fixture(scope="module")
def image_tokenizer() -> InstructTokenizerV15:
    r"""Synthetic v15 tokenizer with an image encoder; its IDs are not released-vocabulary evidence."""
    model_settings_builder = ModelSettingsBuilder(
        reasoning_effort=ReasoningEffortEnumBuilder(
            values=list(ReasoningEffort),
            default=list(ReasoningEffort)[0],
        )
    )
    tekkenizer = Tekkenizer(
        vocab=quick_vocab(extra_toks=[b"a", b"b", b"c", b"f", b"de"]),
        special_tokens=get_special_tokens(tokenizer_version=TokenizerVersion.v15, add_think=True),
        pattern=r".+",
        vocab_size=256 + 100,
        num_special_tokens=100,
        version=TokenizerVersion.v15,
        model_settings_builder=model_settings_builder,
    )
    return InstructTokenizerV15(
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
def audio_tokenizer() -> InstructTokenizerV15:
    r"""Synthetic v15 tokenizer with an audio encoder; its IDs are not released-vocabulary evidence."""
    model_settings_builder = ModelSettingsBuilder(
        reasoning_effort=ReasoningEffortEnumBuilder(
            values=list(ReasoningEffort),
            default=list(ReasoningEffort)[0],
        )
    )
    tekkenizer = Tekkenizer(
        vocab=quick_vocab(extra_toks=[b"a", b"b", b"c", b"f", b"de"]),
        special_tokens=get_special_tokens(tokenizer_version=TokenizerVersion.v15, add_think=False, add_audio=True),
        pattern=r".+",
        vocab_size=256 + 100,
        num_special_tokens=100,
        version=TokenizerVersion.v15,
        model_settings_builder=model_settings_builder,
    )
    return InstructTokenizerV15(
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
            partial(build_system_text_request, settings=_SETTINGS),
            _SYSTEM_TEXT_EXPECTED,
            _SYSTEM_TEXT_TEXT,
            id="default-system-text",
        ),
        pytest.param(
            "default",
            partial(build_system_text_chunk_request, settings=_SETTINGS),
            _SYSTEM_TEXT_EXPECTED,
            _SYSTEM_TEXT_TEXT,
            id="default-system-text-chunk",
        ),
        pytest.param(
            "default",
            partial(build_normal_request, settings=_SETTINGS),
            _SHARED_NORMAL_EXPECTED,
            _SHARED_NORMAL_TEXT,
            id="default-shared-normal",
        ),
        pytest.param(
            "default",
            partial(build_tools_singleturn_request, settings=_SETTINGS),
            _SHARED_TOOLS_SINGLETURN_EXPECTED,
            _SHARED_TOOLS_SINGLETURN_TEXT,
            id="default-shared-tools-singleturn",
        ),
        pytest.param(
            "default",
            partial(build_tools_multiturn_request, settings=_SETTINGS),
            _SHARED_TOOLS_MULTITURN_EXPECTED,
            _SHARED_TOOLS_MULTITURN_TEXT,
            id="default-shared-tools-multiturn",
        ),
        pytest.param(
            "default",
            partial(build_system_message_request, settings=_SETTINGS),
            _SHARED_SYSTEM_MESSAGE_EXPECTED,
            _SHARED_SYSTEM_MESSAGE_TEXT,
            id="default-shared-system-message",
        ),
        pytest.param(
            "default",
            partial(build_system_message_multiturn_request, settings=_SETTINGS),
            _SHARED_SYSTEM_MESSAGE_MULTITURN_EXPECTED,
            _SHARED_SYSTEM_MESSAGE_MULTITURN_TEXT,
            id="default-shared-system-message-multiturn",
        ),
        pytest.param(
            "default",
            partial(build_system_message_prefixed_final_request, settings=_SETTINGS),
            _SHARED_SYSTEM_MESSAGE_PREFIXED_FINAL_EXPECTED,
            _SHARED_SYSTEM_MESSAGE_PREFIXED_FINAL_TEXT,
            id="default-shared-system-message-prefixed-final",
        ),
        pytest.param(
            "default",
            partial(build_system_message_tools_multiturn_request, settings=_SETTINGS),
            _SHARED_SYSTEM_MESSAGE_TOOLS_MULTITURN_EXPECTED,
            _SHARED_SYSTEM_MESSAGE_TOOLS_MULTITURN_TEXT,
            id="default-shared-system-message-tools-multiturn",
        ),
        pytest.param(
            "default",
            partial(build_tool_message_request, settings=_SETTINGS),
            _SHARED_TOOL_MESSAGE_EXPECTED,
            _SHARED_TOOL_MESSAGE_TEXT,
            id="default-shared-tool-message",
        ),
        pytest.param(
            "default",
            partial(build_assistant_tool_calls_request, settings=_SETTINGS),
            _SHARED_ASSISTANT_TOOL_CALLS_EXPECTED,
            _SHARED_ASSISTANT_TOOL_CALLS_TEXT,
            id="default-shared-assistant-tool-calls",
        ),
        pytest.param(
            "default",
            partial(build_assistant_list_content_request, settings=_SETTINGS),
            _SHARED_ASSISTANT_LIST_CONTENT_EXPECTED,
            _SHARED_ASSISTANT_LIST_CONTENT_TEXT,
            id="default-shared-assistant-list-content",
        ),
        pytest.param(
            "default",
            partial(build_system_and_user_words_request, settings=_SETTINGS),
            _SHARED_SYSTEM_AND_USER_WORDS_EXPECTED,
            _SHARED_SYSTEM_AND_USER_WORDS_TEXT,
            id="default-shared-system-and-user-words",
        ),
        pytest.param(
            "default",
            partial(build_truncation_last_user_at_limit_request, settings=_SETTINGS, truncate_at_max_tokens=39),
            _SHARED_TRUNCATION_LAST_USER_AT_LIMIT_EXPECTED,
            _SHARED_TRUNCATION_LAST_USER_AT_LIMIT_TEXT,
            id="default-shared-truncation-last-user-at-limit",
        ),
        pytest.param(
            "image",
            partial(build_image_user_request, settings=_SETTINGS),
            _IMAGE_USER_EXPECTED,
            _IMAGE_USER_TEXT,
            id="image-shared-image-user",
        ),
        pytest.param(
            "image",
            partial(build_text_then_image_user_request, settings=_SETTINGS),
            _IMAGE_USER_EXPECTED,
            _IMAGE_USER_TEXT,
            id="image-shared-text-then-image-user",
        ),
        pytest.param(
            "audio",
            partial(build_audio_user_request, settings=_SETTINGS),
            _AUDIO_USER_EXPECTED,
            _AUDIO_USER_TEXT,
            id="audio-shared-audio-user",
        ),
        pytest.param(
            "audio",
            partial(build_text_then_audio_user_request, settings=_SETTINGS),
            _TEXT_THEN_AUDIO_USER_EXPECTED,
            _TEXT_THEN_AUDIO_USER_TEXT,
            id="audio-shared-text-then-audio-user",
        ),
        pytest.param(
            "image",
            partial(build_multi_image_user_request, settings=_SETTINGS),
            _MULTI_IMAGE_USER_EXPECTED,
            _MULTI_IMAGE_USER_TEXT,
            id="image-shared-multi-image-user",
        ),
        pytest.param(
            "image",
            partial(build_multiturn_image_request, settings=_SETTINGS),
            _MULTITURN_IMAGE_EXPECTED,
            _MULTITURN_IMAGE_TEXT,
            id="image-shared-multiturn-image",
        ),
        pytest.param(
            "audio",
            partial(build_multi_audio_user_request, settings=_SETTINGS),
            _MULTI_AUDIO_USER_EXPECTED,
            _MULTI_AUDIO_USER_TEXT,
            id="audio-shared-multi-audio-user",
        ),
        pytest.param(
            "audio",
            partial(build_multiturn_audio_request, settings=_SETTINGS),
            _MULTITURN_AUDIO_EXPECTED,
            _MULTITURN_AUDIO_TEXT,
            id="audio-shared-multiturn-audio",
        ),
        pytest.param(
            "default",
            partial(build_arbitrary_tool_call_id_request, "x", settings=_SETTINGS),
            _ARBITRARY_TOOL_CALL_ID_EXPECTED,
            _ARBITRARY_TOOL_CALL_ID_TEXT,
            id="default-shared-arbitrary-tool-call-id",
        ),
        pytest.param(
            "default",
            partial(build_arbitrary_tool_call_id_request, "call/id-1", settings=_SETTINGS),
            _ARBITRARY_TOOL_CALL_ID_EXPECTED,
            _ARBITRARY_TOOL_CALL_ID_TEXT,
            id="default-shared-arbitrary-tool-call-id-slash",
        ),
        pytest.param(
            "default",
            partial(build_tool_result_text_request, settings=_SETTINGS),
            _TOOL_RESULT_TEXT_EXPECTED,
            _TOOL_RESULT_TEXT_TEXT,
            id="default-shared-tool-result-text",
        ),
        pytest.param(
            "default",
            partial(build_tool_result_text_chunks_request, settings=_SETTINGS),
            _TOOL_RESULT_TEXT_CHUNKS_EXPECTED,
            _TOOL_RESULT_TEXT_CHUNKS_TEXT,
            id="default-shared-tool-result-text-chunks",
        ),
        pytest.param(
            "image",
            partial(build_tool_result_image_request, settings=_SETTINGS),
            _TOOL_RESULT_IMAGE_EXPECTED,
            _TOOL_RESULT_IMAGE_TEXT,
            id="image-shared-tool-result-image",
        ),
        pytest.param(
            "default",
            partial(build_non_ascii_call_arguments_request, "123456789", settings=_SETTINGS),
            _NON_ASCII_CALL_ARGUMENTS_EXPECTED,
            _NON_ASCII_CALL_ARGUMENTS_TEXT,
            id="default-shared-non-ascii-call-arguments",
        ),
        pytest.param(
            "default",
            partial(build_tools_before_first_user_request, settings=_SETTINGS),
            _TOOLS_BEFORE_FIRST_USER_EXPECTED,
            _TOOLS_BEFORE_FIRST_USER_TEXT,
            id="default-shared-tools-before-first-user",
        ),
        pytest.param(
            "audio",
            partial(build_system_audio_request, settings=_SETTINGS),
            _SYSTEM_AUDIO_EXPECTED,
            _SYSTEM_AUDIO_TEXT,
            id="audio-shared-system-audio",
        ),
        pytest.param(
            "audio",
            partial(build_user_audio_url_request, settings=_SETTINGS),
            _USER_AUDIO_URL_EXPECTED,
            _USER_AUDIO_URL_TEXT,
            id="audio-shared-user-audio-url",
        ),
        pytest.param(
            "image",
            partial(build_user_image_url_request, settings=_SETTINGS),
            _USER_IMAGE_URL_EXPECTED,
            _USER_IMAGE_URL_TEXT,
            id="image-shared-user-image-url",
        ),
        pytest.param(
            "audio",
            partial(build_system_then_audio_user_request, settings=_SETTINGS),
            _SYSTEM_THEN_AUDIO_USER_EXPECTED_V2,
            _SYSTEM_THEN_AUDIO_USER_TEXT,
            id="audio-shared-system-then-audio-user",
        ),
        pytest.param(
            "audio",
            partial(build_system_then_audio_user_request, num_samples=1600, sampling_rate=16_000, settings=_SETTINGS),
            _SYSTEM_THEN_AUDIO_USER_EXPECTED_V2,
            _SYSTEM_THEN_AUDIO_USER_TEXT,
            id="audio-shared-system-then-audio-user-1600",
        ),
        pytest.param(
            "default",
            partial(build_truncation_keep_sys_and_last_message_request, settings=_SETTINGS),
            _SHARED_TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_EXPECTED,
            _SHARED_TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_TEXT,
            id="default-shared-truncation-keep-sys-and-last-message",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_keep_sys_and_last_message_request, settings=_SETTINGS),
            _SHARED_TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_EXPECTED,
            _SHARED_TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_TEXT,
            id="audio-shared-truncation-keep-sys-and-last-message",
        ),
        pytest.param(
            "default",
            partial(build_truncation_drop_first_assistant_request, settings=_SETTINGS),
            _SHARED_TRUNCATION_DROP_FIRST_ASSISTANT_EXPECTED,
            _SHARED_TRUNCATION_DROP_FIRST_ASSISTANT_TEXT,
            id="default-shared-truncation-drop-first-assistant",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_drop_first_assistant_request, settings=_SETTINGS),
            _SHARED_TRUNCATION_DROP_FIRST_ASSISTANT_EXPECTED,
            _SHARED_TRUNCATION_DROP_FIRST_ASSISTANT_TEXT,
            id="audio-shared-truncation-drop-first-assistant",
        ),
        pytest.param(
            "default",
            partial(build_truncation_start_with_assistant_request, settings=_SETTINGS),
            _SHARED_TRUNCATION_START_WITH_ASSISTANT_EXPECTED,
            _SHARED_TRUNCATION_START_WITH_ASSISTANT_TEXT,
            id="default-shared-truncation-start-with-assistant",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_start_with_assistant_request, settings=_SETTINGS),
            _SHARED_TRUNCATION_START_WITH_ASSISTANT_EXPECTED,
            _SHARED_TRUNCATION_START_WITH_ASSISTANT_TEXT,
            id="audio-shared-truncation-start-with-assistant",
        ),
        pytest.param(
            "default",
            partial(build_truncation_drop_by_chunk_1_request, settings=_SETTINGS),
            _SHARED_TRUNCATION_DROP_BY_CHUNK_1_EXPECTED,
            _SHARED_TRUNCATION_DROP_BY_CHUNK_1_TEXT,
            id="default-shared-truncation-drop-by-chunk-1",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_drop_by_chunk_1_request, settings=_SETTINGS),
            _SHARED_TRUNCATION_DROP_BY_CHUNK_1_EXPECTED,
            _SHARED_TRUNCATION_DROP_BY_CHUNK_1_TEXT,
            id="audio-shared-truncation-drop-by-chunk-1",
        ),
        pytest.param(
            "default",
            partial(build_truncation_drop_by_chunk_2_request, settings=_SETTINGS),
            _SHARED_TRUNCATION_DROP_BY_CHUNK_2_EXPECTED,
            _SHARED_TRUNCATION_DROP_BY_CHUNK_2_TEXT,
            id="default-shared-truncation-drop-by-chunk-2",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_drop_by_chunk_2_request, settings=_SETTINGS),
            _SHARED_TRUNCATION_DROP_BY_CHUNK_2_EXPECTED,
            _SHARED_TRUNCATION_DROP_BY_CHUNK_2_TEXT,
            id="audio-shared-truncation-drop-by-chunk-2",
        ),
        pytest.param(
            "default",
            partial(build_truncation_full_convo_request, settings=_SETTINGS),
            _SHARED_TRUNCATION_FULL_CONVO_EXPECTED,
            _SHARED_TRUNCATION_FULL_CONVO_TEXT,
            id="default-shared-truncation-full-convo",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_full_convo_request, settings=_SETTINGS),
            _SHARED_TRUNCATION_FULL_CONVO_EXPECTED,
            _SHARED_TRUNCATION_FULL_CONVO_TEXT,
            id="audio-shared-truncation-full-convo",
        ),
        pytest.param(
            "default",
            partial(build_tool_call_and_content_request, settings=_SETTINGS),
            _SHARED_TOOL_CALL_AND_CONTENT_EXPECTED,
            _SHARED_TOOL_CALL_AND_CONTENT_TEXT,
            id="default-shared-tool-call-and-content",
        ),
        pytest.param(
            "audio",
            partial(build_tool_call_and_content_request, settings=_SETTINGS),
            _SHARED_TOOL_CALL_AND_CONTENT_EXPECTED,
            _SHARED_TOOL_CALL_AND_CONTENT_TEXT,
            id="audio-shared-tool-call-and-content",
        ),
        pytest.param(
            "default",
            partial(build_prefixed_tool_call_and_content_request, settings=_SETTINGS),
            _SHARED_PREFIXED_TOOL_CALL_AND_CONTENT_EXPECTED,
            _SHARED_PREFIXED_TOOL_CALL_AND_CONTENT_TEXT,
            id="default-shared-prefixed-tool-call-and-content",
        ),
        pytest.param(
            "audio",
            partial(build_prefixed_tool_call_and_content_request, settings=_SETTINGS),
            _SHARED_PREFIXED_TOOL_CALL_AND_CONTENT_EXPECTED,
            _SHARED_PREFIXED_TOOL_CALL_AND_CONTENT_TEXT,
            id="audio-shared-prefixed-tool-call-and-content",
        ),
        pytest.param(
            "default",
            partial(build_tool_calls_with_two_results_request, settings=_SETTINGS),
            _SHARED_TOOL_CALLS_WITH_TWO_RESULTS_EXPECTED,
            _SHARED_TOOL_CALLS_WITH_TWO_RESULTS_TEXT,
            id="default-shared-tool-calls-with-two-results",
        ),
        pytest.param(
            "audio",
            partial(build_tool_calls_with_two_results_request, settings=_SETTINGS),
            _SHARED_TOOL_CALLS_WITH_TWO_RESULTS_EXPECTED,
            _SHARED_TOOL_CALLS_WITH_TWO_RESULTS_TEXT,
            id="audio-shared-tool-calls-with-two-results",
        ),
        pytest.param(
            "default",
            partial(build_system_list_content_request, settings=_SETTINGS),
            _SHARED_SYSTEM_LIST_CONTENT_EXPECTED,
            _SHARED_SYSTEM_LIST_CONTENT_TEXT,
            id="default-shared-system-list-content",
        ),
        pytest.param(
            "default",
            partial(build_call_with_id_before_last_user_request, settings=_SETTINGS),
            _SHARED_CALL_WITH_ID_BEFORE_LAST_USER_EXPECTED,
            _SHARED_CALL_WITH_ID_BEFORE_LAST_USER_TEXT,
            id="default-shared-call-with-id-before-last-user",
        ),
        pytest.param(
            "default",
            partial(build_prefixed_text_request, "hello", settings=_SETTINGS),
            _SHARED_PREFIXED_TEXT_EXPECTED,
            _SHARED_PREFIXED_TEXT_TEXT,
            id="default-shared-prefixed-text",
        ),
        pytest.param(
            "default",
            partial(build_trailing_spaces_assistant_request, prefix=False, settings=_SETTINGS),
            _SHARED_TRAILING_SPACES_KEPT_EXPECTED,
            _SHARED_TRAILING_SPACES_KEPT_TEXT,
            id="default-shared-trailing-spaces-kept",
        ),
        pytest.param(
            "default",
            partial(build_trailing_spaces_assistant_request, prefix=True, settings=_SETTINGS),
            _SHARED_PREFIX_TRAILING_SPACES_STRIPPED_EXPECTED,
            _SHARED_PREFIX_TRAILING_SPACES_STRIPPED_TEXT,
            id="default-shared-prefix-trailing-spaces-stripped",
        ),
        pytest.param(
            "default",
            partial(build_trailing_spaces_assistant_chunk_request, prefix=False, settings=_SETTINGS),
            _SHARED_TRAILING_SPACES_KEPT_EXPECTED,
            _SHARED_TRAILING_SPACES_KEPT_TEXT,
            id="default-shared-chunk-trailing-spaces-kept",
        ),
        pytest.param(
            "default",
            partial(build_trailing_spaces_assistant_chunk_request, prefix=True, settings=_SETTINGS),
            _SHARED_PREFIX_CHUNK_TRAILING_SPACES_KEPT_EXPECTED,
            _SHARED_PREFIX_CHUNK_TRAILING_SPACES_KEPT_TEXT,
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
    r"""Preserve complete v15 encodings for each configuration and request."""
    tokenizer: InstructTokenizerV15 = request.getfixturevalue(argname=f"{config}_tokenizer")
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
            partial(build_none_content_no_calls_request, settings=_SETTINGS),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="default-shared-none-content-no-calls",
        ),
        pytest.param(
            "default",
            partial(build_none_content_empty_calls_request, settings=_SETTINGS),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="default-shared-none-content-empty-calls",
        ),
        pytest.param(
            "default",
            partial(build_empty_content_no_calls_request, settings=_SETTINGS),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="default-shared-empty-content-no-calls",
        ),
        pytest.param(
            "default",
            partial(build_empty_content_empty_calls_request, settings=_SETTINGS),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="default-shared-empty-content-empty-calls",
        ),
        pytest.param(
            "default",
            partial(build_truncation_system_prompt_too_long_request, settings=_SETTINGS),
            TokenizerException,
            _TRUNCATION_FAILED_MESSAGE,
            id="default-shared-truncation-system-prompt-too-long",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_system_prompt_too_long_request, settings=_SETTINGS),
            TokenizerException,
            _TRUNCATION_FAILED_MESSAGE,
            id="audio-shared-truncation-system-prompt-too-long",
        ),
        pytest.param(
            "default",
            partial(build_truncation_last_user_too_long_request, settings=_SETTINGS),
            TokenizerException,
            _TRUNCATION_FAILED_MESSAGE,
            id="default-shared-truncation-last-user-too-long",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_last_user_too_long_request, settings=_SETTINGS),
            TokenizerException,
            _TRUNCATION_FAILED_MESSAGE,
            id="audio-shared-truncation-last-user-too-long",
        ),
        pytest.param(
            "default",
            partial(build_truncation_last_user_one_over_request, settings=_SETTINGS),
            TokenizerException,
            _TRUNCATION_FAILED_MESSAGE,
            id="default-shared-truncation-last-user-one-over",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_last_user_one_over_request, settings=_SETTINGS),
            TokenizerException,
            _TRUNCATION_FAILED_MESSAGE,
            id="audio-shared-truncation-last-user-one-over",
        ),
        pytest.param(
            "default",
            partial(build_system_think_request, settings=_SETTINGS),
            TokenizerException,
            _SYSTEM_THINK_MESSAGE,
            id="default-system-think",
        ),
        pytest.param(
            "default",
            partial(build_system_text_then_think_request, settings=_SETTINGS),
            TokenizerException,
            _SYSTEM_THINK_MESSAGE,
            id="default-system-text-then-think",
        ),
        pytest.param(
            "default",
            partial(build_empty_assistant_request, settings=_SETTINGS),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="default-shared-empty-assistant",
        ),
        pytest.param(
            "audio",
            partial(build_empty_assistant_request, settings=_SETTINGS),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="audio-shared-empty-assistant",
        ),
        pytest.param(
            "default",
            partial(build_normal_request, settings=None),
            InvalidRequestException,
            _REASONING_EFFORT_REQUIRED_MESSAGE,
            id="default-shared-normal-no-settings",
        ),
        pytest.param(
            "default",
            partial(build_system_think_chunk_request, settings=_SETTINGS),
            TokenizerException,
            _SYSTEM_THINK_MESSAGE,
            id="default-shared-system-think-chunk",
        ),
    ],
)
def test_encode_instruct_rejected(
    request: pytest.FixtureRequest,
    config: str,
    request_builder: Callable[[], InstructRequest[ChatMessage, Tool]],
    expected_exception: type[Exception],
    expected_message: str | None,
) -> None:
    r"""Preserve direct v15 exception types and specified messages."""
    tokenizer: InstructTokenizerV15 = request.getfixturevalue(argname=f"{config}_tokenizer")
    instruct_request = request_builder()

    with pytest.raises(expected_exception=expected_exception, match=expected_message):
        tokenizer.encode_instruct(request=instruct_request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)


# --- Model settings and JSON schema tests (encode_instruct) ---


def _build_v15_tekkenizer(model_settings_builder: ModelSettingsBuilder | None) -> Tekkenizer:
    r"""Build a v15 Tekkenizer with the given model settings builder."""
    return Tekkenizer(
        vocab=quick_vocab(extra_toks=[b"a", b"b", b"c", b"f", b"de"]),
        special_tokens=get_special_tokens(tokenizer_version=TokenizerVersion.v15, add_think=True),
        pattern=r".+",
        vocab_size=256 + 100,
        num_special_tokens=100,
        version=TokenizerVersion.v15,
        model_settings_builder=model_settings_builder,
    )


def _build_v15_instruct_tokenizer(model_settings_builder: ModelSettingsBuilder | None) -> InstructTokenizerV15:
    r"""Build an InstructTokenizerV15 with the given model settings builder."""
    return InstructTokenizerV15(tokenizer=_build_v15_tekkenizer(model_settings_builder=model_settings_builder))


@pytest.fixture(scope="module")
def instruct_tokenizer_no_settings() -> InstructTokenizerV15:
    r"""Synthetic v15 tokenizer without model settings support."""
    return _build_v15_instruct_tokenizer(model_settings_builder=ModelSettingsBuilder.none())


@pytest.fixture(scope="module")
def instruct_tokenizer_json_schema() -> InstructTokenizerV15:
    r"""Synthetic v15 tokenizer with JSON schema support only."""
    return _build_v15_instruct_tokenizer(model_settings_builder=ModelSettingsBuilder(json_schema=JSONSchemaBuilder()))


@pytest.fixture(scope="module")
def instruct_tokenizer_reasoning_and_json() -> InstructTokenizerV15:
    r"""Synthetic v15 tokenizer with both reasoning effort and JSON schema support."""
    return _build_v15_instruct_tokenizer(
        model_settings_builder=ModelSettingsBuilder(
            reasoning_effort=ReasoningEffortEnumBuilder(values=list(ReasoningEffort), default=ReasoningEffort.none),
            json_schema=JSONSchemaBuilder(),
        )
    )


_EXPECTED_TEXT_TOOLS_AND_REASONING = (
    "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]"
    '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "math_interpreter",'
    ' "description": "Get the value of an arithmetic expression.",'
    ' "parameters": {"type": "object", "properties": {"expression":'
    ' {"type": "string", "description": "Math expression."}}}}}]'
    '[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
    "[INST]U1[/INST]A1"
    "[TOOL_CALLS]F1[ARGS]{}[TOOL_CALLS]F2[ARGS]{}</s>"
    "[TOOL_RESULTS]R1[/TOOL_RESULTS]"
    "[TOOL_RESULTS]R2[/TOOL_RESULTS]A2</s>"
    "[INST]U2[/INST]"
)

_EXPECTED_TEXT_NO_TOOLS = (
    "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]"
    '[MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS]'
    "[INST]U1[/INST]A1"
    "[TOOL_CALLS]F1[ARGS]{}[TOOL_CALLS]F2[ARGS]{}</s>"
    "[TOOL_RESULTS]R1[/TOOL_RESULTS]"
    "[TOOL_RESULTS]R2[/TOOL_RESULTS]A2</s>"
    "[INST]U2[/INST]"
)

_EXPECTED_TEXT_NO_SETTINGS = (
    "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]"
    "[INST]U1[/INST]A1"
    "[TOOL_CALLS]F1[ARGS]{}[TOOL_CALLS]F2[ARGS]{}</s>"
    "[TOOL_RESULTS]R1[/TOOL_RESULTS]"
    "[TOOL_RESULTS]R2[/TOOL_RESULTS]A2</s>"
    "[INST]U2[/INST]"
)


def test_tools_and_reasoning_effort(default_tokenizer: InstructTokenizerV15) -> None:
    r"""Encode a request with tools and reasoning effort; verify the full decoded text."""
    request = build_tools_pipeline_request(settings=ModelSettings(reasoning_effort=ReasoningEffort.high))
    tokenized = default_tokenizer.encode_instruct(request=request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
    text = decode_keep(tokenizer=default_tokenizer, tokenized=tokenized)
    assert text == _EXPECTED_TEXT_TOOLS_AND_REASONING, text


def test_no_tools_and_reasoning_effort(default_tokenizer: InstructTokenizerV15) -> None:
    r"""Encode a request without tools but with reasoning effort; verify the decoded text."""
    request = build_no_tools_pipeline_request(settings=ModelSettings(reasoning_effort=ReasoningEffort.none))
    tokenized = default_tokenizer.encode_instruct(request=request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
    text = decode_keep(tokenizer=default_tokenizer, tokenized=tokenized)
    assert text == _EXPECTED_TEXT_NO_TOOLS, text


def test_no_settings_does_not_encode_model_settings(
    instruct_tokenizer_no_settings: InstructTokenizerV15,
) -> None:
    r"""Encode a request with no model settings support; verify no settings block appears."""
    request = build_no_tools_pipeline_request(settings=ModelSettings.none())
    tokenized = instruct_tokenizer_no_settings.encode_instruct(
        request=request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
    )
    text = decode_keep(tokenizer=instruct_tokenizer_no_settings, tokenized=tokenized)
    assert "[MODEL_SETTINGS]" not in text
    assert text == _EXPECTED_TEXT_NO_SETTINGS, text


@pytest.mark.parametrize(
    argnames="json_schema, expected_text",
    argvalues=[
        pytest.param(
            None,
            "<s>[INST]hi[/INST]",
            id="text",
        ),
        pytest.param(
            {"anyOf": [{"type": "object"}, {"type": "array"}]},
            '<s>[MODEL_SETTINGS]{"json_schema": {"anyOf": [{"type": "object"}, {"type": "array"}]}}'
            "[/MODEL_SETTINGS][INST]hi[/INST]",
            id="json_object",
        ),
        pytest.param(
            {"type": "object"},
            '<s>[MODEL_SETTINGS]{"json_schema": {"type": "object"}}[/MODEL_SETTINGS][INST]hi[/INST]',
            id="json_schema",
        ),
        pytest.param(
            {"type": "object", "description": "réponse"},
            '<s>[MODEL_SETTINGS]{"json_schema": {"type": "object", "description": "réponse"}}'
            "[/MODEL_SETTINGS][INST]hi[/INST]",
            id="json_schema_non_ascii",
        ),
    ],
)
def test_v15_encodes_json_schema_into_model_settings(
    instruct_tokenizer_json_schema: InstructTokenizerV15,
    json_schema: dict[str, Any] | None,
    expected_text: str,
) -> None:
    r"""Verify that JSON schemas in model settings are encoded into the settings block."""
    request = build_hi_user_request(settings=ModelSettings(json_schema=json_schema))
    tokenized = instruct_tokenizer_json_schema.encode_instruct(
        request=request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
    )
    text = decode_keep(tokenizer=instruct_tokenizer_json_schema, tokenized=tokenized)
    assert text == expected_text, text


def test_v15_rejects_invalid_json_schema_settings(
    instruct_tokenizer_json_schema: InstructTokenizerV15,
) -> None:
    r"""Verify that an invalid JSON schema in model settings raises."""
    request = build_no_tools_pipeline_request(settings=ModelSettings(json_schema={"type": 123}))
    with pytest.raises(expected_exception=InvalidRequestException, match="json_schema is not a valid JSON schema"):
        instruct_tokenizer_json_schema.encode_instruct(
            request=request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
        )


@pytest.mark.parametrize(
    argnames="reasoning_effort, json_schema, expected_text",
    argvalues=[
        pytest.param(
            ReasoningEffort.high,
            None,
            '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]hi[/INST]',
            id="text",
        ),
        pytest.param(
            ReasoningEffort.high,
            {"anyOf": [{"type": "object"}, {"type": "array"}]},
            '<s>[MODEL_SETTINGS]{"json_schema": {"anyOf": [{"type": "object"}, {"type": "array"}]}, '
            '"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]hi[/INST]',
            id="json_object",
        ),
        pytest.param(
            ReasoningEffort.none,
            {
                "type": "object",
                "properties": {"zeta": {"type": "string"}, "alpha": {"type": "number"}},
                "required": ["zeta", "alpha"],
            },
            '<s>[MODEL_SETTINGS]{"json_schema": {"type": "object", "properties": '
            '{"zeta": {"type": "string"}, "alpha": {"type": "number"}}, '
            '"required": ["zeta", "alpha"]}, "reasoning_effort": "none"}'
            "[/MODEL_SETTINGS][INST]hi[/INST]",
            id="json_schema",
        ),
    ],
)
def test_v15_encodes_reasoning_effort_and_json_schema_into_model_settings(
    instruct_tokenizer_reasoning_and_json: InstructTokenizerV15,
    reasoning_effort: ReasoningEffort,
    json_schema: dict[str, Any] | None,
    expected_text: str,
) -> None:
    r"""Verify that both reasoning effort and JSON schema are encoded together."""
    request = build_hi_user_request(settings=ModelSettings(reasoning_effort=reasoning_effort, json_schema=json_schema))
    tokenized = instruct_tokenizer_reasoning_and_json.encode_instruct(
        request=request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
    )
    text = decode_keep(tokenizer=instruct_tokenizer_reasoning_and_json, tokenized=tokenized)
    assert text == expected_text, text


_RED_IMG_TOKENS = "[IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]"


@pytest.mark.parametrize(
    argnames="content_factory, expected_tool_result, expected_num_images",
    argvalues=[
        pytest.param(
            lambda: [TextChunk(text="a"), build_red_image_chunk()],
            f"[TOOL_RESULTS]{_RED_IMG_TOKENS}a[/TOOL_RESULTS]",
            1,
            id="text-then-image",
        ),
        pytest.param(
            lambda: [TextChunk(text="a"), TextChunk(text="b"), build_red_image_chunk()],
            f"[TOOL_RESULTS]{_RED_IMG_TOKENS}ab[/TOOL_RESULTS]",
            1,
            id="two-texts-then-image",
        ),
        pytest.param(
            lambda: [build_red_image_chunk(), TextChunk(text="a")],
            f"[TOOL_RESULTS]{_RED_IMG_TOKENS}a[/TOOL_RESULTS]",
            1,
            id="image-then-text",
        ),
        pytest.param(
            lambda: [TextChunk(text="a"), build_red_image_chunk(), TextChunk(text="b")],
            f"[TOOL_RESULTS]a{_RED_IMG_TOKENS}b[/TOOL_RESULTS]",
            1,
            id="text-image-text",
        ),
        pytest.param(
            lambda: [TextChunk(text="a"), build_red_image_chunk(), build_red_image_chunk()],
            f"[TOOL_RESULTS]a{_RED_IMG_TOKENS}{_RED_IMG_TOKENS}[/TOOL_RESULTS]",
            2,
            id="text-then-two-images",
        ),
    ],
)
def test_v15_tool_message_image_ordering(
    image_tokenizer: InstructTokenizerV15,
    content_factory: Callable[[], list[ContentChunk]],
    expected_tool_result: str,
    expected_num_images: int,
) -> None:
    r"""Verify v15 places a single trailing tool-result image before leading text."""
    request = build_tool_result_request(content=content_factory(), settings=_SETTINGS)
    tokenized = image_tokenizer.encode_instruct(request=request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
    text = decode_keep(tokenizer=image_tokenizer, tokenized=tokenized)

    assert len(tokenized.images) == expected_num_images
    assert text.endswith(expected_tool_result), text
