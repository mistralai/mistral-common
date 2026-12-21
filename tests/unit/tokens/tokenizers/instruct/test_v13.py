r"""Direct formatting tests for the v13 instruct tokenizer."""

from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

from mistral_common.exceptions import TokenizerException
from mistral_common.protocol.instruct.chunk import (
    AudioURL,
    AudioURLChunk,
    ContentChunk,
    ImageURL,
    ImageURLChunk,
    TextChunk,
    ThinkChunk,
)
from mistral_common.protocol.instruct.messages import (
    AssistantMessage,
    ChatMessage,
    ToolMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.request import InstructRequest
from mistral_common.protocol.instruct.tool_calls import FunctionCall, Tool, ToolCall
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
from mistral_common.tokens.tokenizers.instruct import InstructTokenizerV13
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
from tests.unit.tokens.tokenizers.instruct.request_builders import (
    build_arbitrary_tool_call_id_request,
    build_assistant_list_content_request,
    build_assistant_text_chunk_request,
    build_assistant_text_request,
    build_assistant_tool_calls_request,
    build_audio_user_request,
    build_call_with_id_before_last_user_request,
    build_closed_think_request,
    build_closed_think_then_text_request,
    build_empty_assistant_request,
    build_empty_content_empty_calls_request,
    build_empty_content_no_calls_request,
    build_image_user_request,
    build_multi_audio_user_request,
    build_multi_image_user_request,
    build_multiturn_audio_request,
    build_multiturn_image_request,
    build_non_ascii_call_arguments_request,
    build_none_content_empty_calls_request,
    build_none_content_no_calls_request,
    build_normal_request,
    build_open_think_request,
    build_open_think_text_and_call_request,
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
    build_system_open_think_last_request,
    build_system_text_request,
    build_system_then_audio_user_request,
    build_system_think_between_text_request,
    build_system_two_closed_thinks_request,
    build_text_then_audio_user_request,
    build_text_then_image_user_request,
    build_tool_call_and_content_request,
    build_tool_calls_with_two_results_request,
    build_tool_message_request,
    build_tool_result_image_request,
    build_tool_result_text_chunks_request,
    build_tool_result_text_request,
    build_tools_before_first_user_request,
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
    build_user_audio_url_request,
    build_user_image_url_request,
)
from tests.utils.special_tokens import get_special_tokens, quick_vocab
from tests.utils.tokenized import assert_tokenized_equal, decode_keep

# fmt: off
_TOOL_RESULT_TEXT_TOKENS = [1, 3, 197, 4, 9, 170, 149, 32, 223, 225, 2, 7, 182, 149, 8]
_TOOL_RESULT_TEXT_CHUNKS_TOKENS = [1, 3, 197, 4, 9, 170, 149, 32, 223, 225, 2, 7, 182, 149, 182, 150, 8]
_CLOSED_THINK_TOKENS = [1, 3, 197, 4, 35, 184, 149, 36, 2]
_OPEN_THINK_TOKENS = [1, 3, 197, 4, 35, 184, 149, 2]
_ASSISTANT_TEXT_TOKENS = [1, 3, 197, 4, 165, 149, 2]
_PREFIXED_ASSISTANT_TEXT_TOKENS = [1, 3, 197, 4, 165, 149]
_PREFIXED_ASSISTANT_TEXT_PREFIX_IDS = [165, 149]
_CLOSED_THINK_THEN_TEXT_TOKENS = [1, 3, 197, 4, 35, 184, 149, 36, 165, 149, 2]
_OPEN_THINK_TEXT_AND_CALL_TOKENS = [
    1, 3, 197, 4, 35, 182, 149, 165, 149, 9, 170, 149, 32, 134, 223, 139, 197, 139, 158, 132, 149, 225, 134, 2
]
_SYSTEM_TEXT_TOKENS = [1, 17, 183, 149, 18, 3, 197, 4]
_SYSTEM_THINK_BETWEEN_TEXT_TOKENS = [1, 17, 183, 149, 35, 184, 183, 36, 183, 150, 18, 3, 197, 4]
_SYSTEM_TWO_CLOSED_THINKS_TOKENS = [
    1, 17, 183, 149, 183, 151, 35, 184, 183, 36, 35, 184, 183, 36, 183, 150, 18, 3, 197, 4
]
_SYSTEM_OPEN_THINK_LAST_TOKENS = [1, 17, 183, 149, 183, 151, 35, 184, 183, 18, 3, 197, 4]
_NON_ASCII_CALL_ARGUMENTS_TOKENS = [
    1, 3, 197, 4, 9, 202, 32, 223, 134, 220, 134, 158, 132, 134, 295, 269, 134, 225, 2
]
_TOOLS_BEFORE_FIRST_USER_TOKENS = [
    1, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144,
    132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132,
    134, 202, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132, 134, 134,
    144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 193, 6,
    3, 197, 4, 198, 2, 3, 199, 4
]
_SYSTEM_THEN_USER_AUDIO_TOKENS = [1, 17, 204, 201, 208, 208, 211, 18, 3, 25, 24, 24, 4]
_TOOL_RESULT_IMAGE_TOKENS = [1, 3, 197, 4, 9, 170, 149, 32, 223, 225, 2, 7, 10, 10, 12, 10, 10, 13, 8]
_ARBITRARY_TOOL_CALL_ID_TOKENS = [1, 3, 197, 4, 9, 202, 32, 223, 225, 2, 7, 198, 8]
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
_SYSTEM_THEN_AUDIO_USER_TOKENS = [1, 17, 204, 201, 208, 208, 211, 18, 3, 25, 24, 24, 4]
# fmt: on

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

_TOOL_RESULT_TEXT_EXPECTED = Tokenized(
    tokens=_TOOL_RESULT_TEXT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TOOL_RESULT_TEXT_CHUNKS_EXPECTED = Tokenized(
    tokens=_TOOL_RESULT_TEXT_CHUNKS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_CLOSED_THINK_EXPECTED = Tokenized(tokens=_CLOSED_THINK_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
_OPEN_THINK_EXPECTED = Tokenized(tokens=_OPEN_THINK_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
_ASSISTANT_TEXT_EXPECTED = Tokenized(tokens=_ASSISTANT_TEXT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
_PREFIXED_ASSISTANT_TEXT_EXPECTED = Tokenized(
    tokens=_PREFIXED_ASSISTANT_TEXT_TOKENS,
    prefix_ids=_PREFIXED_ASSISTANT_TEXT_PREFIX_IDS,
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_CLOSED_THINK_THEN_TEXT_EXPECTED = Tokenized(
    tokens=_CLOSED_THINK_THEN_TEXT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_OPEN_THINK_TEXT_AND_CALL_EXPECTED = Tokenized(
    tokens=_OPEN_THINK_TEXT_AND_CALL_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SYSTEM_TEXT_EXPECTED = Tokenized(tokens=_SYSTEM_TEXT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
_SYSTEM_THINK_BETWEEN_TEXT_EXPECTED = Tokenized(
    tokens=_SYSTEM_THINK_BETWEEN_TEXT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SYSTEM_TWO_CLOSED_THINKS_EXPECTED = Tokenized(
    tokens=_SYSTEM_TWO_CLOSED_THINKS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SYSTEM_OPEN_THINK_LAST_EXPECTED = Tokenized(
    tokens=_SYSTEM_OPEN_THINK_LAST_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_NON_ASCII_CALL_ARGUMENTS_EXPECTED = Tokenized(
    tokens=_NON_ASCII_CALL_ARGUMENTS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TOOLS_BEFORE_FIRST_USER_EXPECTED = Tokenized(
    tokens=_TOOLS_BEFORE_FIRST_USER_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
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
_SYSTEM_THEN_USER_AUDIO_EXPECTED = Tokenized(
    tokens=_SYSTEM_THEN_USER_AUDIO_TOKENS, audios=[_SILENT_AUDIO], media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TOOL_RESULT_IMAGE_EXPECTED = Tokenized(
    tokens=_TOOL_RESULT_IMAGE_TOKENS, images=[_RED_4X4_IMAGE], media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)

_TOOL_RESULT_TEXT_TEXT = "<s>[INST]a[/INST][TOOL_CALLS]F1[ARGS]{}</s>[TOOL_RESULTS]R1[/TOOL_RESULTS]"
_TOOL_RESULT_TEXT_CHUNKS_TEXT = "<s>[INST]a[/INST][TOOL_CALLS]F1[ARGS]{}</s>[TOOL_RESULTS]R1R2[/TOOL_RESULTS]"
_CLOSED_THINK_TEXT = "<s>[INST]a[/INST][THINK]T1[/THINK]</s>"
_OPEN_THINK_TEXT = "<s>[INST]a[/INST][THINK]T1</s>"
_ASSISTANT_TEXT_TEXT = "<s>[INST]a[/INST]A1</s>"
_PREFIXED_ASSISTANT_TEXT_TEXT = "<s>[INST]a[/INST]A1"
_CLOSED_THINK_THEN_TEXT_TEXT = "<s>[INST]a[/INST][THINK]T1[/THINK]A1</s>"
_OPEN_THINK_TEXT_AND_CALL_TEXT = "<s>[INST]a[/INST][THINK]R1A1[TOOL_CALLS]F1[ARGS]\"{'a': 1}\"</s>"
_SYSTEM_TEXT_TEXT = "<s>[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT][INST]a[/INST]"
_SYSTEM_THINK_BETWEEN_TEXT_TEXT = "<s>[SYSTEM_PROMPT]S1[THINK]TS[/THINK]S2[/SYSTEM_PROMPT][INST]a[/INST]"
_SYSTEM_TWO_CLOSED_THINKS_TEXT = (
    "<s>[SYSTEM_PROMPT]S1S3[THINK]TS[/THINK][THINK]TS[/THINK]S2[/SYSTEM_PROMPT][INST]a[/INST]"
)
_SYSTEM_OPEN_THINK_LAST_TEXT = "<s>[SYSTEM_PROMPT]S1S3[THINK]TS[/SYSTEM_PROMPT][INST]a[/INST]"
_NON_ASCII_CALL_ARGUMENTS_TEXT = '<s>[INST]a[/INST][TOOL_CALLS]f[ARGS]{"x": "é"}</s>'
_TOOLS_BEFORE_FIRST_USER_TEXT = (
    '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "", '
    '"parameters": {}}}][/AVAILABLE_TOOLS][INST]a[/INST]b</s>[INST]c[/INST]'
)
_SYSTEM_THEN_USER_AUDIO_TEXT = "<s>[SYSTEM_PROMPT]hello[/SYSTEM_PROMPT][INST][BEGIN_AUDIO][AUDIO][AUDIO][/INST]"
_SHARED_TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_TEXT = (
    "<s>[SYSTEM_PROMPT]a[/SYSTEM_PROMPT][SYSTEM_PROMPT]a[/SYSTEM_PROMPT][INST]bbbbbbb[/INST]"
)
_SHARED_TRUNCATION_DROP_FIRST_ASSISTANT_TEXT = "<s>[INST]b[/INST][INST]a[/INST][INST]aaaaaaa[/INST]"
_SHARED_TRUNCATION_START_WITH_ASSISTANT_TEXT = "<s>b</s>[INST]a[/INST][INST]aaaaaaa[/INST]"
_SHARED_TRUNCATION_DROP_BY_CHUNK_1_TEXT = "<s>[INST]a[/INST]bbbbbbb</s>"
_SHARED_TRUNCATION_DROP_BY_CHUNK_2_TEXT = "<s>[INST]aaaaaaa[/INST]"
_SHARED_TRUNCATION_FULL_CONVO_TEXT = (
    "<s>[SYSTEM_PROMPT]a[/SYSTEM_PROMPT][INST]a[/INST]a</s>[SYSTEM_PROMPT]b[/SYSTEM_PROMPT][INST]a[/INST]"
)
_SHARED_TOOL_CALL_AND_CONTENT_TEXT = (
    '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "t1", "description": "", "parameters": {}'
    '}}, {"type": "function", "function": {"name": "t2", "description": "", "parameters": {}}}]['
    "/AVAILABLE_TOOLS][INST]a[/INST]b1b2[TOOL_CALLS]t1[ARGS]{}[TOOL_CALLS]t2[ARGS]{}</s>"
)
_SHARED_PREFIXED_TOOL_CALL_AND_CONTENT_TEXT = (
    '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "t1", "description": "", "parameters": {}'
    '}}, {"type": "function", "function": {"name": "t2", "description": "", "parameters": {}}}]['
    "/AVAILABLE_TOOLS][INST]a[/INST]b1b2[TOOL_CALLS]t1[ARGS]{}[TOOL_CALLS]t2[ARGS]{}"
)
_SHARED_TOOL_CALLS_WITH_TWO_RESULTS_TEXT = (
    '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "t1", "description": "", "parameters": {}'
    '}}, {"type": "function", "function": {"name": "t2", "description": "", "parameters": {}}}]['
    "/AVAILABLE_TOOLS][INST]a[/INST]b1b2[TOOL_CALLS]t1[ARGS]{}[TOOL_CALLS]t2[ARGS]{}</s>[TOOL_RESULTS]"
    "r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]"
)
_SHARED_SYSTEM_LIST_CONTENT_TEXT = "<s>[SYSTEM_PROMPT]s[/SYSTEM_PROMPT][INST]a[/INST]"
_SHARED_CALL_WITH_ID_BEFORE_LAST_USER_TEXT = '<s>[INST]a[/INST][TOOL_CALLS]a_a_a[ARGS]"blabla"</s>[INST]c[/INST]'
_SHARED_PREFIXED_TEXT_TEXT = "<s>[INST]a[/INST]hello"

_TOOL_RESULT_IMAGE_TEXT = (
    "<s>[INST]a[/INST][TOOL_CALLS]F1[ARGS]{}</s>[TOOL_RESULTS][IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END][/TOOL_RESULTS]"
)

_INVALID_ASSISTANT_MESSAGE = r"^Invalid assistant message:"
_TRUNCATION_FAILED_MESSAGE = r"^Input couldn't fit in truncate_at_max_token$"

# fmt: off
_SHARED_NORMAL_TOKENS = [1, 3, 197, 4, 198, 2, 3, 199, 4, 200, 2]
_SHARED_TOOLS_SINGLETURN_TOKENS = [
    1, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144,
    132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132, 134,
    216, 211, 211, 208, 149, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132,
    134, 149, 134, 144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225,
    193, 6, 3, 197, 4]
_SHARED_TOOLS_MULTITURN_TOKENS = [
    1, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144,
    132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132, 134,
    216, 211, 211, 208, 149, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132,
    134, 149, 134, 144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225,
    144, 132, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144, 132,
    134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132, 134, 216,
    211, 211, 208, 150, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132, 134,
    150, 134, 144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 193,
    6, 3, 197, 4, 198, 2, 3, 199, 4, 200, 2]
_SHARED_SYSTEM_MESSAGE_TOKENS = [1, 17, 215, 18, 3, 197, 4]
_SHARED_SYSTEM_MESSAGE_MULTITURN_TOKENS = [
    1, 17, 183, 189, 183, 184, 169, 177, 18, 3, 197, 4, 198, 2, 3, 199, 4, 200, 2
]
_SHARED_SYSTEM_MESSAGE_PREFIXED_FINAL_TOKENS = [
    1, 17, 183, 189, 183, 184, 169, 177, 18, 3, 197, 4, 198, 2, 3, 199, 4, 200
]
_SHARED_SYSTEM_MESSAGE_TOOLS_MULTITURN_TOKENS = [
    1, 17, 183, 189, 183, 184, 169, 177, 18, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217,
    210, 199, 216, 205, 211, 210, 134, 144, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223,
    134, 210, 197, 209, 201, 134, 158, 132, 134, 216, 211, 211, 208, 149, 134, 144, 132, 134, 200, 201, 215, 199,
    214, 205, 212, 216, 205, 211, 210, 134, 158, 132, 134, 149, 134, 144, 132, 134, 212, 197, 214, 197, 209, 201,
    216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 193, 6, 3, 197, 4, 198, 2, 3, 199, 4, 200, 2
]
_SHARED_TOOL_MESSAGE_TOKENS = [1, 3, 197, 4, 7, 200, 8]
_SHARED_ASSISTANT_TOOL_CALLS_TOKENS = [1, 3, 197, 4, 9, 198, 32, 223, 225, 2]
_SHARED_ASSISTANT_LIST_CONTENT_TOKENS = [1, 3, 197, 4, 198, 2]
_SHARED_TRAILING_SPACES_KEPT_TOKENS = [1, 3, 197, 4, 198, 132, 132, 2]
_SHARED_PREFIX_TRAILING_SPACES_STRIPPED_TOKENS = [1, 3, 197, 4, 198]
_SHARED_PREFIX_CHUNK_TRAILING_SPACES_KEPT_TOKENS = [1, 3, 197, 4, 198, 132, 132]
_SHARED_SYSTEM_AND_USER_WORDS_TOKENS = [
    1, 17, 204, 201, 208, 208, 211, 132, 219, 211, 214, 208, 200, 18, 3, 203, 211, 211, 200, 132, 200, 197, 221, 4
]
_SHARED_TRUNCATION_LAST_USER_AT_LIMIT_TOKENS = [1, 3, 197, 197, 197, 197, 197, 197, 197, 4]
_IMAGE_USER_TOKENS = [1, 3, 10, 10, 12, 10, 10, 13, 197, 4]
_AUDIO_USER_TOKENS = [1, 3, 25, 24, 24, 4]
_TEXT_THEN_AUDIO_USER_TOKENS = [1, 3, 197, 25, 24, 24, 4]
_MULTI_IMAGE_USER_TOKENS = [1, 3, 10, 10, 12, 10, 10, 13, 10, 10, 12, 10, 10, 13, 4]
_MULTITURN_IMAGE_TOKENS = [1, 3, 10, 10, 12, 10, 10, 13, 4, 198, 2, 3, 10, 10, 12, 10, 10, 13, 4, 200, 2]
_MULTI_AUDIO_USER_TOKENS = [1, 3, 25, 24, 24, 25, 24, 24, 4]
_MULTITURN_AUDIO_TOKENS = [1, 3, 25, 24, 24, 4, 198, 2, 3, 25, 24, 24, 4, 200, 2]
_SHARED_TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_TOKENS = [
    1, 17, 197, 18, 17, 197, 18, 3, 198, 198, 198, 198, 198, 198, 198, 4
]
_SHARED_TRUNCATION_DROP_FIRST_ASSISTANT_TOKENS = [1, 3, 198, 4, 3, 197, 4, 3, 197, 197, 197, 197, 197, 197, 197, 4]
_SHARED_TRUNCATION_START_WITH_ASSISTANT_TOKENS = [1, 198, 2, 3, 197, 4, 3, 197, 197, 197, 197, 197, 197, 197, 4]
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
    144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 193, 6, 3,
    197, 4, 198, 149, 198, 150, 9, 216, 149, 32, 223, 225, 9, 216, 150, 32, 223, 225, 2
]
_SHARED_PREFIXED_TOOL_CALL_AND_CONTENT_TOKENS = [
    1, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144,
    132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132,
    134, 216, 149, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132, 134,
    134, 144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 144,
    132, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144, 132,
    134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132, 134,
    216, 150, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132, 134, 134,
    144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 193, 6, 3,
    197, 4, 198, 149, 198, 150, 9, 216, 149, 32, 223, 225, 9, 216, 150, 32, 223, 225
]
_SHARED_TOOL_CALLS_WITH_TWO_RESULTS_TOKENS = [
    1, 5, 191, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144,
    132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132,
    134, 216, 149, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132, 134,
    134, 144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 144,
    132, 223, 134, 216, 221, 212, 201, 134, 158, 132, 134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 144, 132,
    134, 202, 217, 210, 199, 216, 205, 211, 210, 134, 158, 132, 223, 134, 210, 197, 209, 201, 134, 158, 132, 134,
    216, 150, 134, 144, 132, 134, 200, 201, 215, 199, 214, 205, 212, 216, 205, 211, 210, 134, 158, 132, 134, 134,
    144, 132, 134, 212, 197, 214, 197, 209, 201, 216, 201, 214, 215, 134, 158, 132, 223, 225, 225, 225, 193, 6, 3,
    197, 4, 198, 149, 198, 150, 9, 216, 149, 32, 223, 225, 9, 216, 150, 32, 223, 225, 2, 7, 214, 149, 8, 7, 214, 150,
    8
]
_SHARED_SYSTEM_LIST_CONTENT_TOKENS = [1, 17, 215, 18, 3, 197, 4]
_SHARED_CALL_WITH_ID_BEFORE_LAST_USER_TOKENS = [
    1, 3, 197, 4, 9, 197, 195, 197, 195, 197, 32, 134, 198, 208, 197, 198, 208, 197, 134, 2, 3, 199, 4
]
_SHARED_PREFIXED_TEXT_TOKENS = [1, 3, 197, 4, 204, 201, 208, 208, 211]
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

_SHARED_NORMAL_TEXT = "<s>[INST]a[/INST]b</s>[INST]c[/INST]d</s>"
_SHARED_TOOLS_SINGLETURN_TEXT = (
    '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "tool1", "description": "1", "parameters": {}}}]'
    "[/AVAILABLE_TOOLS][INST]a[/INST]"
)
_SHARED_TOOLS_MULTITURN_TEXT = (
    '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "tool1", "description": "1", "parameters": {}}}, '
    '{"type": "function", "function": {"name": "tool2", "description": "2", "parameters": {}}}]'
    "[/AVAILABLE_TOOLS][INST]a[/INST]b</s>[INST]c[/INST]d</s>"
)
_SHARED_SYSTEM_MESSAGE_TEXT = "<s>[SYSTEM_PROMPT]s[/SYSTEM_PROMPT][INST]a[/INST]"
_SHARED_SYSTEM_MESSAGE_MULTITURN_TEXT = "<s>[SYSTEM_PROMPT]SYSTEM[/SYSTEM_PROMPT][INST]a[/INST]b</s>[INST]c[/INST]d</s>"
_SHARED_SYSTEM_MESSAGE_PREFIXED_FINAL_TEXT = (
    "<s>[SYSTEM_PROMPT]SYSTEM[/SYSTEM_PROMPT][INST]a[/INST]b</s>[INST]c[/INST]d"
)
_SHARED_SYSTEM_MESSAGE_TOOLS_MULTITURN_TEXT = (
    "<s>[SYSTEM_PROMPT]SYSTEM[/SYSTEM_PROMPT]"
    '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "tool1", "description": "1", "parameters": {}}}]'
    "[/AVAILABLE_TOOLS][INST]a[/INST]b</s>[INST]c[/INST]d</s>"
)
_SHARED_TOOL_MESSAGE_TEXT = "<s>[INST]a[/INST][TOOL_RESULTS]d[/TOOL_RESULTS]"
_SHARED_ASSISTANT_TOOL_CALLS_TEXT = "<s>[INST]a[/INST][TOOL_CALLS]b[ARGS]{}</s>"
_SHARED_ASSISTANT_LIST_CONTENT_TEXT = "<s>[INST]a[/INST]b</s>"
_SHARED_TRAILING_SPACES_KEPT_TEXT = "<s>[INST]a[/INST]b  </s>"
_SHARED_PREFIX_TRAILING_SPACES_STRIPPED_TEXT = "<s>[INST]a[/INST]b"
_SHARED_PREFIX_CHUNK_TRAILING_SPACES_KEPT_TEXT = "<s>[INST]a[/INST]b  "
_SHARED_SYSTEM_AND_USER_WORDS_TEXT = "<s>[SYSTEM_PROMPT]hello world[/SYSTEM_PROMPT][INST]good day[/INST]"
_SHARED_TRUNCATION_LAST_USER_AT_LIMIT_TEXT = "<s>[INST]aaaaaaa[/INST]"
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
_ARBITRARY_TOOL_CALL_ID_TEXT = "<s>[INST]a[/INST][TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]b[/TOOL_RESULTS]"
_SYSTEM_AUDIO_TEXT = (
    "<s>[SYSTEM_PROMPT]System with content[BEGIN_AUDIO][AUDIO][AUDIO][/SYSTEM_PROMPT][INST]Hello[/INST]"
)
_USER_AUDIO_URL_TEXT = "<s>[INST]Here is content[BEGIN_AUDIO][AUDIO][AUDIO][/INST]"
_USER_IMAGE_URL_TEXT = "<s>[INST][IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]Here is content[/INST]"
_SYSTEM_THEN_AUDIO_USER_TEXT = "<s>[SYSTEM_PROMPT]hello[/SYSTEM_PROMPT][INST][BEGIN_AUDIO][AUDIO][AUDIO][/INST]"


@pytest.fixture(scope="module")
def no_think_tokenizer() -> InstructTokenizerV13:
    r"""Synthetic formatting-only tokenizer; its IDs are not released-vocabulary evidence."""
    tekkenizer = Tekkenizer(
        vocab=quick_vocab(extra_toks=[b"a", b"b", b"c", b"f", b"de"]),
        special_tokens=get_special_tokens(tokenizer_version=TokenizerVersion.v13, add_think=False),
        pattern=r".+",
        vocab_size=256 + 100,
        num_special_tokens=100,
        version=TokenizerVersion.v13,
    )
    return InstructTokenizerV13(tokenizer=tekkenizer)


@pytest.fixture(scope="module")
def with_think_tokenizer() -> InstructTokenizerV13:
    r"""Synthetic formatting-only tokenizer; its IDs are not released-vocabulary evidence."""
    tekkenizer = Tekkenizer(
        vocab=quick_vocab(extra_toks=[b"a", b"b", b"c", b"f", b"de"]),
        special_tokens=get_special_tokens(tokenizer_version=TokenizerVersion.v13, add_think=True),
        pattern=r".+",
        vocab_size=256 + 100,
        num_special_tokens=100,
        version=TokenizerVersion.v13,
    )
    return InstructTokenizerV13(tokenizer=tekkenizer)


@pytest.fixture(scope="module")
def audio_tokenizer() -> InstructTokenizerV13:
    r"""Synthetic formatting-only tokenizer; its IDs are not released-vocabulary evidence."""
    tekkenizer = Tekkenizer(
        vocab=quick_vocab(extra_toks=[b"a", b"b", b"c", b"f", b"de"]),
        special_tokens=get_special_tokens(tokenizer_version=TokenizerVersion.v13, add_think=False, add_audio=True),
        pattern=r".+",
        vocab_size=256 + 100,
        num_special_tokens=100,
        version=TokenizerVersion.v13,
    )
    return InstructTokenizerV13(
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


@pytest.fixture(scope="module")
def image_tokenizer() -> InstructTokenizerV13:
    r"""Synthetic formatting-only tokenizer; its IDs are not released-vocabulary evidence."""
    tekkenizer = Tekkenizer(
        vocab=quick_vocab(extra_toks=[b"a", b"b", b"c", b"f", b"de"]),
        special_tokens=get_special_tokens(tokenizer_version=TokenizerVersion.v13, add_think=False),
        pattern=r".+",
        vocab_size=256 + 100,
        num_special_tokens=100,
        version=TokenizerVersion.v13,
    )
    return InstructTokenizerV13(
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


@pytest.mark.parametrize(
    argnames="config, request_builder, expected, expected_text",
    argvalues=[
        pytest.param(
            "no_think",
            partial(build_tool_result_text_request, settings=None),
            _TOOL_RESULT_TEXT_EXPECTED,
            _TOOL_RESULT_TEXT_TEXT,
            id="no-think-tool-result-text",
        ),
        pytest.param(
            "no_think",
            partial(build_tool_result_text_chunks_request, settings=None),
            _TOOL_RESULT_TEXT_CHUNKS_EXPECTED,
            _TOOL_RESULT_TEXT_CHUNKS_TEXT,
            id="no-think-tool-result-text-chunks",
        ),
        pytest.param(
            "with_think",
            partial(build_closed_think_request, settings=None),
            _CLOSED_THINK_EXPECTED,
            _CLOSED_THINK_TEXT,
            id="with-think-closed-think",
        ),
        pytest.param(
            "with_think",
            partial(build_open_think_request, settings=None),
            _OPEN_THINK_EXPECTED,
            _OPEN_THINK_TEXT,
            id="with-think-open-think",
        ),
        pytest.param(
            "with_think",
            partial(build_assistant_text_request, settings=None),
            _ASSISTANT_TEXT_EXPECTED,
            _ASSISTANT_TEXT_TEXT,
            id="with-think-assistant-text",
        ),
        pytest.param(
            "with_think",
            partial(build_prefixed_text_request, "A1", settings=None),
            _PREFIXED_ASSISTANT_TEXT_EXPECTED,
            _PREFIXED_ASSISTANT_TEXT_TEXT,
            id="with-think-prefixed-assistant-text",
        ),
        pytest.param(
            "with_think",
            partial(build_assistant_text_chunk_request, settings=None),
            _ASSISTANT_TEXT_EXPECTED,
            _ASSISTANT_TEXT_TEXT,
            id="with-think-assistant-text-chunk",
        ),
        pytest.param(
            "with_think",
            partial(build_closed_think_then_text_request, settings=None),
            _CLOSED_THINK_THEN_TEXT_EXPECTED,
            _CLOSED_THINK_THEN_TEXT_TEXT,
            id="with-think-closed-think-then-text",
        ),
        pytest.param(
            "with_think",
            partial(build_open_think_text_and_call_request, settings=None),
            _OPEN_THINK_TEXT_AND_CALL_EXPECTED,
            _OPEN_THINK_TEXT_AND_CALL_TEXT,
            id="with-think-open-think-text-and-call",
        ),
        pytest.param(
            "with_think",
            partial(build_system_text_request, settings=None),
            _SYSTEM_TEXT_EXPECTED,
            _SYSTEM_TEXT_TEXT,
            id="with-think-system-text",
        ),
        pytest.param(
            "with_think",
            partial(build_system_think_between_text_request, settings=None),
            _SYSTEM_THINK_BETWEEN_TEXT_EXPECTED,
            _SYSTEM_THINK_BETWEEN_TEXT_TEXT,
            id="with-think-system-think-between-text",
        ),
        pytest.param(
            "with_think",
            partial(build_system_two_closed_thinks_request, settings=None),
            _SYSTEM_TWO_CLOSED_THINKS_EXPECTED,
            _SYSTEM_TWO_CLOSED_THINKS_TEXT,
            id="with-think-system-two-closed-thinks",
        ),
        pytest.param(
            "with_think",
            partial(build_system_open_think_last_request, settings=None),
            _SYSTEM_OPEN_THINK_LAST_EXPECTED,
            _SYSTEM_OPEN_THINK_LAST_TEXT,
            id="with-think-system-open-think-last",
        ),
        pytest.param(
            "no_think",
            partial(build_non_ascii_call_arguments_request, "123456789", settings=None),
            _NON_ASCII_CALL_ARGUMENTS_EXPECTED,
            _NON_ASCII_CALL_ARGUMENTS_TEXT,
            id="no-think-non-ascii-call-arguments",
        ),
        pytest.param(
            "no_think",
            partial(build_tools_before_first_user_request, settings=None),
            _TOOLS_BEFORE_FIRST_USER_EXPECTED,
            _TOOLS_BEFORE_FIRST_USER_TEXT,
            id="no-think-tools-before-first-user",
        ),
        pytest.param(
            "audio",
            partial(build_system_then_audio_user_request, num_samples=1600, sampling_rate=16_000, settings=None),
            _SYSTEM_THEN_USER_AUDIO_EXPECTED,
            _SYSTEM_THEN_USER_AUDIO_TEXT,
            id="audio-system-then-user-audio",
        ),
        pytest.param(
            "image",
            partial(build_tool_result_image_request, settings=None),
            _TOOL_RESULT_IMAGE_EXPECTED,
            _TOOL_RESULT_IMAGE_TEXT,
            id="image-tool-result-image",
        ),
        pytest.param(
            "no_think",
            partial(build_normal_request, settings=None),
            _SHARED_NORMAL_EXPECTED,
            _SHARED_NORMAL_TEXT,
            id="no-think-shared-normal",
        ),
        pytest.param(
            "with_think",
            partial(build_normal_request, settings=None),
            _SHARED_NORMAL_EXPECTED,
            _SHARED_NORMAL_TEXT,
            id="with-think-shared-normal",
        ),
        pytest.param(
            "no_think",
            partial(build_tools_singleturn_request, settings=None),
            _SHARED_TOOLS_SINGLETURN_EXPECTED,
            _SHARED_TOOLS_SINGLETURN_TEXT,
            id="no-think-shared-tools-singleturn",
        ),
        pytest.param(
            "with_think",
            partial(build_tools_singleturn_request, settings=None),
            _SHARED_TOOLS_SINGLETURN_EXPECTED,
            _SHARED_TOOLS_SINGLETURN_TEXT,
            id="with-think-shared-tools-singleturn",
        ),
        pytest.param(
            "no_think",
            partial(build_tools_multiturn_request, settings=None),
            _SHARED_TOOLS_MULTITURN_EXPECTED,
            _SHARED_TOOLS_MULTITURN_TEXT,
            id="no-think-shared-tools-multiturn",
        ),
        pytest.param(
            "with_think",
            partial(build_tools_multiturn_request, settings=None),
            _SHARED_TOOLS_MULTITURN_EXPECTED,
            _SHARED_TOOLS_MULTITURN_TEXT,
            id="with-think-shared-tools-multiturn",
        ),
        pytest.param(
            "no_think",
            partial(build_system_message_request, settings=None),
            _SHARED_SYSTEM_MESSAGE_EXPECTED,
            _SHARED_SYSTEM_MESSAGE_TEXT,
            id="no-think-shared-system-message",
        ),
        pytest.param(
            "no_think",
            partial(build_system_message_multiturn_request, settings=None),
            _SHARED_SYSTEM_MESSAGE_MULTITURN_EXPECTED,
            _SHARED_SYSTEM_MESSAGE_MULTITURN_TEXT,
            id="no-think-shared-system-message-multiturn",
        ),
        pytest.param(
            "no_think",
            partial(build_system_message_prefixed_final_request, settings=None),
            _SHARED_SYSTEM_MESSAGE_PREFIXED_FINAL_EXPECTED,
            _SHARED_SYSTEM_MESSAGE_PREFIXED_FINAL_TEXT,
            id="no-think-shared-system-message-prefixed-final",
        ),
        pytest.param(
            "no_think",
            partial(build_system_message_tools_multiturn_request, settings=None),
            _SHARED_SYSTEM_MESSAGE_TOOLS_MULTITURN_EXPECTED,
            _SHARED_SYSTEM_MESSAGE_TOOLS_MULTITURN_TEXT,
            id="no-think-shared-system-message-tools-multiturn",
        ),
        pytest.param(
            "with_think",
            partial(build_system_message_request, settings=None),
            _SHARED_SYSTEM_MESSAGE_EXPECTED,
            _SHARED_SYSTEM_MESSAGE_TEXT,
            id="with-think-shared-system-message",
        ),
        pytest.param(
            "with_think",
            partial(build_system_message_multiturn_request, settings=None),
            _SHARED_SYSTEM_MESSAGE_MULTITURN_EXPECTED,
            _SHARED_SYSTEM_MESSAGE_MULTITURN_TEXT,
            id="with-think-shared-system-message-multiturn",
        ),
        pytest.param(
            "with_think",
            partial(build_system_message_prefixed_final_request, settings=None),
            _SHARED_SYSTEM_MESSAGE_PREFIXED_FINAL_EXPECTED,
            _SHARED_SYSTEM_MESSAGE_PREFIXED_FINAL_TEXT,
            id="with-think-shared-system-message-prefixed-final",
        ),
        pytest.param(
            "with_think",
            partial(build_system_message_tools_multiturn_request, settings=None),
            _SHARED_SYSTEM_MESSAGE_TOOLS_MULTITURN_EXPECTED,
            _SHARED_SYSTEM_MESSAGE_TOOLS_MULTITURN_TEXT,
            id="with-think-shared-system-message-tools-multiturn",
        ),
        pytest.param(
            "no_think",
            partial(build_tool_message_request, settings=None),
            _SHARED_TOOL_MESSAGE_EXPECTED,
            _SHARED_TOOL_MESSAGE_TEXT,
            id="no-think-shared-tool-message",
        ),
        pytest.param(
            "with_think",
            partial(build_tool_message_request, settings=None),
            _SHARED_TOOL_MESSAGE_EXPECTED,
            _SHARED_TOOL_MESSAGE_TEXT,
            id="with-think-shared-tool-message",
        ),
        pytest.param(
            "no_think",
            partial(build_assistant_tool_calls_request, settings=None),
            _SHARED_ASSISTANT_TOOL_CALLS_EXPECTED,
            _SHARED_ASSISTANT_TOOL_CALLS_TEXT,
            id="no-think-shared-assistant-tool-calls",
        ),
        pytest.param(
            "no_think",
            partial(build_assistant_list_content_request, settings=None),
            _SHARED_ASSISTANT_LIST_CONTENT_EXPECTED,
            _SHARED_ASSISTANT_LIST_CONTENT_TEXT,
            id="no-think-shared-assistant-list-content",
        ),
        pytest.param(
            "with_think",
            partial(build_assistant_tool_calls_request, settings=None),
            _SHARED_ASSISTANT_TOOL_CALLS_EXPECTED,
            _SHARED_ASSISTANT_TOOL_CALLS_TEXT,
            id="with-think-shared-assistant-tool-calls",
        ),
        pytest.param(
            "with_think",
            partial(build_assistant_list_content_request, settings=None),
            _SHARED_ASSISTANT_LIST_CONTENT_EXPECTED,
            _SHARED_ASSISTANT_LIST_CONTENT_TEXT,
            id="with-think-shared-assistant-list-content",
        ),
        pytest.param(
            "no_think",
            partial(build_system_and_user_words_request, settings=None),
            _SHARED_SYSTEM_AND_USER_WORDS_EXPECTED,
            _SHARED_SYSTEM_AND_USER_WORDS_TEXT,
            id="no-think-shared-system-and-user-words",
        ),
        pytest.param(
            "with_think",
            partial(build_system_and_user_words_request, settings=None),
            _SHARED_SYSTEM_AND_USER_WORDS_EXPECTED,
            _SHARED_SYSTEM_AND_USER_WORDS_TEXT,
            id="with-think-shared-system-and-user-words",
        ),
        pytest.param(
            "no_think",
            partial(build_truncation_last_user_at_limit_request, settings=None),
            _SHARED_TRUNCATION_LAST_USER_AT_LIMIT_EXPECTED,
            _SHARED_TRUNCATION_LAST_USER_AT_LIMIT_TEXT,
            id="no-think-shared-truncation-last-user-at-limit",
        ),
        pytest.param(
            "with_think",
            partial(build_truncation_last_user_at_limit_request, settings=None),
            _SHARED_TRUNCATION_LAST_USER_AT_LIMIT_EXPECTED,
            _SHARED_TRUNCATION_LAST_USER_AT_LIMIT_TEXT,
            id="with-think-shared-truncation-last-user-at-limit",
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
            "no_think",
            partial(build_arbitrary_tool_call_id_request, "x", settings=None),
            _ARBITRARY_TOOL_CALL_ID_EXPECTED,
            _ARBITRARY_TOOL_CALL_ID_TEXT,
            id="no-think-shared-arbitrary-tool-call-id",
        ),
        pytest.param(
            "with_think",
            partial(build_arbitrary_tool_call_id_request, "call/id-1", settings=None),
            _ARBITRARY_TOOL_CALL_ID_EXPECTED,
            _ARBITRARY_TOOL_CALL_ID_TEXT,
            id="with-think-shared-arbitrary-tool-call-id",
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
            "audio",
            partial(build_system_then_audio_user_request, settings=None),
            _SYSTEM_THEN_AUDIO_USER_EXPECTED_V2,
            _SYSTEM_THEN_AUDIO_USER_TEXT,
            id="audio-shared-system-then-audio-user",
        ),
        pytest.param(
            "no_think",
            partial(build_truncation_keep_sys_and_last_message_request, settings=None),
            _SHARED_TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_EXPECTED,
            _SHARED_TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_TEXT,
            id="no-think-shared-truncation-keep-sys-and-last-message",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_keep_sys_and_last_message_request, settings=None),
            _SHARED_TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_EXPECTED,
            _SHARED_TRUNCATION_KEEP_SYS_AND_LAST_MESSAGE_TEXT,
            id="audio-shared-truncation-keep-sys-and-last-message",
        ),
        pytest.param(
            "no_think",
            partial(build_truncation_drop_first_assistant_request, settings=None),
            _SHARED_TRUNCATION_DROP_FIRST_ASSISTANT_EXPECTED,
            _SHARED_TRUNCATION_DROP_FIRST_ASSISTANT_TEXT,
            id="no-think-shared-truncation-drop-first-assistant",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_drop_first_assistant_request, settings=None),
            _SHARED_TRUNCATION_DROP_FIRST_ASSISTANT_EXPECTED,
            _SHARED_TRUNCATION_DROP_FIRST_ASSISTANT_TEXT,
            id="audio-shared-truncation-drop-first-assistant",
        ),
        pytest.param(
            "no_think",
            partial(build_truncation_start_with_assistant_request, settings=None),
            _SHARED_TRUNCATION_START_WITH_ASSISTANT_EXPECTED,
            _SHARED_TRUNCATION_START_WITH_ASSISTANT_TEXT,
            id="no-think-shared-truncation-start-with-assistant",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_start_with_assistant_request, settings=None),
            _SHARED_TRUNCATION_START_WITH_ASSISTANT_EXPECTED,
            _SHARED_TRUNCATION_START_WITH_ASSISTANT_TEXT,
            id="audio-shared-truncation-start-with-assistant",
        ),
        pytest.param(
            "no_think",
            partial(build_truncation_drop_by_chunk_1_request, settings=None),
            _SHARED_TRUNCATION_DROP_BY_CHUNK_1_EXPECTED,
            _SHARED_TRUNCATION_DROP_BY_CHUNK_1_TEXT,
            id="no-think-shared-truncation-drop-by-chunk-1",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_drop_by_chunk_1_request, settings=None),
            _SHARED_TRUNCATION_DROP_BY_CHUNK_1_EXPECTED,
            _SHARED_TRUNCATION_DROP_BY_CHUNK_1_TEXT,
            id="audio-shared-truncation-drop-by-chunk-1",
        ),
        pytest.param(
            "no_think",
            partial(build_truncation_drop_by_chunk_2_request, settings=None),
            _SHARED_TRUNCATION_DROP_BY_CHUNK_2_EXPECTED,
            _SHARED_TRUNCATION_DROP_BY_CHUNK_2_TEXT,
            id="no-think-shared-truncation-drop-by-chunk-2",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_drop_by_chunk_2_request, settings=None),
            _SHARED_TRUNCATION_DROP_BY_CHUNK_2_EXPECTED,
            _SHARED_TRUNCATION_DROP_BY_CHUNK_2_TEXT,
            id="audio-shared-truncation-drop-by-chunk-2",
        ),
        pytest.param(
            "no_think",
            partial(build_truncation_full_convo_request, settings=None),
            _SHARED_TRUNCATION_FULL_CONVO_EXPECTED,
            _SHARED_TRUNCATION_FULL_CONVO_TEXT,
            id="no-think-shared-truncation-full-convo",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_full_convo_request, settings=None),
            _SHARED_TRUNCATION_FULL_CONVO_EXPECTED,
            _SHARED_TRUNCATION_FULL_CONVO_TEXT,
            id="audio-shared-truncation-full-convo",
        ),
        pytest.param(
            "no_think",
            partial(build_tool_call_and_content_request, settings=None),
            _SHARED_TOOL_CALL_AND_CONTENT_EXPECTED,
            _SHARED_TOOL_CALL_AND_CONTENT_TEXT,
            id="no-think-shared-tool-call-and-content",
        ),
        pytest.param(
            "audio",
            partial(build_tool_call_and_content_request, settings=None),
            _SHARED_TOOL_CALL_AND_CONTENT_EXPECTED,
            _SHARED_TOOL_CALL_AND_CONTENT_TEXT,
            id="audio-shared-tool-call-and-content",
        ),
        pytest.param(
            "no_think",
            partial(build_prefixed_tool_call_and_content_request, settings=None),
            _SHARED_PREFIXED_TOOL_CALL_AND_CONTENT_EXPECTED,
            _SHARED_PREFIXED_TOOL_CALL_AND_CONTENT_TEXT,
            id="no-think-shared-prefixed-tool-call-and-content",
        ),
        pytest.param(
            "audio",
            partial(build_prefixed_tool_call_and_content_request, settings=None),
            _SHARED_PREFIXED_TOOL_CALL_AND_CONTENT_EXPECTED,
            _SHARED_PREFIXED_TOOL_CALL_AND_CONTENT_TEXT,
            id="audio-shared-prefixed-tool-call-and-content",
        ),
        pytest.param(
            "no_think",
            partial(build_tool_calls_with_two_results_request, settings=None),
            _SHARED_TOOL_CALLS_WITH_TWO_RESULTS_EXPECTED,
            _SHARED_TOOL_CALLS_WITH_TWO_RESULTS_TEXT,
            id="no-think-shared-tool-calls-with-two-results",
        ),
        pytest.param(
            "audio",
            partial(build_tool_calls_with_two_results_request, settings=None),
            _SHARED_TOOL_CALLS_WITH_TWO_RESULTS_EXPECTED,
            _SHARED_TOOL_CALLS_WITH_TWO_RESULTS_TEXT,
            id="audio-shared-tool-calls-with-two-results",
        ),
        pytest.param(
            "no_think",
            partial(build_system_list_content_request, settings=None),
            _SHARED_SYSTEM_LIST_CONTENT_EXPECTED,
            _SHARED_SYSTEM_LIST_CONTENT_TEXT,
            id="no-think-shared-system-list-content",
        ),
        pytest.param(
            "no_think",
            partial(build_call_with_id_before_last_user_request, settings=None),
            _SHARED_CALL_WITH_ID_BEFORE_LAST_USER_EXPECTED,
            _SHARED_CALL_WITH_ID_BEFORE_LAST_USER_TEXT,
            id="no-think-shared-call-with-id-before-last-user",
        ),
        pytest.param(
            "no_think",
            partial(build_prefixed_text_request, "hello", settings=None),
            _SHARED_PREFIXED_TEXT_EXPECTED,
            _SHARED_PREFIXED_TEXT_TEXT,
            id="no-think-shared-prefixed-text",
        ),
        pytest.param(
            "no_think",
            partial(build_trailing_spaces_assistant_request, prefix=False, settings=None),
            _SHARED_TRAILING_SPACES_KEPT_EXPECTED,
            _SHARED_TRAILING_SPACES_KEPT_TEXT,
            id="no-think-shared-trailing-spaces-kept",
        ),
        pytest.param(
            "no_think",
            partial(build_trailing_spaces_assistant_request, prefix=True, settings=None),
            _SHARED_PREFIX_TRAILING_SPACES_STRIPPED_EXPECTED,
            _SHARED_PREFIX_TRAILING_SPACES_STRIPPED_TEXT,
            id="no-think-shared-prefix-trailing-spaces-stripped",
        ),
        pytest.param(
            "no_think",
            partial(build_trailing_spaces_assistant_chunk_request, prefix=False, settings=None),
            _SHARED_TRAILING_SPACES_KEPT_EXPECTED,
            _SHARED_TRAILING_SPACES_KEPT_TEXT,
            id="no-think-shared-chunk-trailing-spaces-kept",
        ),
        pytest.param(
            "no_think",
            partial(build_trailing_spaces_assistant_chunk_request, prefix=True, settings=None),
            _SHARED_PREFIX_CHUNK_TRAILING_SPACES_KEPT_EXPECTED,
            _SHARED_PREFIX_CHUNK_TRAILING_SPACES_KEPT_TEXT,
            id="no-think-shared-prefix-chunk-trailing-spaces-kept",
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
    r"""Preserve complete v13 instruct encodings for each configuration and request."""
    tokenizer: InstructTokenizerV13 = request.getfixturevalue(argname=f"{config}_tokenizer")
    tokenized = tokenizer.encode_instruct(
        request=request_builder(), media_encoding_policy=MediaEncodingPolicy.TOKENIZED
    )
    assert_tokenized_equal(actual=tokenized, expected=expected)
    assert decode_keep(tokenizer=tokenizer, tokenized=tokenized) == expected_text


@pytest.mark.parametrize(
    argnames="config, request_builder, expected_exception, expected_message",
    argvalues=[
        pytest.param(
            "no_think",
            partial(build_none_content_no_calls_request, settings=None),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="no-think-shared-none-content-no-calls",
        ),
        pytest.param(
            "no_think",
            partial(build_none_content_empty_calls_request, settings=None),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="no-think-shared-none-content-empty-calls",
        ),
        pytest.param(
            "no_think",
            partial(build_empty_content_no_calls_request, settings=None),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="no-think-shared-empty-content-no-calls",
        ),
        pytest.param(
            "no_think",
            partial(build_empty_content_empty_calls_request, settings=None),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="no-think-shared-empty-content-empty-calls",
        ),
        pytest.param(
            "no_think",
            partial(build_truncation_system_prompt_too_long_request, settings=None),
            TokenizerException,
            _TRUNCATION_FAILED_MESSAGE,
            id="no-think-shared-truncation-system-prompt-too-long",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_system_prompt_too_long_request, settings=None),
            TokenizerException,
            _TRUNCATION_FAILED_MESSAGE,
            id="audio-shared-truncation-system-prompt-too-long",
        ),
        pytest.param(
            "no_think",
            partial(build_truncation_last_user_too_long_request, settings=None),
            TokenizerException,
            _TRUNCATION_FAILED_MESSAGE,
            id="no-think-shared-truncation-last-user-too-long",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_last_user_too_long_request, settings=None),
            TokenizerException,
            _TRUNCATION_FAILED_MESSAGE,
            id="audio-shared-truncation-last-user-too-long",
        ),
        pytest.param(
            "no_think",
            partial(build_truncation_last_user_one_over_request, settings=None),
            TokenizerException,
            _TRUNCATION_FAILED_MESSAGE,
            id="no-think-shared-truncation-last-user-one-over",
        ),
        pytest.param(
            "audio",
            partial(build_truncation_last_user_one_over_request, settings=None),
            TokenizerException,
            _TRUNCATION_FAILED_MESSAGE,
            id="audio-shared-truncation-last-user-one-over",
        ),
        pytest.param(
            "no_think",
            partial(build_empty_assistant_request, settings=None),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="no-think-shared-empty-assistant",
        ),
        pytest.param(
            "with_think",
            partial(build_empty_assistant_request, settings=None),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="with-think-shared-empty-assistant",
        ),
        pytest.param(
            "audio",
            partial(build_empty_assistant_request, settings=None),
            TokenizerException,
            _INVALID_ASSISTANT_MESSAGE,
            id="audio-shared-empty-assistant",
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
    r"""Preserve direct v13 exception types and specified messages."""
    tokenizer: InstructTokenizerV13 = request.getfixturevalue(argname=f"{config}_tokenizer")
    instruct_request = request_builder()

    with pytest.raises(expected_exception=expected_exception, match=expected_message):
        tokenizer.encode_instruct(request=instruct_request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)


@pytest.mark.parametrize(argnames="prefix", argvalues=[False, True], ids=["final", "prefix"])
def test_encode_assistant_list_content_keeps_trailing_spaces(
    with_think_tokenizer: InstructTokenizerV13, prefix: bool
) -> None:
    r"""Keep the trailing spaces of list assistant content, also in a prefix message."""
    message = AssistantMessage(content=[ThinkChunk(thinking="T1"), TextChunk(text="A1  ")], prefix=prefix)

    tokens = with_think_tokenizer.encode_assistant_message(message, is_before_last_user_message=False)

    expected_text = "[THINK]T1[/THINK]A1  " + ("" if prefix else "</s>")
    assert (
        decode_keep(
            tokenizer=with_think_tokenizer,
            tokenized=Tokenized(tokens=tokens, media_encoding_policy=MediaEncodingPolicy.TOKENIZED),
        )
        == expected_text
    )


_RED_IMG_TOKENS = "[IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]"


@pytest.mark.parametrize(
    argnames="content_factory, expected_text, expected_num_images",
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
def test_encode_tool_message_image_ordering(
    image_tokenizer: InstructTokenizerV13,
    content_factory: Callable[[], list[ContentChunk]],
    expected_text: str,
    expected_num_images: int,
) -> None:
    r"""Place a single trailing image before leading text chunks in tool messages."""
    message = ToolMessage(content=content_factory(), tool_call_id="call12345")
    tokens, images, audios = image_tokenizer.encode_tool_message(
        message=message,
        is_before_last_user_message=False,
        media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
    )

    assert len(images) == expected_num_images
    assert audios == []
    assert (
        decode_keep(
            tokenizer=image_tokenizer,
            tokenized=Tokenized(tokens=tokens, media_encoding_policy=MediaEncodingPolicy.TOKENIZED),
        )
        == expected_text
    )


@pytest.mark.parametrize(
    argnames="tokenizer_fixture, media_chunk, expected_text",
    argvalues=[
        pytest.param(
            "image_tokenizer",
            ImageURLChunk(image_url=ImageURL(url="https://nonexistent.invalid/tool.png")),
            "<s>[INST]a[/INST][TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS][IMG]b[/TOOL_RESULTS]",
            id="image",
        ),
        pytest.param(
            "audio_tokenizer",
            AudioURLChunk(audio_url=AudioURL(url="https://nonexistent.invalid/tool.wav")),
            "<s>[INST]a[/INST][TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]b[AUDIO][/TOOL_RESULTS]",
            id="audio",
        ),
    ],
)
@pytest.mark.usefixtures("forbid_media_io")
def test_v13_tool_message_media_placeholder_skips_io(
    request: pytest.FixtureRequest,
    tokenizer_fixture: str,
    media_chunk: ContentChunk,
    expected_text: str,
) -> None:
    r"""Emit a single placeholder token for image or audio tool results with zero media I/O."""
    tokenizer: InstructTokenizerV13 = request.getfixturevalue(argname=tokenizer_fixture)
    instruct_request = InstructRequest[ChatMessage, Tool](
        messages=[
            UserMessage(content="a"),
            AssistantMessage(tool_calls=[ToolCall(id="123456789", function=FunctionCall(name="f", arguments="{}"))]),
            ToolMessage(
                name="f",
                tool_call_id="123456789",
                content=[TextChunk(text="b"), media_chunk],
            ),
        ]
    )

    tokenized = tokenizer.encode_instruct(
        request=instruct_request,
        media_encoding_policy=MediaEncodingPolicy.PLACEHOLDER,
    )

    assert tokenized.media_encoding_policy == MediaEncodingPolicy.PLACEHOLDER
    assert tokenized.images == []
    assert tokenized.audios == []
    assert decode_keep(tokenizer=tokenizer, tokenized=tokenized) == expected_text
