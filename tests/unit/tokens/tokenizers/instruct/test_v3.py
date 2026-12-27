r"""Direct formatting tests for both bundled v3 instruct backends."""

import json
from collections.abc import Callable
from functools import partial

import numpy as np
import pytest
from PIL import Image

from mistral_common.protocol.fim.request import FIMRequest
from mistral_common.protocol.instruct.chunk import ContentChunk, ImageChunk, ImageURL, ImageURLChunk, TextChunk
from mistral_common.protocol.instruct.messages import (
    AssistantMessage,
    ChatMessage,
    ToolMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.request import InstructRequest
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
from mistral_common.tokens.tokenizers.base import InstructTokenizer, MediaEncodingPolicy, Tokenized
from mistral_common.tokens.tokenizers.image import DATASET_MEAN, DATASET_STD
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from tests.unit.tokens.tokenizers.instruct.request_builders import (
    build_arbitrary_tool_call_id_request,
    build_assistant_tool_calls_request,
    build_audio_user_request,
    build_empty_assistant_request,
    build_image_user_request,
    build_multi_image_user_request,
    build_multiturn_image_request,
    build_normal_request,
    build_prefixed_final_message_request,
    build_system_message_multiturn_request,
    build_system_message_prefixed_final_request,
    build_system_message_request,
    build_system_message_tools_multiturn_request,
    build_system_multiturn_request,
    build_system_singleturn_request,
    build_system_tools_multiturn_request,
    build_text_then_image_user_request,
    build_tool_call_request,
    build_tool_message_request,
    build_tools_multiturn_request,
    build_tools_singleturn_request,
    build_trailing_spaces_assistant_request,
    build_user_image_url_request,
)
from tests.utils.json import is_unloadable_json
from tests.utils.tokenized import assert_tokenized_equal, decode_keep

# fmt: off
_SPM_NORMAL_TOKENS = [1, 3, 1032, 4, 1055, 2, 3, 1045, 4, 1049, 2]
_TEKKEN_NORMAL_TOKENS = [1, 3, 1097, 4, 1098, 2, 3, 1099, 4, 1100, 2]
_SPM_SYSTEM_SINGLETURN_TOKENS = [1, 3, 17889, 23294, 781, 781, 29476, 4]
_TEKKEN_SYSTEM_SINGLETURN_TOKENS = [1, 3, 101289, 58343, 1267, 1097, 4]
_SPM_SYSTEM_MULTITURN_TOKENS = [1, 3, 1032, 4, 1055, 2, 3, 17889, 23294, 781, 781, 29485, 4, 1049, 2]
_TEKKEN_SYSTEM_MULTITURN_TOKENS = [1, 3, 1097, 4, 1098, 2, 3, 101289, 58343, 1267, 1099, 4, 1100, 2]
_SPM_TOOLS_SINGLETURN_TOKENS = [
    1, 6, 1501, 7567, 1891, 2032, 1113, 3396, 1316, 1113, 3396, 2032, 10598, 1629, 2032, 1113, 7230, 29508, 1316,
    1113, 7286, 2032, 1113, 29508, 1316, 1113, 12206, 2032, 1139, 1743, 10925, 7, 3, 1032, 4
]
_TEKKEN_TOOLS_SINGLETURN_TOKENS = [
    1, 5, 1091, 19227, 4994, 2811, 1429, 5165, 1897, 1429, 5165, 2811, 16753, 2391, 2811, 1429, 71440, 1049, 1897,
    1429, 14653, 2811, 1429, 1049, 1897, 1429, 26204, 2811, 1445, 2821, 27028, 6, 3, 1097, 4
]
_SPM_TOOLS_MULTITURN_TOKENS = [
    1, 3, 1032, 4, 1055, 2, 6, 1501, 7567, 1891, 2032, 1113, 3396, 1316, 1113, 3396, 2032, 10598, 1629, 2032,
    1113, 7230, 29508, 1316, 1113, 7286, 2032, 1113, 29508, 1316, 1113, 12206, 2032, 1139, 1743, 1649, 10598,
    1891, 2032, 1113, 3396, 1316, 1113, 3396, 2032, 10598, 1629, 2032, 1113, 7230, 29518, 1316, 1113, 7286,
    2032, 1113, 29518, 1316, 1113, 12206, 2032, 1139, 1743, 10925, 7, 3, 1045, 4, 1049, 2
]
_TEKKEN_TOOLS_MULTITURN_TOKENS = [
    1, 3, 1097, 4, 1098, 2, 5, 1091, 19227, 4994, 2811, 1429, 5165, 1897, 1429, 5165, 2811, 16753, 2391, 2811,
    1429, 71440, 1049, 1897, 1429, 14653, 2811, 1429, 1049, 1897, 1429, 26204, 2811, 1445, 2821, 4179, 16753,
    4994, 2811, 1429, 5165, 1897, 1429, 5165, 2811, 16753, 2391, 2811, 1429, 71440, 1050, 1897, 1429, 14653,
    2811, 1429, 1050, 1897, 1429, 26204, 2811, 1445, 2821, 27028, 6, 3, 1099, 4, 1100, 2
]
_SPM_SYSTEM_TOOLS_MULTITURN_TOKENS = [
    1, 3, 1032, 4, 1055, 2, 6, 1501, 7567, 1891, 2032, 1113, 3396, 1316, 1113, 3396, 2032, 10598, 1629, 2032,
    1113, 7230, 29508, 1316, 1113, 7286, 2032, 1113, 29508, 1316, 1113, 12206, 2032, 1139, 1743, 10925, 7, 3,
    17889, 23294, 781, 781, 29485, 4, 1049, 2
]
_TEKKEN_SYSTEM_TOOLS_MULTITURN_TOKENS = [
    1, 3, 1097, 4, 1098, 2, 5, 1091, 19227, 4994, 2811, 1429, 5165, 1897, 1429, 5165, 2811, 16753, 2391, 2811,
    1429, 71440, 1049, 1897, 1429, 14653, 2811, 1429, 1049, 1897, 1429, 26204, 2811, 1445, 2821, 27028, 6, 3,
    101289, 58343, 1267, 1099, 4, 1100, 2
]
_SPM_PREFIXED_FINAL_MESSAGE_TOKENS = [1, 3, 1032, 4, 1055, 2, 3, 17889, 23294, 781, 781, 29485, 4, 1049]
_TEKKEN_PREFIXED_FINAL_MESSAGE_TOKENS = [1, 3, 1097, 4, 1098, 2, 3, 101289, 58343, 1267, 1099, 4, 1100]
_SPM_TRAILING_SPACES_KEPT_TOKENS = [1, 3, 1032, 4, 1055, 1027, 2]
_SPM_PREFIX_TRAILING_SPACES_STRIPPED_TOKENS = [1, 3, 1032, 4, 1055]
_TEKKEN_TRAILING_SPACES_KEPT_TOKENS = [1, 3, 1097, 4, 1098, 1256, 2]
_TEKKEN_PREFIX_TRAILING_SPACES_STRIPPED_TOKENS = [1, 3, 1097, 4, 1098]
_SPM_ASSISTANT_TOOL_CALLS_TOKENS = [
    1, 3, 1032, 4, 5, 1501, 7567, 1629, 2032, 1113, 29494, 1316, 1113, 17452, 2032, 13450, 1113, 1081, 2032, 1113,
    29508, 29518, 29538, 29549, 29550, 29552, 29555, 29551, 29542, 29507, 10925, 2
]
_TEKKEN_ASSISTANT_TOOL_CALLS_TOKENS = [
    1, 3, 1097, 4, 9, 1091, 19227, 2391, 2811, 1429, 1098, 1897, 1429, 61906, 2811, 58208, 1429, 1327, 2811, 1429,
    1049, 1050, 1051, 1052, 1053, 1054, 1055, 1056, 1057, 1034, 27028, 2
]
_SPM_TOOL_MESSAGE_TOKENS = [
    1, 3, 1032, 4, 8, 10598, 4557, 2032, 1113, 29483, 1316, 1113, 3613, 29498, 1081, 2032, 1113, 29508, 29518,
    29538, 29549, 29550, 29552, 29555, 29551, 29542, 18163, 9
]
_TEKKEN_TOOL_MESSAGE_TOKENS = [
    1, 3, 1097, 4, 7, 19227, 5431, 2811, 1429, 1100, 1897, 1429, 19881, 3384, 2811, 1429, 1049, 1050, 1051, 1052,
    1053, 1054, 1055, 1056, 1057, 46005, 8
]
_SPM_TOOL_MESSAGE_MULTIPLE_SHOTS_WITH_HISTORY_TOKENS = [
    1, 3, 1032, 4, 5, 1501, 7567, 1629, 2032, 1113, 29494, 1316, 1113, 17452, 2032, 13450, 1113, 1081, 2032, 1113,
    29502, 29507, 10925, 2, 8, 10598, 4557, 2032, 1113, 29483, 1316, 1113, 3613, 29498, 1081, 2032, 1113, 29502,
    18163, 9, 1085, 2, 3, 1053, 4, 5, 1501, 7567, 1629, 2032, 1113, 29494, 1316, 1113, 17452, 2032, 13450,
    1113, 1081, 2032, 1113, 29508, 29507, 10925, 2, 8, 10598, 4557, 2032, 1113, 29483, 1316, 1113, 3613, 29498,
    1081, 2032, 1113, 29508, 18163, 9
]
_TEKKEN_TOOL_MESSAGE_MULTIPLE_SHOTS_WITH_HISTORY_TOKENS = [
    1, 3, 1097, 4, 9, 1091, 19227, 2391, 2811, 1429, 1098, 1897, 1429, 61906, 2811, 58208, 1429, 1327, 2811,
    1429, 1048, 1034, 27028, 2, 7, 19227, 5431, 2811, 1429, 1100, 1897, 1429, 19881, 3384, 2811, 1429, 1048,
    46005, 8, 1101, 2, 3, 1102, 4, 9, 1091, 19227, 2391, 2811, 1429, 1098, 1897, 1429, 61906, 2811, 58208,
    1429, 1327, 2811, 1429, 1049, 1034, 27028, 2, 7, 19227, 5431, 2811, 1429, 1100, 1897, 1429, 19881, 3384,
    2811, 1429, 1049, 46005, 8
]
_SPM_TOOL_MESSAGE_MULTIPLE_CALLS_TOKENS = [
    1, 3, 1032, 4, 5, 1501, 7567, 1629, 2032, 1113, 29494, 1316, 1113, 17452, 2032, 13450, 1113, 1081, 2032, 1113,
    29502, 8474, 10598, 1629, 2032, 1113, 29543, 1316, 1113, 17452, 2032, 13450, 1113, 1081, 2032, 1113, 29508,
    29507, 10925, 2, 8, 10598, 4557, 2032, 1113, 29483, 1316, 1113, 3613, 29498, 1081, 2032, 1113, 29502, 18163,
    9, 8, 10598, 4557, 2032, 1113, 29483, 1316, 1113, 3613, 29498, 1081, 2032, 1113, 29508, 18163, 9, 1085,
    2, 3, 1053, 4, 5, 1501, 7567, 1629, 2032, 1113, 29494, 1316, 1113, 17452, 2032, 13450, 1113, 1081, 2032,
    1113, 29518, 8474, 10598, 1629, 2032, 1113, 29543, 1316, 1113, 17452, 2032, 13450, 1113, 1081, 2032, 1113,
    29538, 29507, 10925, 2, 8, 10598, 4557, 2032, 1113, 29483, 1316, 1113, 3613, 29498, 1081, 2032, 1113, 29518,
    18163, 9, 8, 10598, 4557, 2032, 1113, 29483, 1316, 1113, 3613, 29498, 1081, 2032, 1113, 29538, 18163, 9
]
_TEKKEN_TOOL_MESSAGE_MULTIPLE_CALLS_TOKENS = [
    1, 3, 1097, 4, 9, 1091, 19227, 2391, 2811, 1429, 1098, 1897, 1429, 61906, 2811, 58208, 1429, 1327, 2811,
    1429, 1048, 50666, 16753, 2391, 2811, 1429, 1113, 1897, 1429, 61906, 2811, 58208, 1429, 1327, 2811, 1429,
    1049, 1034, 27028, 2, 7, 19227, 5431, 2811, 1429, 1100, 1897, 1429, 19881, 3384, 2811, 1429, 1048, 46005,
    8, 7, 19227, 5431, 2811, 1429, 1100, 1897, 1429, 19881, 3384, 2811, 1429, 1049, 46005, 8, 1101, 2, 3,
    1102, 4, 9, 1091, 19227, 2391, 2811, 1429, 1098, 1897, 1429, 61906, 2811, 58208, 1429, 1327, 2811, 1429,
    1050, 50666, 16753, 2391, 2811, 1429, 1113, 1897, 1429, 61906, 2811, 58208, 1429, 1327, 2811, 1429, 1051,
    1034, 27028, 2, 7, 19227, 5431, 2811, 1429, 1100, 1897, 1429, 19881, 3384, 2811, 1429, 1050, 46005, 8,
    7, 19227, 5431, 2811, 1429, 1100, 1897, 1429, 19881, 3384, 2811, 1429, 1051, 46005, 8
]
_SPM_TOOL_MESSAGE_PLAIN_STRING_TOKENS = [
    1, 3, 1032, 4, 5, 1501, 7567, 1629, 2032, 1113, 29494, 1316, 1113, 17452, 2032, 13450, 1113, 1081, 2032, 1113,
    29508, 29518, 29538, 29549, 29550, 29552, 29555, 29551, 29542, 29507, 10925, 2, 8, 10598, 4557, 2032, 1113,
    29483, 1316, 1113, 3613, 29498, 1081, 2032, 1113, 29508, 29518, 29538, 29549, 29550, 29552, 29555, 29551, 29542,
    18163, 9
]
_TEKKEN_TOOL_MESSAGE_PLAIN_STRING_TOKENS = [
    1, 3, 1097, 4, 9, 1091, 19227, 2391, 2811, 1429, 1098, 1897, 1429, 61906, 2811, 58208, 1429, 1327, 2811,
    1429, 1049, 1050, 1051, 1052, 1053, 1054, 1055, 1056, 1057, 1034, 27028, 2, 7, 19227, 5431, 2811, 1429, 1100,
    1897, 1429, 19881, 3384, 2811, 1429, 1049, 1050, 1051, 1052, 1053, 1054, 1055, 1056, 1057, 46005, 8
]
_SPM_TOOL_MESSAGE_JSON_OBJECT_STRING_TOKENS = [
    1, 3, 1032, 4, 5, 1501, 7567, 1629, 2032, 1113, 29494, 1316, 1113, 17452, 2032, 13450, 1113, 1081, 2032, 1113,
    29508, 29518, 29538, 29549, 29550, 29552, 29555, 29551, 29542, 29507, 10925, 2, 8, 10598, 4557, 2032, 10598,
    29476, 2032, 29473, 29508, 1649, 1113, 3613, 29498, 1081, 2032, 1113, 29508, 29518, 29538, 29549, 29550, 29552,
    29555, 29551, 29542, 18163, 9
]
_TEKKEN_TOOL_MESSAGE_JSON_OBJECT_STRING_TOKENS = [
    1, 3, 1097, 4, 9, 1091, 19227, 2391, 2811, 1429, 1098, 1897, 1429, 61906, 2811, 58208, 1429, 1327, 2811,
    1429, 1049, 1050, 1051, 1052, 1053, 1054, 1055, 1056, 1057, 1034, 27028, 2, 7, 19227, 5431, 2811, 16753,
    1097, 2811, 1032, 1049, 4179, 1429, 19881, 3384, 2811, 1429, 1049, 1050, 1051, 1052, 1053, 1054, 1055, 1056,
    1057, 46005, 8
]
_SPM_TOOL_MESSAGE_TEXT_CHUNK_LIST_TOKENS = [
    1, 3, 1032, 4, 5, 1501, 7567, 1629, 2032, 1113, 29494, 1316, 1113, 17452, 2032, 13450, 1113, 1081, 2032, 1113,
    29508, 29518, 29538, 29549, 29550, 29552, 29555, 29551, 29542, 29507, 10925, 2, 8, 10598, 4557, 2032, 1113,
    29483, 1426, 29507, 29476, 18125, 29473, 29508, 14162, 1113, 3613, 29498, 1081, 2032, 1113, 29508, 29518, 29538,
    29549, 29550, 29552, 29555, 29551, 29542, 18163, 9
]
_TEKKEN_TOOL_MESSAGE_TEXT_CHUNK_LIST_TOKENS = [
    1, 3, 1097, 4, 9, 1091, 19227, 2391, 2811, 1429, 1098, 1897, 1429, 61906, 2811, 58208, 1429, 1327, 2811,
    1429, 1049, 1050, 1051, 1052, 1053, 1054, 1055, 1056, 1057, 1034, 27028, 2, 7, 19227, 5431, 2811, 1429, 1100,
    123085, 1097, 37297, 1032, 1049, 35697, 1429, 19881, 3384, 2811, 1429, 1049, 1050, 1051, 1052, 1053, 1054,
    1055, 1056, 1057, 46005, 8
]
_SPM_TOOL_CALL_WITHOUT_ID_TOKENS = [
    1, 3, 1032, 4, 5, 1501, 7567, 1629, 2032, 1113, 29494, 1316, 1113, 17452, 2032, 1139, 1743, 29561, 2
]
_TEKKEN_TOOL_CALL_WITHOUT_ID_TOKENS = [
    1, 3, 1097, 4, 9, 1091, 19227, 2391, 2811, 1429, 1098, 1897, 1429, 61906, 2811, 1445, 2821, 1093, 2
]
_SPM_NON_ASCII_TOOLS_CALLS_AND_RESULTS_TOKENS = [
    1, 6, 1501, 7567, 1891, 2032, 1113, 3396, 1316, 1113, 3396, 2032, 10598, 1629, 2032, 1113, 29490, 1316,
    1113, 7286, 2032, 1113, 29485, 2783, 29565, 1316, 1113, 12206, 2032, 1139, 1743, 10925, 7, 3, 1032, 4, 5,
    1501, 7567, 1629, 2032, 1113, 29490, 1316, 1113, 17452, 2032, 10598, 29512, 2032, 1113, 29565, 8474, 1113,
    1081, 2032, 1113, 29508, 29518, 29538, 29549, 29550, 29552, 29555, 29551, 29542, 29507, 10925, 2, 8,
    10598, 4557, 2032, 1113, 29565, 1316, 1113, 3613, 29498, 1081, 2032, 1113, 29508, 29518, 29538, 29549,
    29550, 29552, 29555, 29551, 29542, 18163, 9
]
_TEKKEN_NON_ASCII_TOOLS_CALLS_AND_RESULTS_TOKENS = [
    1, 5, 1091, 19227, 4994, 2811, 1429, 5165, 1897, 1429, 5165, 2811, 16753, 2391, 2811, 1429, 1102, 1897, 1429,
    14653, 2811, 1429, 3173, 1102, 1337, 1897, 1429, 26204, 2811, 1445, 2821, 27028, 6, 3, 1097, 4, 9, 1091, 19227,
    2391, 2811, 1429, 1102, 1897, 1429, 61906, 2811, 16753, 1120, 2811, 1429, 1337, 50666, 1429, 1327, 2811, 1429,
    1049, 1050, 1051, 1052, 1053, 1054, 1055, 1056, 1057, 1034, 27028, 2, 7, 19227, 5431, 2811, 1429, 1337, 1897,
    1429, 19881, 3384, 2811, 1429, 1049, 1050, 1051, 1052, 1053, 1054, 1055, 1056, 1057, 46005, 8
]
_TEKKEN_USER_TEXT_CHUNKS_TOKENS = [1, 3, 1097, 1098, 4]
_TEKKEN_USER_TEXT_CHUNKS_SYSTEM_PROMPT_TOKENS = [1, 3, 1115, 1267, 1097, 1098, 4]
_TEKKEN_SYSTEM_PROMPT_LAST_USER_ONLY_TOKENS = [1, 3, 1097, 4, 1098, 2, 3, 1115, 1267, 1099, 4]
_TEKKEN_MM_TEXT_THEN_IMAGE_TOKENS = [1, 3, 10, 13, 1097, 4]
_TEKKEN_MM_TEXT_THEN_IMAGE_SYSTEM_PROMPT_TOKENS = [1, 3, 1115, 1267, 10, 13, 1097, 4]
_TEKKEN_MM_IMAGE_USER_TOKENS = [1, 3, 10, 13, 1097, 4]
_TEKKEN_MM_MULTI_IMAGE_USER_TOKENS = [1, 3, 10, 13, 10, 13, 4]
_TEKKEN_MM_MULTITURN_IMAGE_TOKENS = [1, 3, 10, 13, 4, 1098, 2, 3, 10, 13, 4, 1100, 2]
_SPM_ARBITRARY_TOOL_CALL_ID_X_TOKENS = [
    1, 3, 1032, 4, 5, 1501, 7567, 1629, 2032, 1113, 29490, 1316, 1113, 17452, 2032, 13450, 1113, 1081, 2032,
    1113, 29512, 29507, 10925, 2, 8, 10598, 4557, 2032, 1113, 29494, 1316, 1113, 3613, 29498, 1081, 2032,
    1113, 29512, 18163, 9
]
_SPM_ARBITRARY_TOOL_CALL_ID_CALL_ID_TOKENS = [
    1, 3, 1032, 4, 5, 1501, 7567, 1629, 2032, 1113, 29490, 1316, 1113, 17452, 2032, 13450, 1113, 1081, 2032,
    1113, 3613, 29516, 1081, 29501, 29508, 29507, 10925, 2, 8, 10598, 4557, 2032, 1113, 29494, 1316, 1113,
    3613, 29498, 1081, 2032, 1113, 3613, 29516, 1081, 29501, 29508, 18163, 9
]
_TEKKEN_ARBITRARY_TOOL_CALL_ID_X_TOKENS = [
    1, 3, 1097, 4, 9, 1091, 19227, 2391, 2811, 1429, 1102, 1897, 1429, 61906, 2811, 58208, 1429, 1327, 2811,
    1429, 1120, 1034, 27028, 2, 7, 19227, 5431, 2811, 1429, 1098, 1897, 1429, 19881, 3384, 2811, 1429, 1120,
    46005, 8
]
_TEKKEN_ARBITRARY_TOOL_CALL_ID_CALL_ID_TOKENS = [
    1, 3, 1097, 4, 9, 1091, 19227, 2391, 2811, 1429, 1102, 1897, 1429, 61906, 2811, 58208, 1429, 1327, 2811,
    1429, 19881, 100046, 1045, 1049, 1034, 27028, 2, 7, 19227, 5431, 2811, 1429, 1098, 1897, 1429, 19881, 3384,
    2811, 1429, 19881, 100046, 1045, 1049, 46005, 8
]
_TEKKEN_MM_USER_IMAGE_URL_TOKENS = [1, 3, 10, 13, 11745, 1395, 4701, 4]
# fmt: on

_RED_16X16_IMAGE = np.broadcast_to(
    array=(
        (
            np.array(object=(255, 0, 0), dtype=np.float32) / np.float32(255.0)
            - np.array(object=DATASET_MEAN, dtype=np.float32)
        )
        / np.array(object=DATASET_STD, dtype=np.float32)
    )[:, None, None],
    shape=(3, 16, 16),
)
_BLUE_16X16_IMAGE = np.broadcast_to(
    array=(
        (
            np.array(object=(0, 0, 255), dtype=np.float32) / np.float32(255.0)
            - np.array(object=DATASET_MEAN, dtype=np.float32)
        )
        / np.array(object=DATASET_STD, dtype=np.float32)
    )[:, None, None],
    shape=(3, 16, 16),
)

_SPM_NORMAL_EXPECTED = Tokenized(tokens=_SPM_NORMAL_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
_TEKKEN_NORMAL_EXPECTED = Tokenized(tokens=_TEKKEN_NORMAL_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED)
_SPM_SYSTEM_SINGLETURN_EXPECTED = Tokenized(
    tokens=_SPM_SYSTEM_SINGLETURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_SYSTEM_SINGLETURN_EXPECTED = Tokenized(
    tokens=_TEKKEN_SYSTEM_SINGLETURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SPM_SYSTEM_MULTITURN_EXPECTED = Tokenized(
    tokens=_SPM_SYSTEM_MULTITURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_SYSTEM_MULTITURN_EXPECTED = Tokenized(
    tokens=_TEKKEN_SYSTEM_MULTITURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SPM_TOOLS_SINGLETURN_EXPECTED = Tokenized(
    tokens=_SPM_TOOLS_SINGLETURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_TOOLS_SINGLETURN_EXPECTED = Tokenized(
    tokens=_TEKKEN_TOOLS_SINGLETURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SPM_TOOLS_MULTITURN_EXPECTED = Tokenized(
    tokens=_SPM_TOOLS_MULTITURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_TOOLS_MULTITURN_EXPECTED = Tokenized(
    tokens=_TEKKEN_TOOLS_MULTITURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SPM_SYSTEM_TOOLS_MULTITURN_EXPECTED = Tokenized(
    tokens=_SPM_SYSTEM_TOOLS_MULTITURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_SYSTEM_TOOLS_MULTITURN_EXPECTED = Tokenized(
    tokens=_TEKKEN_SYSTEM_TOOLS_MULTITURN_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SPM_PREFIXED_FINAL_MESSAGE_EXPECTED = Tokenized(
    tokens=_SPM_PREFIXED_FINAL_MESSAGE_TOKENS, prefix_ids=[1049], media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_PREFIXED_FINAL_MESSAGE_EXPECTED = Tokenized(
    tokens=_TEKKEN_PREFIXED_FINAL_MESSAGE_TOKENS, prefix_ids=[1100], media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SPM_TRAILING_SPACES_KEPT_EXPECTED = Tokenized(
    tokens=_SPM_TRAILING_SPACES_KEPT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SPM_PREFIX_TRAILING_SPACES_STRIPPED_EXPECTED = Tokenized(
    tokens=_SPM_PREFIX_TRAILING_SPACES_STRIPPED_TOKENS,
    prefix_ids=[1055],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_TEKKEN_TRAILING_SPACES_KEPT_EXPECTED = Tokenized(
    tokens=_TEKKEN_TRAILING_SPACES_KEPT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_PREFIX_TRAILING_SPACES_STRIPPED_EXPECTED = Tokenized(
    tokens=_TEKKEN_PREFIX_TRAILING_SPACES_STRIPPED_TOKENS,
    prefix_ids=[1098],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_SPM_ASSISTANT_TOOL_CALLS_EXPECTED = Tokenized(
    tokens=_SPM_ASSISTANT_TOOL_CALLS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_ASSISTANT_TOOL_CALLS_EXPECTED = Tokenized(
    tokens=_TEKKEN_ASSISTANT_TOOL_CALLS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SPM_TOOL_MESSAGE_EXPECTED = Tokenized(
    tokens=_SPM_TOOL_MESSAGE_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_TOOL_MESSAGE_EXPECTED = Tokenized(
    tokens=_TEKKEN_TOOL_MESSAGE_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SPM_TOOL_MESSAGE_MULTIPLE_SHOTS_WITH_HISTORY_EXPECTED = Tokenized(
    tokens=_SPM_TOOL_MESSAGE_MULTIPLE_SHOTS_WITH_HISTORY_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_TOOL_MESSAGE_MULTIPLE_SHOTS_WITH_HISTORY_EXPECTED = Tokenized(
    tokens=_TEKKEN_TOOL_MESSAGE_MULTIPLE_SHOTS_WITH_HISTORY_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SPM_TOOL_MESSAGE_MULTIPLE_CALLS_EXPECTED = Tokenized(
    tokens=_SPM_TOOL_MESSAGE_MULTIPLE_CALLS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_TOOL_MESSAGE_MULTIPLE_CALLS_EXPECTED = Tokenized(
    tokens=_TEKKEN_TOOL_MESSAGE_MULTIPLE_CALLS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SPM_TOOL_MESSAGE_PLAIN_STRING_EXPECTED = Tokenized(
    tokens=_SPM_TOOL_MESSAGE_PLAIN_STRING_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_TOOL_MESSAGE_PLAIN_STRING_EXPECTED = Tokenized(
    tokens=_TEKKEN_TOOL_MESSAGE_PLAIN_STRING_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SPM_TOOL_MESSAGE_JSON_OBJECT_STRING_EXPECTED = Tokenized(
    tokens=_SPM_TOOL_MESSAGE_JSON_OBJECT_STRING_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_TOOL_MESSAGE_JSON_OBJECT_STRING_EXPECTED = Tokenized(
    tokens=_TEKKEN_TOOL_MESSAGE_JSON_OBJECT_STRING_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SPM_TOOL_MESSAGE_TEXT_CHUNK_LIST_EXPECTED = Tokenized(
    tokens=_SPM_TOOL_MESSAGE_TEXT_CHUNK_LIST_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_TOOL_MESSAGE_TEXT_CHUNK_LIST_EXPECTED = Tokenized(
    tokens=_TEKKEN_TOOL_MESSAGE_TEXT_CHUNK_LIST_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SPM_TOOL_CALL_WITHOUT_ID_EXPECTED = Tokenized(
    tokens=_SPM_TOOL_CALL_WITHOUT_ID_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_TOOL_CALL_WITHOUT_ID_EXPECTED = Tokenized(
    tokens=_TEKKEN_TOOL_CALL_WITHOUT_ID_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SPM_NON_ASCII_TOOLS_CALLS_AND_RESULTS_EXPECTED = Tokenized(
    tokens=_SPM_NON_ASCII_TOOLS_CALLS_AND_RESULTS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_NON_ASCII_TOOLS_CALLS_AND_RESULTS_EXPECTED = Tokenized(
    tokens=_TEKKEN_NON_ASCII_TOOLS_CALLS_AND_RESULTS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_USER_TEXT_CHUNKS_EXPECTED = Tokenized(
    tokens=_TEKKEN_USER_TEXT_CHUNKS_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_USER_TEXT_CHUNKS_SYSTEM_PROMPT_EXPECTED = Tokenized(
    tokens=_TEKKEN_USER_TEXT_CHUNKS_SYSTEM_PROMPT_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_SYSTEM_PROMPT_LAST_USER_ONLY_EXPECTED = Tokenized(
    tokens=_TEKKEN_SYSTEM_PROMPT_LAST_USER_ONLY_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_MM_TEXT_THEN_IMAGE_EXPECTED = Tokenized(
    tokens=_TEKKEN_MM_TEXT_THEN_IMAGE_TOKENS,
    images=[_RED_16X16_IMAGE],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_TEKKEN_MM_TEXT_THEN_IMAGE_SYSTEM_PROMPT_EXPECTED = Tokenized(
    tokens=_TEKKEN_MM_TEXT_THEN_IMAGE_SYSTEM_PROMPT_TOKENS,
    images=[_RED_16X16_IMAGE],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_TEKKEN_MM_IMAGE_USER_EXPECTED = Tokenized(
    tokens=_TEKKEN_MM_IMAGE_USER_TOKENS, images=[_RED_16X16_IMAGE], media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_MM_MULTI_IMAGE_USER_EXPECTED = Tokenized(
    tokens=_TEKKEN_MM_MULTI_IMAGE_USER_TOKENS,
    images=[_RED_16X16_IMAGE, _BLUE_16X16_IMAGE],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_TEKKEN_MM_MULTITURN_IMAGE_EXPECTED = Tokenized(
    tokens=_TEKKEN_MM_MULTITURN_IMAGE_TOKENS,
    images=[_RED_16X16_IMAGE, _RED_16X16_IMAGE],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)
_SPM_ARBITRARY_TOOL_CALL_ID_X_EXPECTED = Tokenized(
    tokens=_SPM_ARBITRARY_TOOL_CALL_ID_X_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_SPM_ARBITRARY_TOOL_CALL_ID_CALL_ID_EXPECTED = Tokenized(
    tokens=_SPM_ARBITRARY_TOOL_CALL_ID_CALL_ID_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_ARBITRARY_TOOL_CALL_ID_X_EXPECTED = Tokenized(
    tokens=_TEKKEN_ARBITRARY_TOOL_CALL_ID_X_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_ARBITRARY_TOOL_CALL_ID_CALL_ID_EXPECTED = Tokenized(
    tokens=_TEKKEN_ARBITRARY_TOOL_CALL_ID_CALL_ID_TOKENS, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
)
_TEKKEN_MM_USER_IMAGE_URL_EXPECTED = Tokenized(
    tokens=_TEKKEN_MM_USER_IMAGE_URL_TOKENS,
    images=[_RED_16X16_IMAGE],
    media_encoding_policy=MediaEncodingPolicy.TOKENIZED,
)

_SPM_NORMAL_TEXT = "<s>[INST]▁a[/INST]▁b</s>[INST]▁c[/INST]▁d</s>"
_TEKKEN_NORMAL_TEXT = "<s>[INST]a[/INST]b</s>[INST]c[/INST]d</s>"
_SPM_SYSTEM_SINGLETURN_TEXT = "<s>[INST]▁SYSTEM<0x0A><0x0A>a[/INST]"
_TEKKEN_SYSTEM_SINGLETURN_TEXT = "<s>[INST]SYSTEM\n\na[/INST]"
_SPM_SYSTEM_MULTITURN_TEXT = "<s>[INST]▁a[/INST]▁b</s>[INST]▁SYSTEM<0x0A><0x0A>c[/INST]▁d</s>"
_TEKKEN_SYSTEM_MULTITURN_TEXT = "<s>[INST]a[/INST]b</s>[INST]SYSTEM\n\nc[/INST]d</s>"
_SPM_TOOLS_SINGLETURN_TEXT = (
    '<s>[AVAILABLE_TOOLS]▁[{"type":▁"function",▁"function":'
    '▁{"name":▁"tool1",▁"description":▁"1",▁"parameters":▁{}}}][/AVAILABLE_TOOLS][INST]▁a[/INST]'
)
_TEKKEN_TOOLS_SINGLETURN_TEXT = (
    '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "tool1", '
    '"description": "1", "parameters": {}}}][/AVAILABLE_TOOLS][INST]a[/INST]'
)
_SPM_TOOLS_MULTITURN_TEXT = (
    "<s>[INST]▁a[/INST]▁b</s>[AVAILABLE_TOOLS]▁["
    '{"type":▁"function",▁"function":▁{"name":▁"tool1",▁"description":▁"1",▁"parameters":▁{}}},'
    '▁{"type":▁"function",▁"function":▁{"name":▁"tool2",▁"description":▁"2",▁"parameters":▁{}}}]'
    "[/AVAILABLE_TOOLS][INST]▁c[/INST]▁d</s>"
)
_TEKKEN_TOOLS_MULTITURN_TEXT = (
    "<s>[INST]a[/INST]b</s>[AVAILABLE_TOOLS]["
    '{"type": "function", "function": {"name": "tool1", "description": "1", "parameters": {}}}, '
    '{"type": "function", "function": {"name": "tool2", "description": "2", "parameters": {}}}]'
    "[/AVAILABLE_TOOLS][INST]c[/INST]d</s>"
)
_SPM_SYSTEM_TOOLS_MULTITURN_TEXT = (
    "<s>[INST]▁a[/INST]▁b</s>[AVAILABLE_TOOLS]▁["
    '{"type":▁"function",▁"function":▁{"name":▁"tool1",▁"description":▁"1",▁"parameters":▁{}}}'
    "][/AVAILABLE_TOOLS][INST]▁SYSTEM<0x0A><0x0A>c[/INST]▁d</s>"
)
_TEKKEN_SYSTEM_TOOLS_MULTITURN_TEXT = (
    "<s>[INST]a[/INST]b</s>[AVAILABLE_TOOLS]["
    '{"type": "function", "function": {"name": "tool1", "description": "1", "parameters": {}}}'
    "][/AVAILABLE_TOOLS][INST]SYSTEM\n\nc[/INST]d</s>"
)
_SPM_PREFIXED_FINAL_MESSAGE_TEXT = "<s>[INST]▁a[/INST]▁b</s>[INST]▁SYSTEM<0x0A><0x0A>c[/INST]▁d"
_TEKKEN_PREFIXED_FINAL_MESSAGE_TEXT = "<s>[INST]a[/INST]b</s>[INST]SYSTEM\n\nc[/INST]d"
_SPM_TRAILING_SPACES_KEPT_TEXT = "<s>[INST]▁a[/INST]▁b▁▁</s>"
_SPM_PREFIX_TRAILING_SPACES_STRIPPED_TEXT = "<s>[INST]▁a[/INST]▁b"
_TEKKEN_TRAILING_SPACES_KEPT_TEXT = "<s>[INST]a[/INST]b  </s>"
_TEKKEN_PREFIX_TRAILING_SPACES_STRIPPED_TEXT = "<s>[INST]a[/INST]b"
_SPM_ASSISTANT_TOOL_CALLS_TEXT = (
    '<s>[INST]▁a[/INST][TOOL_CALLS]▁[{"name":▁"b",▁"arguments":▁{},▁"id":▁"123456789"}]</s>'
)
_TEKKEN_ASSISTANT_TOOL_CALLS_TEXT = (
    '<s>[INST]a[/INST][TOOL_CALLS][{"name": "b", "arguments": {}, "id": "123456789"}]</s>'
)
_SPM_TOOL_MESSAGE_TEXT = '<s>[INST]▁a[/INST][TOOL_RESULTS]▁{"content":▁"d",▁"call_id":▁"123456789"}[/TOOL_RESULTS]'
_TEKKEN_TOOL_MESSAGE_TEXT = '<s>[INST]a[/INST][TOOL_RESULTS]{"content": "d", "call_id": "123456789"}[/TOOL_RESULTS]'
_SPM_TOOL_MESSAGE_MULTIPLE_SHOTS_WITH_HISTORY_TEXT = (
    '<s>[INST]▁a[/INST][TOOL_CALLS]▁[{"name":▁"b",▁"arguments":▁{},▁"id":▁"0"}]</s>'
    '[TOOL_RESULTS]▁{"content":▁"d",▁"call_id":▁"0"}[/TOOL_RESULTS]▁e</s>[INST]▁f[/INST]'
    '[TOOL_CALLS]▁[{"name":▁"b",▁"arguments":▁{},▁"id":▁"1"}]</s>'
    '[TOOL_RESULTS]▁{"content":▁"d",▁"call_id":▁"1"}[/TOOL_RESULTS]'
)
_TEKKEN_TOOL_MESSAGE_MULTIPLE_SHOTS_WITH_HISTORY_TEXT = (
    '<s>[INST]a[/INST][TOOL_CALLS][{"name": "b", "arguments": {}, "id": "0"}]</s>'
    '[TOOL_RESULTS]{"content": "d", "call_id": "0"}[/TOOL_RESULTS]e</s>[INST]f[/INST]'
    '[TOOL_CALLS][{"name": "b", "arguments": {}, "id": "1"}]</s>'
    '[TOOL_RESULTS]{"content": "d", "call_id": "1"}[/TOOL_RESULTS]'
)
_SPM_TOOL_MESSAGE_MULTIPLE_CALLS_TEXT = (
    '<s>[INST]▁a[/INST][TOOL_CALLS]▁[{"name":▁"b",▁"arguments":▁{},▁"id":▁"0"},▁'
    '{"name":▁"q",▁"arguments":▁{},▁"id":▁"1"}]</s>'
    '[TOOL_RESULTS]▁{"content":▁"d",▁"call_id":▁"0"}[/TOOL_RESULTS]'
    '[TOOL_RESULTS]▁{"content":▁"d",▁"call_id":▁"1"}[/TOOL_RESULTS]▁e</s>[INST]▁f[/INST]'
    '[TOOL_CALLS]▁[{"name":▁"b",▁"arguments":▁{},▁"id":▁"2"},▁'
    '{"name":▁"q",▁"arguments":▁{},▁"id":▁"3"}]</s>'
    '[TOOL_RESULTS]▁{"content":▁"d",▁"call_id":▁"2"}[/TOOL_RESULTS]'
    '[TOOL_RESULTS]▁{"content":▁"d",▁"call_id":▁"3"}[/TOOL_RESULTS]'
)
_TEKKEN_TOOL_MESSAGE_MULTIPLE_CALLS_TEXT = (
    '<s>[INST]a[/INST][TOOL_CALLS][{"name": "b", "arguments": {}, "id": "0"}, '
    '{"name": "q", "arguments": {}, "id": "1"}]</s>'
    '[TOOL_RESULTS]{"content": "d", "call_id": "0"}[/TOOL_RESULTS]'
    '[TOOL_RESULTS]{"content": "d", "call_id": "1"}[/TOOL_RESULTS]e</s>[INST]f[/INST]'
    '[TOOL_CALLS][{"name": "b", "arguments": {}, "id": "2"}, '
    '{"name": "q", "arguments": {}, "id": "3"}]</s>'
    '[TOOL_RESULTS]{"content": "d", "call_id": "2"}[/TOOL_RESULTS]'
    '[TOOL_RESULTS]{"content": "d", "call_id": "3"}[/TOOL_RESULTS]'
)
_SPM_TOOL_MESSAGE_PLAIN_STRING_TEXT = (
    '<s>[INST]▁a[/INST][TOOL_CALLS]▁[{"name":▁"b",▁"arguments":▁{},▁"id":▁"123456789"}]</s>'
    '[TOOL_RESULTS]▁{"content":▁"d",▁"call_id":▁"123456789"}[/TOOL_RESULTS]'
)
_TEKKEN_TOOL_MESSAGE_PLAIN_STRING_TEXT = (
    '<s>[INST]a[/INST][TOOL_CALLS][{"name": "b", "arguments": {}, "id": "123456789"}]</s>'
    '[TOOL_RESULTS]{"content": "d", "call_id": "123456789"}[/TOOL_RESULTS]'
)
_SPM_TOOL_MESSAGE_JSON_OBJECT_STRING_TEXT = (
    '<s>[INST]▁a[/INST][TOOL_CALLS]▁[{"name":▁"b",▁"arguments":▁{},▁"id":▁"123456789"}]</s>'
    '[TOOL_RESULTS]▁{"content":▁{"a":▁1},▁"call_id":▁"123456789"}[/TOOL_RESULTS]'
)
_TEKKEN_TOOL_MESSAGE_JSON_OBJECT_STRING_TEXT = (
    '<s>[INST]a[/INST][TOOL_CALLS][{"name": "b", "arguments": {}, "id": "123456789"}]</s>'
    '[TOOL_RESULTS]{"content": {"a": 1}, "call_id": "123456789"}[/TOOL_RESULTS]'
)
_SPM_TOOL_MESSAGE_TEXT_CHUNK_LIST_TEXT = (
    r'<s>[INST]▁a[/INST][TOOL_CALLS]▁[{"name":▁"b",▁"arguments":▁{},▁"id":▁"123456789"}]</s>'
    r'[TOOL_RESULTS]▁{"content":▁"d{\"a\":▁1}",▁"call_id":▁"123456789"}[/TOOL_RESULTS]'
)
_TEKKEN_TOOL_MESSAGE_TEXT_CHUNK_LIST_TEXT = (
    r'<s>[INST]a[/INST][TOOL_CALLS][{"name": "b", "arguments": {}, "id": "123456789"}]</s>'
    r'[TOOL_RESULTS]{"content": "d{\"a\": 1}", "call_id": "123456789"}[/TOOL_RESULTS]'
)
_SPM_TOOL_CALL_WITHOUT_ID_TEXT = '<s>[INST]▁a[/INST][TOOL_CALLS]▁[{"name":▁"b",▁"arguments":▁{}}]</s>'
_TEKKEN_TOOL_CALL_WITHOUT_ID_TEXT = '<s>[INST]a[/INST][TOOL_CALLS][{"name": "b", "arguments": {}}]</s>'
_SPM_NON_ASCII_TOOLS_CALLS_AND_RESULTS_TEXT = (
    '<s>[AVAILABLE_TOOLS]▁[{"type":▁"function",▁"function":▁{"name":▁"f",▁"description":▁"café",▁"parameters":▁{}}}'
    '][/AVAILABLE_TOOLS][INST]▁a[/INST][TOOL_CALLS]▁[{"name":▁"f",▁"arguments":▁{"x":▁"é"},▁"id":▁"123456789"}]</s>'
    '[TOOL_RESULTS]▁{"content":▁"é",▁"call_id":▁"123456789"}[/TOOL_RESULTS]'
)
_TEKKEN_NON_ASCII_TOOLS_CALLS_AND_RESULTS_TEXT = (
    '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "café", '
    '"parameters": {}}}][/AVAILABLE_TOOLS][INST]a[/INST][TOOL_CALLS][{"name": "f", "arguments": '
    '{"x": "é"}, "id": "123456789"}]</s>[TOOL_RESULTS]{"content": "é", "call_id": "123456789"}[/TOOL_RESULTS]'
)
_TEKKEN_USER_TEXT_CHUNKS_TEXT = "<s>[INST]ab[/INST]"
_TEKKEN_USER_TEXT_CHUNKS_SYSTEM_PROMPT_TEXT = "<s>[INST]s\n\nab[/INST]"
_TEKKEN_SYSTEM_PROMPT_LAST_USER_ONLY_TEXT = "<s>[INST]a[/INST]b</s>[INST]s\n\nc[/INST]"
_TEKKEN_MM_TEXT_THEN_IMAGE_TEXT = "<s>[INST][IMG][IMG_END]a[/INST]"
_TEKKEN_MM_TEXT_THEN_IMAGE_SYSTEM_PROMPT_TEXT = "<s>[INST]s\n\n[IMG][IMG_END]a[/INST]"
_TEKKEN_MM_IMAGE_USER_TEXT = "<s>[INST][IMG][IMG_END]a[/INST]"
_TEKKEN_MM_MULTI_IMAGE_USER_TEXT = "<s>[INST][IMG][IMG_END][IMG][IMG_END][/INST]"
_TEKKEN_MM_MULTITURN_IMAGE_TEXT = "<s>[INST][IMG][IMG_END][/INST]b</s>[INST][IMG][IMG_END][/INST]d</s>"
_SPM_ARBITRARY_TOOL_CALL_ID_X_TEXT = (
    '<s>[INST]▁a[/INST][TOOL_CALLS]▁[{"name":▁"f",▁"arguments":▁{},▁"id":▁"x"}]</s>'
    '[TOOL_RESULTS]▁{"content":▁"b",▁"call_id":▁"x"}[/TOOL_RESULTS]'
)
_SPM_ARBITRARY_TOOL_CALL_ID_CALL_ID_TEXT = (
    '<s>[INST]▁a[/INST][TOOL_CALLS]▁[{"name":▁"f",▁"arguments":▁{},▁"id":▁"call/id-1"}]</s>'
    '[TOOL_RESULTS]▁{"content":▁"b",▁"call_id":▁"call/id-1"}[/TOOL_RESULTS]'
)
_TEKKEN_ARBITRARY_TOOL_CALL_ID_X_TEXT = (
    '<s>[INST]a[/INST][TOOL_CALLS][{"name": "f", "arguments": {}, "id": "x"}]</s>'
    '[TOOL_RESULTS]{"content": "b", "call_id": "x"}[/TOOL_RESULTS]'
)
_TEKKEN_ARBITRARY_TOOL_CALL_ID_CALL_ID_TEXT = (
    '<s>[INST]a[/INST][TOOL_CALLS][{"name": "f", "arguments": {}, "id": "call/id-1"}]</s>'
    '[TOOL_RESULTS]{"content": "b", "call_id": "call/id-1"}[/TOOL_RESULTS]'
)
_TEKKEN_MM_USER_IMAGE_URL_TEXT = "<s>[INST][IMG][IMG_END]Here is content[/INST]"

_TOOL_CALL_AND_CONTENT_MESSAGE = r"^Cannot have tool calls and content defined in the same assistant message"
_INVALID_ASSISTANT_MESSAGE = r"^Invalid assistant message:"
_SYSTEM_MESSAGE_NOT_IMPLEMENTED_MESSAGE = r"^System message encoding not implemented for InstructTokenizerV3$"


@pytest.fixture(scope="module")
def spm_tokenizer() -> InstructTokenizer:
    r"""Provide the bundled v3 SentencePiece instruct tokenizer."""
    return MistralTokenizer.v3().instruct_tokenizer


@pytest.fixture(scope="module")
def tekken_tokenizer() -> InstructTokenizer:
    r"""Provide the bundled v3 Tekken instruct tokenizer."""
    return MistralTokenizer.v3(is_tekken=True).instruct_tokenizer


@pytest.fixture(scope="module")
def tekken_mm_tokenizer() -> InstructTokenizer:
    r"""Provide the bundled v3 Tekken tokenizer with image encoding."""
    return MistralTokenizer.v3(is_tekken=True, is_mm=True).instruct_tokenizer


def _build_tool_message_multiple_shots_with_history_request() -> InstructRequest[ChatMessage, Tool]:
    r"""Build a v3 request with tool-call history across multiple shots."""
    return InstructRequest[ChatMessage, Tool](
        messages=[
            UserMessage(content="a"),
            AssistantMessage(tool_calls=[ToolCall(id="0", function=FunctionCall(name="b", arguments="{}"))]),
            ToolMessage(name="b", content="d", tool_call_id="0"),
            AssistantMessage(content="e"),
            UserMessage(content="f"),
            AssistantMessage(tool_calls=[ToolCall(id="1", function=FunctionCall(name="b", arguments="{}"))]),
            ToolMessage(name="b", content="d", tool_call_id="1"),
        ]
    )


def _build_tool_message_multiple_calls_request() -> InstructRequest[ChatMessage, Tool]:
    r"""Build a v3 request with two calls in each of two assistant turns."""
    return InstructRequest[ChatMessage, Tool](
        messages=[
            UserMessage(content="a"),
            AssistantMessage(
                tool_calls=[
                    ToolCall(id="0", function=FunctionCall(name="b", arguments="{}")),
                    ToolCall(id="1", function=FunctionCall(name="q", arguments="{}")),
                ]
            ),
            ToolMessage(name="b", content="d", tool_call_id="0"),
            ToolMessage(name="q", content="d", tool_call_id="1"),
            AssistantMessage(content="e"),
            UserMessage(content="f"),
            AssistantMessage(
                tool_calls=[
                    ToolCall(id="2", function=FunctionCall(name="b", arguments="{}")),
                    ToolCall(id="3", function=FunctionCall(name="q", arguments="{}")),
                ]
            ),
            ToolMessage(name="b", content="d", tool_call_id="2"),
            ToolMessage(name="q", content="d", tool_call_id="3"),
        ]
    )


def _build_tool_message_plain_string_request() -> InstructRequest[ChatMessage, Tool]:
    r"""Build a v3 request with a plain-string tool result."""
    return _build_tool_message_request(content="d")


def _build_tool_message_json_object_string_request() -> InstructRequest[ChatMessage, Tool]:
    r"""Build a v3 request with a JSON-object-string tool result."""
    return _build_tool_message_request(content='{"a": 1}')


def _build_tool_message_text_chunk_list_request() -> InstructRequest[ChatMessage, Tool]:
    r"""Build a v3 request with a text-chunk-list tool result."""
    return _build_tool_message_request(content=[TextChunk(text="d"), TextChunk(text='{"a": 1}')])


def _build_tool_message_request(content: str | list[ContentChunk]) -> InstructRequest[ChatMessage, Tool]:
    r"""Build a v3 one-call request with the supplied result content."""
    return InstructRequest[ChatMessage, Tool](
        messages=[
            UserMessage(content="a"),
            AssistantMessage(tool_calls=[ToolCall(id="123456789", function=FunctionCall(name="b", arguments="{}"))]),
            ToolMessage(name="b", content=content, tool_call_id="123456789"),
        ]
    )


def _build_explicit_null_id_request() -> InstructRequest[ChatMessage, Tool]:
    r"""Build a v3 request with an explicit null-like tool-call ID."""
    return build_tool_call_request(
        tool_call=ToolCall(id="null", function=FunctionCall(name="b", arguments="{}")), settings=None
    )


def _build_default_id_request() -> InstructRequest[ChatMessage, Tool]:
    r"""Build a v3 request with a default tool-call ID."""
    return build_tool_call_request(tool_call=ToolCall(function=FunctionCall(name="b", arguments="{}")), settings=None)


def _build_non_ascii_tools_calls_and_results_request() -> InstructRequest[ChatMessage, Tool]:
    r"""Build a v3 request with non-ASCII tool metadata, arguments and result."""
    return InstructRequest[ChatMessage, Tool](
        available_tools=[Tool(function=Function(name="f", description="café", parameters={}))],
        messages=[
            UserMessage(content="a"),
            AssistantMessage(
                tool_calls=[ToolCall(id="123456789", function=FunctionCall(name="f", arguments='{"x": "é"}'))]
            ),
            ToolMessage(name="f", content="é", tool_call_id="123456789"),
        ],
    )


def _build_user_text_chunks_request() -> InstructRequest[ChatMessage, Tool]:
    r"""Build a v3 request with two user text chunks."""
    return InstructRequest[ChatMessage, Tool](
        messages=[UserMessage(content=[TextChunk(text="a"), TextChunk(text="b")])]
    )


def _build_user_text_chunks_system_prompt_request() -> InstructRequest[ChatMessage, Tool]:
    r"""Build a v3 request with two user text chunks and a system prompt."""
    return InstructRequest[ChatMessage, Tool](
        messages=[UserMessage(content=[TextChunk(text="a"), TextChunk(text="b")])],
        system_prompt="s",
    )


def _build_system_prompt_last_user_only_request() -> InstructRequest[ChatMessage, Tool]:
    r"""Build a v3 request with list content before a prompted final user."""
    return InstructRequest[ChatMessage, Tool](
        messages=[
            UserMessage(content=[TextChunk(text="a")]),
            AssistantMessage(content="b"),
            UserMessage(content="c"),
        ],
        system_prompt="s",
    )


def _build_text_then_image_request() -> InstructRequest[ChatMessage, Tool]:
    r"""Build a v3 request with text followed by a red image chunk."""
    return InstructRequest[ChatMessage, Tool](
        messages=[
            UserMessage(
                content=[
                    TextChunk(text="a"),
                    ImageChunk(image=Image.new(mode="RGB", size=(16, 16), color="red")),
                ]
            )
        ]
    )


def _build_text_then_image_system_prompt_request() -> InstructRequest[ChatMessage, Tool]:
    r"""Build a v3 request with a prompt and text followed by a red image."""
    return InstructRequest[ChatMessage, Tool](
        messages=[
            UserMessage(
                content=[
                    TextChunk(text="a"),
                    ImageChunk(image=Image.new(mode="RGB", size=(16, 16), color="red")),
                ]
            )
        ],
        system_prompt="s",
    )


def _build_tool_call_and_content_request() -> InstructRequest[ChatMessage, Tool]:
    r"""Build a v3 request combining assistant content and one tool call."""
    return InstructRequest[ChatMessage, Tool](
        messages=[
            UserMessage(content="a"),
            AssistantMessage(
                content="b", tool_calls=[ToolCall(id="0", function=FunctionCall(name="b", arguments="{}"))]
            ),
        ]
    )


@pytest.mark.parametrize(
    argnames="backend, request_builder, expected, expected_text",
    argvalues=[
        pytest.param(
            "spm",
            partial(build_normal_request, settings=None),
            _SPM_NORMAL_EXPECTED,
            _SPM_NORMAL_TEXT,
            id="spm-normal",
        ),
        pytest.param(
            "tekken",
            partial(build_normal_request, settings=None),
            _TEKKEN_NORMAL_EXPECTED,
            _TEKKEN_NORMAL_TEXT,
            id="tekken-normal",
        ),
        pytest.param(
            "spm",
            partial(build_system_singleturn_request, settings=None),
            _SPM_SYSTEM_SINGLETURN_EXPECTED,
            _SPM_SYSTEM_SINGLETURN_TEXT,
            id="spm-system-singleturn",
        ),
        pytest.param(
            "tekken",
            partial(build_system_singleturn_request, settings=None),
            _TEKKEN_SYSTEM_SINGLETURN_EXPECTED,
            _TEKKEN_SYSTEM_SINGLETURN_TEXT,
            id="tekken-system-singleturn",
        ),
        pytest.param(
            "spm",
            partial(build_system_multiturn_request, settings=None),
            _SPM_SYSTEM_MULTITURN_EXPECTED,
            _SPM_SYSTEM_MULTITURN_TEXT,
            id="spm-system-multiturn",
        ),
        pytest.param(
            "tekken",
            partial(build_system_multiturn_request, settings=None),
            _TEKKEN_SYSTEM_MULTITURN_EXPECTED,
            _TEKKEN_SYSTEM_MULTITURN_TEXT,
            id="tekken-system-multiturn",
        ),
        pytest.param(
            "spm",
            partial(build_tools_singleturn_request, settings=None),
            _SPM_TOOLS_SINGLETURN_EXPECTED,
            _SPM_TOOLS_SINGLETURN_TEXT,
            id="spm-tools-singleturn",
        ),
        pytest.param(
            "tekken",
            partial(build_tools_singleturn_request, settings=None),
            _TEKKEN_TOOLS_SINGLETURN_EXPECTED,
            _TEKKEN_TOOLS_SINGLETURN_TEXT,
            id="tekken-tools-singleturn",
        ),
        pytest.param(
            "spm",
            partial(build_tools_multiturn_request, settings=None),
            _SPM_TOOLS_MULTITURN_EXPECTED,
            _SPM_TOOLS_MULTITURN_TEXT,
            id="spm-tools-multiturn",
        ),
        pytest.param(
            "tekken",
            partial(build_tools_multiturn_request, settings=None),
            _TEKKEN_TOOLS_MULTITURN_EXPECTED,
            _TEKKEN_TOOLS_MULTITURN_TEXT,
            id="tekken-tools-multiturn",
        ),
        pytest.param(
            "spm",
            partial(build_system_tools_multiturn_request, settings=None),
            _SPM_SYSTEM_TOOLS_MULTITURN_EXPECTED,
            _SPM_SYSTEM_TOOLS_MULTITURN_TEXT,
            id="spm-system-tools-multiturn",
        ),
        pytest.param(
            "tekken",
            partial(build_system_tools_multiturn_request, settings=None),
            _TEKKEN_SYSTEM_TOOLS_MULTITURN_EXPECTED,
            _TEKKEN_SYSTEM_TOOLS_MULTITURN_TEXT,
            id="tekken-system-tools-multiturn",
        ),
        pytest.param(
            "spm",
            partial(build_prefixed_final_message_request, settings=None),
            _SPM_PREFIXED_FINAL_MESSAGE_EXPECTED,
            _SPM_PREFIXED_FINAL_MESSAGE_TEXT,
            id="spm-prefixed-final-message",
        ),
        pytest.param(
            "tekken",
            partial(build_prefixed_final_message_request, settings=None),
            _TEKKEN_PREFIXED_FINAL_MESSAGE_EXPECTED,
            _TEKKEN_PREFIXED_FINAL_MESSAGE_TEXT,
            id="tekken-prefixed-final-message",
        ),
        pytest.param(
            "spm",
            partial(build_assistant_tool_calls_request, settings=None),
            _SPM_ASSISTANT_TOOL_CALLS_EXPECTED,
            _SPM_ASSISTANT_TOOL_CALLS_TEXT,
            id="spm-shared-assistant-tool-calls",
        ),
        pytest.param(
            "tekken",
            partial(build_assistant_tool_calls_request, settings=None),
            _TEKKEN_ASSISTANT_TOOL_CALLS_EXPECTED,
            _TEKKEN_ASSISTANT_TOOL_CALLS_TEXT,
            id="tekken-shared-assistant-tool-calls",
        ),
        pytest.param(
            "spm",
            partial(build_tool_message_request, settings=None),
            _SPM_TOOL_MESSAGE_EXPECTED,
            _SPM_TOOL_MESSAGE_TEXT,
            id="spm-shared-tool-message",
        ),
        pytest.param(
            "tekken",
            partial(build_tool_message_request, settings=None),
            _TEKKEN_TOOL_MESSAGE_EXPECTED,
            _TEKKEN_TOOL_MESSAGE_TEXT,
            id="tekken-shared-tool-message",
        ),
        pytest.param(
            "spm",
            _build_tool_message_multiple_shots_with_history_request,
            _SPM_TOOL_MESSAGE_MULTIPLE_SHOTS_WITH_HISTORY_EXPECTED,
            _SPM_TOOL_MESSAGE_MULTIPLE_SHOTS_WITH_HISTORY_TEXT,
            id="spm-tool-message-multiple-shots-with-history",
        ),
        pytest.param(
            "tekken",
            _build_tool_message_multiple_shots_with_history_request,
            _TEKKEN_TOOL_MESSAGE_MULTIPLE_SHOTS_WITH_HISTORY_EXPECTED,
            _TEKKEN_TOOL_MESSAGE_MULTIPLE_SHOTS_WITH_HISTORY_TEXT,
            id="tekken-tool-message-multiple-shots-with-history",
        ),
        pytest.param(
            "spm",
            _build_tool_message_multiple_calls_request,
            _SPM_TOOL_MESSAGE_MULTIPLE_CALLS_EXPECTED,
            _SPM_TOOL_MESSAGE_MULTIPLE_CALLS_TEXT,
            id="spm-tool-message-multiple-calls",
        ),
        pytest.param(
            "tekken",
            _build_tool_message_multiple_calls_request,
            _TEKKEN_TOOL_MESSAGE_MULTIPLE_CALLS_EXPECTED,
            _TEKKEN_TOOL_MESSAGE_MULTIPLE_CALLS_TEXT,
            id="tekken-tool-message-multiple-calls",
        ),
        pytest.param(
            "spm",
            _build_tool_message_plain_string_request,
            _SPM_TOOL_MESSAGE_PLAIN_STRING_EXPECTED,
            _SPM_TOOL_MESSAGE_PLAIN_STRING_TEXT,
            id="spm-tool-message-plain-string",
        ),
        pytest.param(
            "tekken",
            _build_tool_message_plain_string_request,
            _TEKKEN_TOOL_MESSAGE_PLAIN_STRING_EXPECTED,
            _TEKKEN_TOOL_MESSAGE_PLAIN_STRING_TEXT,
            id="tekken-tool-message-plain-string",
        ),
        pytest.param(
            "spm",
            _build_tool_message_json_object_string_request,
            _SPM_TOOL_MESSAGE_JSON_OBJECT_STRING_EXPECTED,
            _SPM_TOOL_MESSAGE_JSON_OBJECT_STRING_TEXT,
            id="spm-tool-message-json-object-string",
        ),
        pytest.param(
            "tekken",
            _build_tool_message_json_object_string_request,
            _TEKKEN_TOOL_MESSAGE_JSON_OBJECT_STRING_EXPECTED,
            _TEKKEN_TOOL_MESSAGE_JSON_OBJECT_STRING_TEXT,
            id="tekken-tool-message-json-object-string",
        ),
        pytest.param(
            "spm",
            _build_tool_message_text_chunk_list_request,
            _SPM_TOOL_MESSAGE_TEXT_CHUNK_LIST_EXPECTED,
            _SPM_TOOL_MESSAGE_TEXT_CHUNK_LIST_TEXT,
            id="spm-tool-message-text-chunk-list",
        ),
        pytest.param(
            "tekken",
            _build_tool_message_text_chunk_list_request,
            _TEKKEN_TOOL_MESSAGE_TEXT_CHUNK_LIST_EXPECTED,
            _TEKKEN_TOOL_MESSAGE_TEXT_CHUNK_LIST_TEXT,
            id="tekken-tool-message-text-chunk-list",
        ),
        pytest.param(
            "spm",
            _build_explicit_null_id_request,
            _SPM_TOOL_CALL_WITHOUT_ID_EXPECTED,
            _SPM_TOOL_CALL_WITHOUT_ID_TEXT,
            id="spm-tool-call-explicit-null-id",
        ),
        pytest.param(
            "tekken",
            _build_explicit_null_id_request,
            _TEKKEN_TOOL_CALL_WITHOUT_ID_EXPECTED,
            _TEKKEN_TOOL_CALL_WITHOUT_ID_TEXT,
            id="tekken-tool-call-explicit-null-id",
        ),
        pytest.param(
            "spm",
            _build_default_id_request,
            _SPM_TOOL_CALL_WITHOUT_ID_EXPECTED,
            _SPM_TOOL_CALL_WITHOUT_ID_TEXT,
            id="spm-tool-call-default-id",
        ),
        pytest.param(
            "tekken",
            _build_default_id_request,
            _TEKKEN_TOOL_CALL_WITHOUT_ID_EXPECTED,
            _TEKKEN_TOOL_CALL_WITHOUT_ID_TEXT,
            id="tekken-tool-call-default-id",
        ),
        pytest.param(
            "spm",
            _build_non_ascii_tools_calls_and_results_request,
            _SPM_NON_ASCII_TOOLS_CALLS_AND_RESULTS_EXPECTED,
            _SPM_NON_ASCII_TOOLS_CALLS_AND_RESULTS_TEXT,
            id="spm-non-ascii-tools-calls-and-results",
        ),
        pytest.param(
            "tekken",
            _build_non_ascii_tools_calls_and_results_request,
            _TEKKEN_NON_ASCII_TOOLS_CALLS_AND_RESULTS_EXPECTED,
            _TEKKEN_NON_ASCII_TOOLS_CALLS_AND_RESULTS_TEXT,
            id="tekken-non-ascii-tools-calls-and-results",
        ),
        pytest.param(
            "tekken",
            _build_user_text_chunks_request,
            _TEKKEN_USER_TEXT_CHUNKS_EXPECTED,
            _TEKKEN_USER_TEXT_CHUNKS_TEXT,
            id="tekken-user-text-chunks",
        ),
        pytest.param(
            "tekken",
            _build_user_text_chunks_system_prompt_request,
            _TEKKEN_USER_TEXT_CHUNKS_SYSTEM_PROMPT_EXPECTED,
            _TEKKEN_USER_TEXT_CHUNKS_SYSTEM_PROMPT_TEXT,
            id="tekken-user-text-chunks-system-prompt",
        ),
        pytest.param(
            "tekken",
            _build_system_prompt_last_user_only_request,
            _TEKKEN_SYSTEM_PROMPT_LAST_USER_ONLY_EXPECTED,
            _TEKKEN_SYSTEM_PROMPT_LAST_USER_ONLY_TEXT,
            id="tekken-system-prompt-last-user-only",
        ),
        pytest.param(
            "tekken_mm",
            _build_text_then_image_request,
            _TEKKEN_MM_TEXT_THEN_IMAGE_EXPECTED,
            _TEKKEN_MM_TEXT_THEN_IMAGE_TEXT,
            id="tekken-mm-text-then-image",
        ),
        pytest.param(
            "tekken_mm",
            _build_text_then_image_system_prompt_request,
            _TEKKEN_MM_TEXT_THEN_IMAGE_SYSTEM_PROMPT_EXPECTED,
            _TEKKEN_MM_TEXT_THEN_IMAGE_SYSTEM_PROMPT_TEXT,
            id="tekken-mm-text-then-image-system-prompt",
        ),
        pytest.param(
            "tekken_mm",
            partial(build_image_user_request, settings=None),
            _TEKKEN_MM_IMAGE_USER_EXPECTED,
            _TEKKEN_MM_IMAGE_USER_TEXT,
            id="tekken-mm-image-user",
        ),
        pytest.param(
            "tekken_mm",
            partial(build_text_then_image_user_request, settings=None),
            _TEKKEN_MM_IMAGE_USER_EXPECTED,
            _TEKKEN_MM_IMAGE_USER_TEXT,
            id="tekken-mm-text-then-image-user",
        ),
        pytest.param(
            "tekken_mm",
            partial(build_multi_image_user_request, settings=None),
            _TEKKEN_MM_MULTI_IMAGE_USER_EXPECTED,
            _TEKKEN_MM_MULTI_IMAGE_USER_TEXT,
            id="tekken-mm-multi-image-user",
        ),
        pytest.param(
            "tekken_mm",
            partial(build_multiturn_image_request, settings=None),
            _TEKKEN_MM_MULTITURN_IMAGE_EXPECTED,
            _TEKKEN_MM_MULTITURN_IMAGE_TEXT,
            id="tekken-mm-multiturn-image",
        ),
        pytest.param(
            "spm",
            partial(build_arbitrary_tool_call_id_request, "x", settings=None),
            _SPM_ARBITRARY_TOOL_CALL_ID_X_EXPECTED,
            _SPM_ARBITRARY_TOOL_CALL_ID_X_TEXT,
            id="spm-shared-arbitrary-tool-call-id-x",
        ),
        pytest.param(
            "spm",
            partial(build_arbitrary_tool_call_id_request, "call/id-1", settings=None),
            _SPM_ARBITRARY_TOOL_CALL_ID_CALL_ID_EXPECTED,
            _SPM_ARBITRARY_TOOL_CALL_ID_CALL_ID_TEXT,
            id="spm-shared-arbitrary-tool-call-id-call-slash-id-1",
        ),
        pytest.param(
            "tekken",
            partial(build_arbitrary_tool_call_id_request, "x", settings=None),
            _TEKKEN_ARBITRARY_TOOL_CALL_ID_X_EXPECTED,
            _TEKKEN_ARBITRARY_TOOL_CALL_ID_X_TEXT,
            id="tekken-shared-arbitrary-tool-call-id-x",
        ),
        pytest.param(
            "tekken",
            partial(build_arbitrary_tool_call_id_request, "call/id-1", settings=None),
            _TEKKEN_ARBITRARY_TOOL_CALL_ID_CALL_ID_EXPECTED,
            _TEKKEN_ARBITRARY_TOOL_CALL_ID_CALL_ID_TEXT,
            id="tekken-shared-arbitrary-tool-call-id-call-slash-id-1",
        ),
        pytest.param(
            "tekken_mm",
            partial(build_user_image_url_request, settings=None),
            _TEKKEN_MM_USER_IMAGE_URL_EXPECTED,
            _TEKKEN_MM_USER_IMAGE_URL_TEXT,
            id="tekken-mm-shared-user-image-url",
        ),
        pytest.param(
            "spm",
            partial(build_trailing_spaces_assistant_request, prefix=False, settings=None),
            _SPM_TRAILING_SPACES_KEPT_EXPECTED,
            _SPM_TRAILING_SPACES_KEPT_TEXT,
            id="spm-shared-trailing-spaces-kept",
        ),
        pytest.param(
            "spm",
            partial(build_trailing_spaces_assistant_request, prefix=True, settings=None),
            _SPM_PREFIX_TRAILING_SPACES_STRIPPED_EXPECTED,
            _SPM_PREFIX_TRAILING_SPACES_STRIPPED_TEXT,
            id="spm-shared-prefix-trailing-spaces-stripped",
        ),
        pytest.param(
            "tekken",
            partial(build_trailing_spaces_assistant_request, prefix=False, settings=None),
            _TEKKEN_TRAILING_SPACES_KEPT_EXPECTED,
            _TEKKEN_TRAILING_SPACES_KEPT_TEXT,
            id="tekken-shared-trailing-spaces-kept",
        ),
        pytest.param(
            "tekken",
            partial(build_trailing_spaces_assistant_request, prefix=True, settings=None),
            _TEKKEN_PREFIX_TRAILING_SPACES_STRIPPED_EXPECTED,
            _TEKKEN_PREFIX_TRAILING_SPACES_STRIPPED_TEXT,
            id="tekken-shared-prefix-trailing-spaces-stripped",
        ),
    ],
)
def test_encode_instruct(
    request: pytest.FixtureRequest,
    backend: str,
    request_builder: Callable[[], InstructRequest[ChatMessage, Tool]],
    expected: Tokenized,
    expected_text: str,
) -> None:
    r"""Preserve complete v3 instruct encodings for each backend and request."""
    tokenizer: InstructTokenizer = request.getfixturevalue(argname=f"{backend}_tokenizer")
    tokenized = tokenizer.encode_instruct(
        request=request_builder(), media_encoding_policy=MediaEncodingPolicy.TOKENIZED
    )
    assert_tokenized_equal(actual=tokenized, expected=expected)
    assert decode_keep(tokenizer=tokenizer, tokenized=tokenized) == expected_text


_DEEP_NESTING_JSON = "[" * 100_000 + "]" * 100_000


@pytest.mark.parametrize(
    argnames="payload",
    argvalues=[
        # Valid JSON that `json.loads` rejects without a JSONDecodeError.
        pytest.param('{"a":' + "1" * 5000 + "}", id="oversized-int"),  # ValueError: over the int digit limit
        # RecursionError where the recursion limit applies; on Python 3.14+ it parses only with a large stack.
        pytest.param(
            _DEEP_NESTING_JSON,
            marks=pytest.mark.skipif(
                not is_unloadable_json(_DEEP_NESTING_JSON),
                reason="json.loads accepts deeply nested JSON on this interpreter (Python 3.14+ with a large stack)",
            ),
            id="deep-nesting",
        ),
    ],
)
@pytest.mark.parametrize(argnames="backend", argvalues=["spm", "tekken"])
def test_encodes_unloadable_json_as_string(request: pytest.FixtureRequest, backend: str, payload: str) -> None:
    r"""Encode tool-call arguments and tool content that json.loads rejects as plain strings."""
    tokenizer: InstructTokenizer = request.getfixturevalue(argname=f"{backend}_tokenizer")
    instruct_request = InstructRequest[ChatMessage, Tool](
        messages=[
            UserMessage(content="a"),
            AssistantMessage(tool_calls=[ToolCall(id="123456789", function=FunctionCall(name="b", arguments=payload))]),
            ToolMessage(name="b", content=payload, tool_call_id="123456789"),
        ]
    )

    text = decode_keep(
        tokenizer=tokenizer,
        tokenized=tokenizer.encode_instruct(
            request=instruct_request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED
        ),
    )

    assert text.count(json.dumps(payload)) == 2


@pytest.mark.parametrize(
    argnames="backend, request_builder, expected_exception, expected_message",
    argvalues=[
        pytest.param(
            "spm",
            _build_tool_call_and_content_request,
            AssertionError,
            _TOOL_CALL_AND_CONTENT_MESSAGE,
            id="spm-tool-call-and-content",
        ),
        pytest.param(
            "spm",
            partial(build_empty_assistant_request, settings=None),
            AssertionError,
            _INVALID_ASSISTANT_MESSAGE,
            id="spm-empty-assistant",
        ),
        pytest.param(
            "tekken",
            _build_tool_call_and_content_request,
            AssertionError,
            _TOOL_CALL_AND_CONTENT_MESSAGE,
            id="tekken-tool-call-and-content",
        ),
        pytest.param(
            "tekken",
            partial(build_empty_assistant_request, settings=None),
            AssertionError,
            _INVALID_ASSISTANT_MESSAGE,
            id="tekken-empty-assistant",
        ),
        pytest.param(
            "spm",
            partial(build_system_message_request, settings=None),
            NotImplementedError,
            _SYSTEM_MESSAGE_NOT_IMPLEMENTED_MESSAGE,
            id="spm-system-message",
        ),
        pytest.param(
            "tekken",
            partial(build_system_message_request, settings=None),
            NotImplementedError,
            _SYSTEM_MESSAGE_NOT_IMPLEMENTED_MESSAGE,
            id="tekken-system-message",
        ),
        pytest.param(
            "spm",
            partial(build_system_message_multiturn_request, settings=None),
            NotImplementedError,
            _SYSTEM_MESSAGE_NOT_IMPLEMENTED_MESSAGE,
            id="spm-system-message-multiturn",
        ),
        pytest.param(
            "tekken",
            partial(build_system_message_multiturn_request, settings=None),
            NotImplementedError,
            _SYSTEM_MESSAGE_NOT_IMPLEMENTED_MESSAGE,
            id="tekken-system-message-multiturn",
        ),
        pytest.param(
            "spm",
            partial(build_system_message_prefixed_final_request, settings=None),
            NotImplementedError,
            _SYSTEM_MESSAGE_NOT_IMPLEMENTED_MESSAGE,
            id="spm-system-message-prefixed-final",
        ),
        pytest.param(
            "tekken",
            partial(build_system_message_prefixed_final_request, settings=None),
            NotImplementedError,
            _SYSTEM_MESSAGE_NOT_IMPLEMENTED_MESSAGE,
            id="tekken-system-message-prefixed-final",
        ),
        pytest.param(
            "spm",
            partial(build_system_message_tools_multiturn_request, settings=None),
            NotImplementedError,
            _SYSTEM_MESSAGE_NOT_IMPLEMENTED_MESSAGE,
            id="spm-system-message-tools-multiturn",
        ),
        pytest.param(
            "tekken",
            partial(build_system_message_tools_multiturn_request, settings=None),
            NotImplementedError,
            _SYSTEM_MESSAGE_NOT_IMPLEMENTED_MESSAGE,
            id="tekken-system-message-tools-multiturn",
        ),
        pytest.param(
            "tekken",
            partial(build_audio_user_request, settings=None),
            AssertionError,
            r"^Make sure to define a audio encoder at init$",
            id="tekken-audio-user-without-audio-encoder",
        ),
        pytest.param(
            "spm",
            lambda: InstructRequest[ChatMessage, Tool](
                messages=[
                    UserMessage(
                        content=[ImageURLChunk(image_url=ImageURL(url="https://nonexistent.invalid/image.png"))]
                    )
                ]
            ),
            AssertionError,
            r"^Make sure to define a image encoder at init$",
            id="spm-image-user-without-image-encoder",
        ),
    ],
)
@pytest.mark.parametrize(argnames="media_encoding_policy", argvalues=list(MediaEncodingPolicy))
def test_encode_instruct_rejected(
    request: pytest.FixtureRequest,
    backend: str,
    request_builder: Callable[[], InstructRequest[ChatMessage, Tool]],
    expected_exception: type[Exception],
    expected_message: str | None,
    media_encoding_policy: MediaEncodingPolicy,
) -> None:
    r"""Preserve direct v3 exception types and specified messages across media encoding policies."""
    tokenizer: InstructTokenizer = request.getfixturevalue(argname=f"{backend}_tokenizer")
    instruct_request = request_builder()

    with pytest.raises(expected_exception=expected_exception, match=expected_message):
        tokenizer.encode_instruct(request=instruct_request, media_encoding_policy=media_encoding_policy)


def test_encode_instruct_rejects_invalid_media_encoding_policy(spm_tokenizer: InstructTokenizer) -> None:
    r"""Reject invalid `media_encoding_policy` values on `encode_instruct`."""
    instruct_request = InstructRequest[ChatMessage, Tool](messages=[UserMessage(content="a")])
    with pytest.raises(expected_exception=ValueError, match=r"Invalid MediaEncodingPolicy"):
        spm_tokenizer.encode_instruct(
            request=instruct_request,
            media_encoding_policy="invalid",  # type: ignore[arg-type]
        )


@pytest.mark.usefixtures("forbid_media_io")
def test_encode_instruct_image_placeholder_skips_encoder_and_preserves_ordering(
    tekken_mm_tokenizer: InstructTokenizer,
) -> None:
    r"""Emit single `[IMG]` tokens without calling `ImageEncoder`, keeping v3 `force_img_first` ordering."""
    instruct_request = InstructRequest[ChatMessage, Tool](
        messages=[
            UserMessage(
                content=[
                    TextChunk(text="a"),
                    ImageURLChunk(image_url=ImageURL(url="https://nonexistent.invalid/image.png")),
                ]
            ),
            AssistantMessage(content="b"),
            UserMessage(
                content=[
                    ImageURLChunk(image_url=ImageURL(url="file:///nonexistent/first.png")),
                    TextChunk(text="c"),
                    ImageURLChunk(image_url=ImageURL(url="https://nonexistent.invalid/second.png")),
                ]
            ),
        ]
    )

    tokenized = tekken_mm_tokenizer.encode_instruct(
        request=instruct_request,
        media_encoding_policy=MediaEncodingPolicy.PLACEHOLDER,
    )

    assert tokenized.media_encoding_policy == MediaEncodingPolicy.PLACEHOLDER
    assert tokenized.images == []
    assert tokenized.audios == []
    assert decode_keep(tokenizer=tekken_mm_tokenizer, tokenized=tokenized) == (
        "<s>[INST][IMG]a[/INST]b</s>[INST][IMG]c[IMG][/INST]"
    )


@pytest.mark.parametrize(argnames="suffix", argvalues=["ես", "ես test", ".append(x)", "(x, y):", "_helper(x)"])
def test_encode_fim_preserves_tekken_suffix_tokens(tekken_tokenizer: InstructTokenizer, suffix: str) -> None:
    r"""Preserve the exact Tekken suffix IDs even when a different split decodes to the same text."""
    request = FIMRequest(prompt="", suffix=suffix)
    suffix_ids = tekken_tokenizer.tokenizer.encode(s=suffix, bos=False, eos=False)

    assert tekken_tokenizer.encode_fim(request=request).tokens == [1, 16, *suffix_ids, 14]
