r"""Test data constants for chat template tests."""

import copy
import json
from collections.abc import Iterator
from typing import Any

from mistral_common.protocol.instruct.chunk import (
    ImageChunk,
    TextChunk,
    ThinkChunk,
)
from mistral_common.protocol.instruct.messages import (
    AssistantMessage,
    SystemMessage,
    UserMessage,
)
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Function, Tool
from mistral_common.protocol.instruct.validator import ValidationMode
from mistral_common.tokens.tokenizers.base import TokenizerVersion
from tests.fixtures.audio import get_dummy_audio_chunk, get_dummy_audio_url_chunk
from tests.integration.chat_recipes import (
    build_function_tool,
    build_image_url_chunk,
    build_red_image,
    build_tool_call,
    build_tool_message,
)
from tests.utils.chat_templates.configs import TestConfig
from tests.utils.chat_templates.helpers import build_render_args

_TOOL1_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "location": {
            "type": "string",
            "description": "The city and state, e.g. San Francisco, CA",
            "required": ["location"],
        }
    },
}


def _build_tools() -> list[Tool]:
    r"""Build the shared two-tool definition set with fresh schema data per request."""
    return [
        build_function_tool(name="tool1", description=None, parameters=_TOOL1_PARAMETERS),
        build_function_tool(name="tool2", description=None, parameters={}),
    ]


# -- Request fixtures --

REQUEST_ONE_TURN_TEST = ChatCompletionRequest(
    messages=[
        UserMessage(content="User says hello"),
    ]
)

REQUEST_ONE_TURN_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="User says hello"),
        AssistantMessage(content="Assistant says hi"),
    ]
)

REQUEST_ONE_TURN_WITH_SYSTEM_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="User says hello"),
    ]
)

REQUEST_ONE_TURN_WITH_SYSTEM_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="User says hello"),
        AssistantMessage(content="Assistant says hi"),
    ]
)

REQUEST_MULTI_TURN_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="User says hello"),
        AssistantMessage(content="Assistant says hi"),
        UserMessage(content="User says how are you ?"),
    ]
)

REQUEST_MULTI_TURN_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="User says hello"),
        AssistantMessage(content="Assistant says hi"),
        UserMessage(content="User says how are you ?"),
        AssistantMessage(content="Assistant says hi"),
    ]
)

REQUEST_MULTI_TURN_WITH_SYSTEM_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="User says hello"),
        AssistantMessage(content="Assistant says hi"),
        UserMessage(content="User says how are you ?"),
    ]
)

REQUEST_MULTI_TURN_WITH_SYSTEM_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="User says hello"),
        AssistantMessage(content="Assistant says hi"),
        UserMessage(content="User says how are you ?"),
        AssistantMessage(content="Assistant says hi"),
    ]
)

REQUEST_ASSISTANT_TRAILING_SPACES_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="User says hello"),
        AssistantMessage(content="Assistant says hi  "),
        UserMessage(content="User says how are you ?"),
    ]
)

REQUEST_ASSISTANT_TRAILING_SPACES_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="User says hello"),
        AssistantMessage(content="Assistant says hi  "),
        UserMessage(content="User says how are you ?"),
        AssistantMessage(content="Assistant says fine  "),
    ]
)

REQUEST_MULTI_TURN_WITH_TOOLS_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="User says hello"),
        AssistantMessage(content="Assistant says hi"),
        UserMessage(content="User says how are you ?"),
    ],
    tools=_build_tools(),
)

REQUEST_MULTI_TURN_WITH_TOOLS_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="User says hello"),
        AssistantMessage(content="Assistant says hi"),
        UserMessage(content="User says how are you ?"),
        AssistantMessage(content="Assistant says hi"),
    ],
    tools=_build_tools(),
)

REQUEST_STRICT_TOOLS_TEST = ChatCompletionRequest(
    messages=[UserMessage(content="User says hello")],
    tools=[
        Tool(function=Function(name="tool1", description="Tool 1", parameters={}, strict=True)),
        Tool(function=Function(name="tool2", description="Tool 2", parameters={}, strict=False)),
    ],
)

# Tool definitions as clients send them rather than as `ChatCompletionRequest.to_openai()` writes them:
# `strict` set or null, `description`/`parameters` missing or null, another key order, a missing `type`
# and an extra key (`return`, as written by `transformers.utils.get_json_schema`).
OPENAI_REQUEST_NON_CANONICAL_TOOLS: dict[str, Any] = {
    "messages": [{"role": "user", "content": "User says hello"}],
    "tools": [
        {"type": "function", "function": {"name": "tool1", "description": "Tool 1", "parameters": {}, "strict": True}},
        {"type": "function", "function": {"name": "tool2", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "tool3", "description": "Tool 3"}},
        {"type": "function", "function": {"name": "tool4", "description": None, "parameters": None, "strict": None}},
        {"function": {"parameters": {}, "strict": False, "description": "Tool 5", "name": "tool5"}, "type": "function"},
        {"function": {"name": "tool6", "description": "Tool 6", "parameters": {}}},
        {
            "type": "function",
            "function": {"name": "tool7", "description": "Tool 7", "parameters": {}, "return": {"type": "string"}},
        },
    ],
}

REQUEST_MULTI_TURN_WITH_TOOLS_CALLS_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="User says hello"),
        AssistantMessage(
            content=None,
            tool_calls=[
                build_tool_call(
                    tool_call_id="123456789",
                    name="tool1",
                    arguments={
                        "location": "San Francisco, CA",
                    },
                ),
            ],
        ),
        build_tool_message(content="32", tool_call_id="123456789"),
        AssistantMessage(content="Whether is 32 degrees in San Francisco, CA"),
        UserMessage(content=[TextChunk(text="User says thanks.")]),
    ],
    tools=_build_tools(),
)

REQUEST_MULTI_TURN_WITH_TOOLS_CALLS_TEST_2 = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="User says hello"),
        AssistantMessage(content="Whether is 32 degrees in San Francisco, CA"),
        UserMessage(content=[TextChunk(text="User says thanks.")]),
        AssistantMessage(content=[TextChunk(text="Assistant says you're welcome.")]),
        UserMessage(content="bye"),
        AssistantMessage(
            content=None,
            tool_calls=[
                build_tool_call(
                    tool_call_id="123456789",
                    name="tool1",
                    arguments={
                        "location": "San Francisco, CA",
                    },
                ),
                build_tool_call(tool_call_id="023456789", name="tool2", arguments={}),
            ],
        ),
        build_tool_message(content="32", tool_call_id="123456789"),
    ],
    tools=_build_tools(),
)

REQUEST_MULTI_TURN_WITH_TOOLS_CALLS_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="User says hello"),
        AssistantMessage(
            content=None,
            tool_calls=[
                build_tool_call(
                    tool_call_id="123456789",
                    name="tool1",
                    arguments={
                        "location": "San Francisco, CA",
                    },
                ),
            ],
        ),
        build_tool_message(content="32", tool_call_id="123456789"),
        AssistantMessage(content="Whether is 32 degrees in San Francisco, CA"),
        UserMessage(content=[TextChunk(text="User says thanks.")]),
        AssistantMessage(content=[TextChunk(text="Assistant says you're welcome.")]),
    ],
    tools=_build_tools(),
)

REQUEST_MULTI_TURN_WITH_TOOLS_CALLS_TRAIN_2 = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="User says hello"),
        AssistantMessage(content="Whether is 32 degrees in San Francisco, CA"),
        UserMessage(content=[TextChunk(text="User says thanks.")]),
        AssistantMessage(content=[TextChunk(text="Assistant says you're welcome.")]),
        UserMessage(content="bye"),
        AssistantMessage(
            content=None,
            tool_calls=[
                build_tool_call(
                    tool_call_id="123456789",
                    name="tool1",
                    arguments={
                        "location": "San Francisco, CA",
                    },
                ),
                build_tool_call(tool_call_id="023456789", name="tool2", arguments={}),
            ],
        ),
        build_tool_message(content="32", tool_call_id="123456789"),
        build_tool_message(content="aya", tool_call_id="023456789"),
        AssistantMessage(content="wow 32", tool_calls=[]),
    ],
    tools=_build_tools(),
)

# Parallel tool results sent in a different order than their tool calls.
REQUEST_OUT_OF_ORDER_TOOL_RESULTS_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="What is the temperature in Paris and Rome?"),
        AssistantMessage(
            content=None,
            tool_calls=[
                build_tool_call(tool_call_id="123456789", name="tool1", arguments={"location": "Paris"}),
                build_tool_call(tool_call_id="023456789", name="tool1", arguments={"location": "Rome"}),
            ],
        ),
        build_tool_message(content="25", tool_call_id="023456789"),
        build_tool_message(content="15", tool_call_id="123456789"),
        AssistantMessage(content="It is 15 degrees in Paris and 25 degrees in Rome."),
        UserMessage(content="Thanks!"),
    ],
    tools=_build_tools(),
)

REQUEST_MULTI_TURN_WITH_CONTENT_AND_TOOLS_CALLS_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="User says hello"),
        AssistantMessage(content="Whether is 32 degrees in San Francisco, CA"),
        UserMessage(content=[TextChunk(text="User says thanks.")]),
        AssistantMessage(content=[TextChunk(text="Assistant says you're welcome.")]),
        UserMessage(content="bye"),
        AssistantMessage(
            content="Assistant says hi, let me fetch the weather for you.",
            tool_calls=[
                build_tool_call(
                    tool_call_id="123456789",
                    name="tool1",
                    arguments={
                        "location": "San Francisco, CA",
                    },
                ),
                build_tool_call(tool_call_id="023456789", name="tool2", arguments={}),
            ],
        ),
        build_tool_message(content="32", tool_call_id="123456789"),
    ],
    tools=_build_tools(),
)

REQUEST_MULTI_TURN_WITH_CONTENT_AND_TOOLS_CALLS_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="User says hello"),
        AssistantMessage(content="Whether is 32 degrees in San Francisco, CA"),
        UserMessage(content=[TextChunk(text="User says thanks.")]),
        AssistantMessage(content=[TextChunk(text="Assistant says you're welcome.")]),
        UserMessage(content="bye"),
        AssistantMessage(
            content="Assistant says hi, let me fetch the weather for you.",
            tool_calls=[
                build_tool_call(
                    tool_call_id="123456789",
                    name="tool1",
                    arguments={
                        "location": "San Francisco, CA",
                    },
                ),
                build_tool_call(tool_call_id="023456789", name="tool2", arguments={}),
            ],
        ),
        build_tool_message(content="32", tool_call_id="123456789"),
        build_tool_message(content="aya", tool_call_id="023456789"),
        AssistantMessage(content="wow 32", tool_calls=[]),
    ],
    tools=_build_tools(),
)

REQUEST_TOOL_THEN_USER_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="User says hello"),
        AssistantMessage(
            content=None,
            tool_calls=[
                build_tool_call(
                    tool_call_id="123456789",
                    name="tool1",
                    arguments={
                        "location": "San Francisco, CA",
                    },
                ),
            ],
        ),
        build_tool_message(content="32", tool_call_id="123456789"),
        UserMessage(content="What does that mean?"),
    ],
    tools=_build_tools(),
)

REQUEST_TOOL_THEN_USER_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="User says hello"),
        AssistantMessage(
            content=None,
            tool_calls=[
                build_tool_call(
                    tool_call_id="123456789",
                    name="tool1",
                    arguments={
                        "location": "San Francisco, CA",
                    },
                ),
            ],
        ),
        build_tool_message(content="32", tool_call_id="123456789"),
        UserMessage(content="What does that mean?"),
        AssistantMessage(content="The temperature is 32 degrees in San Francisco."),
    ],
    tools=_build_tools(),
)

REQUEST_ASSISTANT_FIRST_TOOL_CALLS_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        AssistantMessage(
            content=None,
            tool_calls=[
                build_tool_call(tool_call_id="123456789", name="tool1", arguments={"location": "San Francisco, CA"}),
            ],
        ),
        build_tool_message(content="32", tool_call_id="123456789"),
        UserMessage(content="What does that mean?"),
    ],
    tools=_build_tools(),
)

REQUEST_ASSISTANT_FIRST_TOOL_CALLS_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        AssistantMessage(
            content=None,
            tool_calls=[
                build_tool_call(tool_call_id="123456789", name="tool1", arguments={"location": "San Francisco, CA"}),
            ],
        ),
        build_tool_message(content="32", tool_call_id="123456789"),
        UserMessage(content="What does that mean?"),
        AssistantMessage(content="The temperature is 32 degrees in San Francisco."),
    ],
    tools=_build_tools(),
)

REQUEST_TOOL_THEN_USER_FULL_LOOP_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="User says hello"),
        AssistantMessage(
            content=None,
            tool_calls=[
                build_tool_call(
                    tool_call_id="123456789",
                    name="tool1",
                    arguments={
                        "location": "San Francisco, CA",
                    },
                ),
                build_tool_call(tool_call_id="023456789", name="tool2", arguments={}),
            ],
        ),
        build_tool_message(content="32", tool_call_id="123456789"),
        build_tool_message(content="sunny", tool_call_id="023456789"),
        UserMessage(content="Now what about Tokyo?"),
        AssistantMessage(
            content=None,
            tool_calls=[
                build_tool_call(
                    tool_call_id="234567890",
                    name="tool1",
                    arguments={
                        "location": "Tokyo, JP",
                    },
                ),
            ],
        ),
        build_tool_message(content="28", tool_call_id="234567890"),
        AssistantMessage(content="San Francisco is 32 and sunny, Tokyo is 28."),
        UserMessage(content="Thanks!"),
    ],
    tools=_build_tools(),
)

REQUEST_TOOL_THEN_USER_FULL_LOOP_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="User says hello"),
        AssistantMessage(
            content=None,
            tool_calls=[
                build_tool_call(
                    tool_call_id="123456789",
                    name="tool1",
                    arguments={
                        "location": "San Francisco, CA",
                    },
                ),
                build_tool_call(tool_call_id="023456789", name="tool2", arguments={}),
            ],
        ),
        build_tool_message(content="32", tool_call_id="123456789"),
        build_tool_message(content="sunny", tool_call_id="023456789"),
        UserMessage(content="Now what about Tokyo?"),
        AssistantMessage(
            content=None,
            tool_calls=[
                build_tool_call(
                    tool_call_id="234567890",
                    name="tool1",
                    arguments={
                        "location": "Tokyo, JP",
                    },
                ),
            ],
        ),
        build_tool_message(content="28", tool_call_id="234567890"),
        AssistantMessage(content="San Francisco is 32 and sunny, Tokyo is 28."),
    ],
    tools=_build_tools(),
)

REQUEST_TOOL_THEN_USER_WITH_CONTENT_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="User says hello"),
        AssistantMessage(
            content="Let me check the weather for you.",
            tool_calls=[
                build_tool_call(
                    tool_call_id="123456789",
                    name="tool1",
                    arguments={
                        "location": "San Francisco, CA",
                    },
                ),
                build_tool_call(tool_call_id="023456789", name="tool2", arguments={}),
            ],
        ),
        build_tool_message(content="32", tool_call_id="123456789"),
        build_tool_message(content="sunny", tool_call_id="023456789"),
        UserMessage(content="What does that mean?"),
    ],
    tools=_build_tools(),
)

REQUEST_TOOL_THEN_USER_WITH_CONTENT_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="User says hello"),
        AssistantMessage(
            content="Let me check the weather for you.",
            tool_calls=[
                build_tool_call(
                    tool_call_id="123456789",
                    name="tool1",
                    arguments={
                        "location": "San Francisco, CA",
                    },
                ),
                build_tool_call(tool_call_id="023456789", name="tool2", arguments={}),
            ],
        ),
        build_tool_message(content="32", tool_call_id="123456789"),
        build_tool_message(content="sunny", tool_call_id="023456789"),
        UserMessage(content="What does that mean?"),
        AssistantMessage(content="It is 32 degrees and sunny in San Francisco."),
    ],
    tools=_build_tools(),
)

REQUEST_MULTI_TURN_IMAGE_URL_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(
            content=[
                TextChunk(text="User asks what is this image ?"),
                build_image_url_chunk(image=build_red_image()),
                build_image_url_chunk(image=build_red_image()),
            ]
        ),
        AssistantMessage(content="Assistant answers It is a red square."),
        UserMessage(content=[TextChunk(text="User says thanks.")]),
    ]
)

REQUEST_MULTI_TURN_IMAGE_URL_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(
            content=[
                TextChunk(text="User asks what is this image ?"),
                build_image_url_chunk(image=build_red_image()),
                build_image_url_chunk(image=build_red_image()),
            ]
        ),
        AssistantMessage(content="Assistant answers It is a red square."),
        UserMessage(content=[TextChunk(text="User says thanks.")]),
        AssistantMessage(content=[TextChunk(text="Assistant says you're welcome.")]),
    ]
)

REQUEST_MULTI_TURN_IMAGE_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(
            content=[
                TextChunk(text="User asks what is this image ?"),
                ImageChunk(image=build_red_image()),
            ]
        ),
        AssistantMessage(content="Assistant answers It is a red square."),
        UserMessage(content=[TextChunk(text="User says thanks.")]),
    ]
)

REQUEST_MULTI_TURN_IMAGE_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(
            content=[
                TextChunk(text="User asks what is this image ?"),
                ImageChunk(image=build_red_image()),
            ]
        ),
        AssistantMessage(content="Assistant answers It is a red square."),
        UserMessage(content=[TextChunk(text="User says thanks.")]),
        AssistantMessage(content=[TextChunk(text="Assistant says you're welcome.")]),
    ]
)

REQUEST_MULTI_TURN_AUDIO_URL_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(
            content=[
                TextChunk(text="Users asks what is this audio ?"),
                get_dummy_audio_url_chunk(),
                get_dummy_audio_url_chunk(),
            ]
        ),
        AssistantMessage(content="Assistant answers it is a music."),
        UserMessage(content=[TextChunk(text="User says thanks.")]),
    ]
)

REQUEST_MULTI_TURN_AUDIO_URL_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(
            content=[
                TextChunk(text="Users asks what is this audio ?"),
                get_dummy_audio_url_chunk(),
            ]
        ),
        AssistantMessage(content="Assistant answers it is a music."),
        UserMessage(content=[TextChunk(text="User says thanks.")]),
        AssistantMessage(content=[TextChunk(text="Assistant says you're welcome.")]),
    ]
)

REQUEST_MULTI_TURN_AUDIO_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(
            content=[
                TextChunk(text="Users asks what is this audio ?"),
                get_dummy_audio_chunk(),
            ]
        ),
        AssistantMessage(content="Assistant answers it is a music."),
        UserMessage(content=[TextChunk(text="User says thanks.")]),
    ]
)

REQUEST_MULTI_TURN_AUDIO_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(
            content=[
                TextChunk(text="Users asks what is this audio ?"),
                get_dummy_audio_chunk(),
                get_dummy_audio_chunk(),
            ]
        ),
        AssistantMessage(content="Assistant answers it is a music."),
        UserMessage(content=[TextChunk(text="User says thanks.")]),
        AssistantMessage(content=[TextChunk(text="Assistant says you're welcome.")]),
    ]
)

REQUEST_SYSTEM_THEN_AUDIO_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are an audio assistant."),
        UserMessage(
            content=[
                TextChunk(text="Users asks what is this audio ?"),
                get_dummy_audio_chunk(),
            ]
        ),
    ]
)

REQUEST_SYSTEM_THEN_AUDIO_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are an audio assistant."),
        UserMessage(
            content=[
                TextChunk(text="Users asks what is this audio ?"),
                get_dummy_audio_chunk(),
            ]
        ),
        AssistantMessage(content="Assistant answers it is a music."),
    ]
)

REQUEST_MULTI_TURN_IMAGE_AND_THINKING_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(
            content=[
                TextChunk(text="You are a helpful assistant that can think."),
                ThinkChunk(thinking="You need to think here."),
                TextChunk(text="Here you need to answer."),
            ],
        ),
        UserMessage(
            content=[
                TextChunk(text="User asks what is this image ?"),
                build_image_url_chunk(image=build_red_image()),
            ]
        ),
        AssistantMessage(
            content=[
                ThinkChunk(thinking="Assistant thinks it's a red square."),
                TextChunk(text="Assistant says wow I need to think."),
                TextChunk(text="Assistant says it is a red square."),
            ],
            tool_calls=[],
        ),
        UserMessage(content=[TextChunk(text="User says thanks.")]),
    ],
)

REQUEST_MULTI_TURN_THINKING_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(
            content=[
                TextChunk(text="You are a helpful assistant that can think."),
                ThinkChunk(thinking="You need to think here."),
                TextChunk(text="Here you need to answer."),
            ],
        ),
        UserMessage(
            content=[
                TextChunk(text="User asks what is this image ?"),
            ]
        ),
        AssistantMessage(
            content=[
                ThinkChunk(thinking="Assistant thinks it's a red square."),
                TextChunk(text="Assistant says wow I need to think."),
                TextChunk(text="Assistant says it is a red square."),
            ],
            tool_calls=[],
        ),
        UserMessage(content=[TextChunk(text="User says thanks.")]),
        AssistantMessage(content=[TextChunk(text="Assistant says you're welcome.")]),
    ],
)

REQUEST_MULTI_TURN_THINKING_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(
            content=[
                TextChunk(text="You are a helpful assistant that can think."),
                ThinkChunk(thinking="You need to think here."),
                TextChunk(text="Here you need to answer."),
            ],
        ),
        UserMessage(
            content=[
                TextChunk(text="User asks what is this image ?"),
            ]
        ),
        AssistantMessage(
            content=[
                ThinkChunk(thinking="Assistant thinks it's a red square."),
                TextChunk(text="Assistant says wow I need to think."),
                TextChunk(text="Assistant says it is a red square."),
            ],
            tool_calls=[],
        ),
        UserMessage(content=[TextChunk(text="User says thanks.")]),
    ],
)

REQUEST_MULTI_TURN_IMAGE_AND_THINKING_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(
            content=[
                TextChunk(text="You are a helpful assistant that can think."),
                ThinkChunk(thinking="You need to think here."),
                TextChunk(text="Here you need to answer."),
            ],
        ),
        UserMessage(
            content=[
                TextChunk(text="User asks what is this image ?"),
                build_image_url_chunk(image=build_red_image()),
            ]
        ),
        AssistantMessage(
            content=[
                ThinkChunk(thinking="Assistant thinks it's a red square."),
                TextChunk(text="Assistant says wow I need to think."),
                TextChunk(text="Assistant says it is a red square."),
            ],
            tool_calls=[],
        ),
        UserMessage(content=[TextChunk(text="User says thanks.")]),
        AssistantMessage(content=[TextChunk(text="Assistant says you're welcome.")]),
    ],
)


# -- Message aggregation test fixtures --

REQUEST_CONSECUTIVE_USERS_TEST = ChatCompletionRequest(
    messages=[
        UserMessage(content="Hello"),
        UserMessage(content="World"),
    ]
)

REQUEST_SYSTEM_BETWEEN_USERS_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="Hello"),
        SystemMessage(content="Be concise."),
        UserMessage(content="World"),
    ]
)

REQUEST_SYSTEM_ONLY_TEST = ChatCompletionRequest(
    messages=[
        SystemMessage(content="You are a helpful assistant."),
    ]
)

REQUEST_SYSTEM_ONLY_WITH_EMPTY_SYSTEM_TEST = ChatCompletionRequest(
    messages=[
        SystemMessage(content=""),
        SystemMessage(content="You are a helpful assistant."),
    ]
)

REQUEST_ASSISTANT_FIRST_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        AssistantMessage(content="Hi, how can I help?"),
        UserMessage(content="Hello"),
    ]
)

REQUEST_ASSISTANT_FIRST_WITH_SYSTEM_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        AssistantMessage(content="Hi, how can I help?"),
        UserMessage(content="Hello"),
    ]
)

REQUEST_CONSECUTIVE_USERS_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="Hello"),
        UserMessage(content="World"),
        AssistantMessage(content="Hi there"),
    ]
)

REQUEST_CONSECUTIVE_USERS_WITH_SYSTEM_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are helpful."),
        UserMessage(content="Hello"),
        UserMessage(content="World"),
        AssistantMessage(content="Hi there"),
    ]
)

REQUEST_SYSTEM_BETWEEN_USERS_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="Hello"),
        SystemMessage(content="Be concise."),
        UserMessage(content="World"),
        AssistantMessage(content="Hi there"),
    ]
)

REQUEST_ASSISTANT_FIRST_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        AssistantMessage(content="Hi, how can I help?"),
        UserMessage(content="Hello"),
        AssistantMessage(content="Hi there"),
    ]
)

REQUEST_ASSISTANT_FIRST_WITH_SYSTEM_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        AssistantMessage(content="Hi, how can I help?"),
        UserMessage(content="Hello"),
        AssistantMessage(content="Hi there"),
    ]
)

REQUEST_CONSECUTIVE_ASSISTANTS_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="Hello"),
        AssistantMessage(content="Hi"),
        AssistantMessage(content="How can I help?"),
        UserMessage(content="Thanks"),
        AssistantMessage(content="You're welcome"),
    ]
)

REQUEST_MULTIPLE_SYSTEMS_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="System prompt 1."),
        SystemMessage(content="System prompt 2."),
        UserMessage(content="Hello"),
        AssistantMessage(content="Hi"),
    ]
)

REQUEST_CONSECUTIVE_USERS_IMAGE_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="What is this?"),
        UserMessage(
            content=[
                ImageChunk(image=build_red_image()),
                TextChunk(text="Describe it"),
            ]
        ),
        AssistantMessage(content="It's an image."),
    ]
)

# -- Multi-chunk aggregation test fixtures --

REQUEST_CONSECUTIVE_USERS_TEXT_CHUNKS_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="First as string"),
        UserMessage(content=[TextChunk(text="Second as chunk")]),
        UserMessage(content=[TextChunk(text="Third part A"), TextChunk(text="Third part B")]),
        AssistantMessage(content="Response"),
    ]
)

REQUEST_CONSECUTIVE_ASSISTANTS_TEXT_CHUNKS_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="Hello"),
        AssistantMessage(content="First as string"),
        AssistantMessage(content=[TextChunk(text="Second as chunk")]),
        AssistantMessage(content=[TextChunk(text="Third part A"), TextChunk(text="Third part B")]),
        UserMessage(content="Thanks"),
        AssistantMessage(content="Response"),
    ]
)

REQUEST_EMPTY_CONTENT_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="Hello"),
        UserMessage(content=""),
        UserMessage(content="World"),
        AssistantMessage(content="Hi there"),
    ]
)

REQUEST_EMPTY_TEXT_CHUNKS_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content=[TextChunk(text="Hello"), TextChunk(text=""), TextChunk(text="World")]),
        UserMessage(content=[TextChunk(text="")]),
        AssistantMessage(content="Hi there"),
    ]
)

REQUEST_EMPTY_SYSTEM_TEXT_CHUNK_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content=[TextChunk(text="You are helpful."), TextChunk(text=""), TextChunk(text="Be concise.")]),
        UserMessage(content="Hello"),
        AssistantMessage(content="Hi"),
    ]
)

REQUEST_EMPTY_TURN_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content=""),
        UserMessage(content=""),
        AssistantMessage(content="Hi"),
        UserMessage(content="Hello"),
        AssistantMessage(content="Hey"),
    ]
)

REQUEST_EMPTY_SYSTEM_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are helpful."),
        SystemMessage(content=""),
        UserMessage(content="Hello"),
        AssistantMessage(content="Hi"),
    ]
)

REQUEST_EMPTY_ASSISTANT_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="Hello"),
        AssistantMessage(content="Hi"),
        AssistantMessage(content=""),
        AssistantMessage(content="How can I help?"),
        UserMessage(content="Thanks"),
        AssistantMessage(content="You're welcome"),
    ]
)

REQUEST_CONSECUTIVE_USERS_MULTI_IMAGE_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(
            content=[
                TextChunk(text="Describe this"),
                ImageChunk(image=build_red_image()),
                TextChunk(text="What color?"),
            ]
        ),
        UserMessage(
            content=[TextChunk(text="Also this"), ImageChunk(image=build_red_image()), TextChunk(text="What shape?")]
        ),
        AssistantMessage(content="Both are red squares."),
    ]
)

REQUEST_CONSECUTIVE_USERS_AUDIO_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(
            content=[
                TextChunk(text="Listen to this"),
                get_dummy_audio_url_chunk(),
                TextChunk(text="What language?"),
            ]
        ),
        UserMessage(
            content=[
                TextChunk(text="And this"),
                get_dummy_audio_url_chunk(),
                TextChunk(text="Transcribe it"),
            ]
        ),
        AssistantMessage(content="Both are in English."),
    ]
)

REQUEST_CONSECUTIVE_ASSISTANTS_THINK_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="Solve this problem"),
        AssistantMessage(
            content=[
                ThinkChunk(thinking="Let me think..."),
                TextChunk(text="Hmm."),
                TextChunk(text="I need more context."),
            ]
        ),
        AssistantMessage(
            content=[
                ThinkChunk(thinking="Now I understand."),
                TextChunk(text="OK."),
                TextChunk(text="The answer is 42."),
            ]
        ),
        UserMessage(content="Thanks"),
        AssistantMessage(content="You're welcome"),
    ]
)

REQUEST_CONSECUTIVE_ASSISTANTS_TOOL_CALLS_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="You are a helpful assistant."),
        UserMessage(content="What's the weather?"),
        AssistantMessage(content="Let me check."),
        AssistantMessage(
            content="Fetching data.",
            tool_calls=[
                build_tool_call(tool_call_id="123456789", name="tool1", arguments={"location": "Paris"}),
                build_tool_call(tool_call_id="023456789", name="tool1", arguments={"location": "London"}),
            ],
        ),
        build_tool_message(content="22", tool_call_id="123456789"),
        build_tool_message(content="15", tool_call_id="023456789"),
        AssistantMessage(content="Paris: 22, London: 15"),
        UserMessage(content="Thanks"),
        AssistantMessage(content="Welcome"),
    ],
    tools=[
        build_function_tool(
            name="tool1",
            description=None,
            parameters={"type": "object", "properties": {"location": {"type": "string"}}},
        ),
    ],
)

REQUEST_SYSTEM_TEXT_CHUNKS_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content=[TextChunk(text="You are helpful."), TextChunk(text="Be concise.")]),
        UserMessage(content="Hello"),
        AssistantMessage(content="Hi"),
    ]
)

REQUEST_CONSECUTIVE_SYSTEMS_THINK_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content=[TextChunk(text="Rule A"), TextChunk(text="Rule B"), ThinkChunk(thinking="Think 1")]),
        SystemMessage(content=[ThinkChunk(thinking="Think 2"), TextChunk(text="Rule C"), TextChunk(text="Rule D")]),
        UserMessage(content="Hello"),
        AssistantMessage(content="Hi"),
    ]
)

REQUEST_MID_CONV_SYSTEM_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="Hello"),
        SystemMessage(content="New instruction."),
        AssistantMessage(content="Got it"),
    ]
)

REQUEST_MID_CONV_SYSTEM_WITH_CONSECUTIVE_USERS_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(content="Be helpful."),
        UserMessage(content="Hello"),
        UserMessage(content="World"),
        SystemMessage(content="Now be concise."),
        AssistantMessage(content="Got it"),
    ]
)

# -- System messages after an assistant or tool message, read as user messages (v7+) --

REQUEST_SYSTEM_AFTER_TOOL_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="User says hello"),
        AssistantMessage(
            content=None,
            tool_calls=[
                build_tool_call(tool_call_id="123456789", name="tool1", arguments={"location": "San Francisco, CA"}),
            ],
        ),
        build_tool_message(content="32", tool_call_id="123456789"),
        SystemMessage(content="The tool is still running."),
    ],
    tools=_build_tools(),
)

REQUEST_SYSTEM_AFTER_TOOL_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="User says hello"),
        AssistantMessage(
            content=None,
            tool_calls=[
                build_tool_call(tool_call_id="123456789", name="tool1", arguments={"location": "San Francisco, CA"}),
            ],
        ),
        build_tool_message(content="32", tool_call_id="123456789"),
        SystemMessage(content="The tool is still running."),
        AssistantMessage(content="It is 32 degrees."),
    ],
    tools=_build_tools(),
)

REQUEST_SYSTEMS_AFTER_ASSISTANT_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="Hello"),
        AssistantMessage(content="Hi"),
        SystemMessage(content="New instruction."),
        SystemMessage(content="Be concise."),
        UserMessage(content="World"),
    ]
)

REQUEST_SYSTEMS_AFTER_ASSISTANT_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="Hello"),
        AssistantMessage(content="Hi"),
        SystemMessage(content="New instruction."),
        SystemMessage(content="Be concise."),
        UserMessage(content="World"),
        AssistantMessage(content="Got it"),
    ]
)

# Before v13, a system prompt rules out audio; a system message read as a user message is not one.
REQUEST_AUDIO_THEN_SYSTEM_AFTER_ASSISTANT_TEST = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content=[TextChunk(text="Users asks what is this audio ?"), get_dummy_audio_chunk()]),
        AssistantMessage(content="Assistant answers it is a music."),
        SystemMessage(content="Be concise."),
        UserMessage(content="User says thanks."),
    ]
)

# -- Multimodal content in non-user messages (v15+) --

REQUEST_TOOL_IMAGE_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="What is in this image?"),
        AssistantMessage(
            content=None,
            tool_calls=[
                build_tool_call(tool_call_id="tl1mg2345", name="tool1", arguments={"location": "San Francisco, CA"}),
            ],
        ),
        build_tool_message(
            content=[
                TextChunk(text="Here is the result."),
                build_image_url_chunk(image=build_red_image()),
            ],
            tool_call_id="tl1mg2345",
        ),
        AssistantMessage(content="The tool returned an image of a red square."),
    ],
    tools=_build_tools(),
)

REQUEST_TOOL_AUDIO_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        UserMessage(content="What does this sound like?"),
        AssistantMessage(
            content=None,
            tool_calls=[
                build_tool_call(tool_call_id="tl1mg2345", name="tool1", arguments={"location": "San Francisco, CA"}),
            ],
        ),
        build_tool_message(
            content=[
                TextChunk(text="Here is the audio result."),
                get_dummy_audio_chunk(),
            ],
            tool_call_id="tl1mg2345",
        ),
        AssistantMessage(content="The tool returned audio of a sine wave."),
    ],
    tools=_build_tools(),
)

REQUEST_SYSTEM_AUDIO_TRAIN = ChatCompletionRequest(  # type: ignore[type-var]
    messages=[
        SystemMessage(
            content=[
                TextChunk(text="You are an audio assistant."),
                get_dummy_audio_chunk(),
            ],
        ),
        UserMessage(content="What was that sound?"),
        AssistantMessage(content="That was a sine wave tone."),
    ],
)


def get_conversations(
    tokenizer_version: TokenizerVersion,
    validation_mode: ValidationMode,
    image: bool,
    audio: bool,
    think: bool,
) -> list[ChatCompletionRequest]:
    r"""Build a list of test conversations for the given configuration.

    Conversations are selected based on the tokenizer version (controls tool
    call and aggregation scenarios), validation mode (test vs finetuning), and
    modality flags (image, audio, think).

    Args:
        tokenizer_version: Determines which tool/aggregation scenarios are included.
        validation_mode: Test mode selects inference-style requests, finetuning
            mode selects training-style requests with additional aggregation fixtures.
        image: Whether to include image-related conversations.
        audio: Whether to include audio-related conversations.
        think: Whether to include thinking-related conversations.

    Returns:
        Deep-copied list of `ChatCompletionRequest` instances for the given
        configuration.
    """
    conversations: list[ChatCompletionRequest] = (
        [
            REQUEST_ONE_TURN_TEST,
            REQUEST_ONE_TURN_WITH_SYSTEM_TEST,
            REQUEST_MULTI_TURN_TEST,
            REQUEST_MULTI_TURN_WITH_SYSTEM_TEST,
        ]
        if validation_mode == ValidationMode.test
        else [
            REQUEST_ONE_TURN_TRAIN,
            REQUEST_ONE_TURN_WITH_SYSTEM_TRAIN,
            REQUEST_MULTI_TURN_TRAIN,
            REQUEST_MULTI_TURN_WITH_SYSTEM_TRAIN,
        ]
    )
    conversations.append(
        REQUEST_ASSISTANT_TRAILING_SPACES_TEST
        if validation_mode == ValidationMode.test
        else REQUEST_ASSISTANT_TRAILING_SPACES_TRAIN
    )

    if tokenizer_version > TokenizerVersion.v1:
        if validation_mode == ValidationMode.test:
            conversations.extend(
                [
                    REQUEST_MULTI_TURN_WITH_TOOLS_TEST,
                    REQUEST_STRICT_TOOLS_TEST,
                    REQUEST_MULTI_TURN_WITH_TOOLS_CALLS_TEST,
                    REQUEST_MULTI_TURN_WITH_TOOLS_CALLS_TEST_2,
                    REQUEST_TOOL_THEN_USER_TEST,
                    REQUEST_TOOL_THEN_USER_FULL_LOOP_TEST,
                    REQUEST_ASSISTANT_FIRST_TOOL_CALLS_TEST,
                ]
            )
        else:
            conversations.extend(
                [
                    REQUEST_MULTI_TURN_WITH_TOOLS_TRAIN,
                    REQUEST_MULTI_TURN_WITH_TOOLS_CALLS_TRAIN,
                    REQUEST_MULTI_TURN_WITH_TOOLS_CALLS_TRAIN_2,
                    REQUEST_TOOL_THEN_USER_TRAIN,
                    REQUEST_TOOL_THEN_USER_FULL_LOOP_TRAIN,
                    REQUEST_ASSISTANT_FIRST_TOOL_CALLS_TRAIN,
                ]
            )
    # v2 rejects multiple tool results for one assistant turn.
    if tokenizer_version >= TokenizerVersion.v3 and validation_mode == ValidationMode.test:
        conversations.append(REQUEST_OUT_OF_ORDER_TOOL_RESULTS_TEST)
    if tokenizer_version > TokenizerVersion.v7:
        if validation_mode == ValidationMode.test:
            conversations.extend(
                [
                    REQUEST_MULTI_TURN_WITH_CONTENT_AND_TOOLS_CALLS_TEST,
                    REQUEST_TOOL_THEN_USER_WITH_CONTENT_TEST,
                ]
            )
        else:
            conversations.extend(
                [
                    REQUEST_MULTI_TURN_WITH_CONTENT_AND_TOOLS_CALLS_TRAIN,
                    REQUEST_TOOL_THEN_USER_WITH_CONTENT_TRAIN,
                ]
            )

    if image:
        if validation_mode == ValidationMode.test:
            conversations.extend([REQUEST_MULTI_TURN_IMAGE_URL_TEST, REQUEST_MULTI_TURN_IMAGE_TEST])
        else:
            conversations.extend([REQUEST_MULTI_TURN_IMAGE_URL_TRAIN, REQUEST_MULTI_TURN_IMAGE_TRAIN])

    if audio:
        if validation_mode == ValidationMode.test:
            conversations.extend([REQUEST_MULTI_TURN_AUDIO_URL_TEST, REQUEST_MULTI_TURN_AUDIO_TEST])
        else:
            conversations.extend([REQUEST_MULTI_TURN_AUDIO_URL_TRAIN, REQUEST_MULTI_TURN_AUDIO_TRAIN])
        # v13+ accept a system prompt alongside audio
        if tokenizer_version >= TokenizerVersion.v13:
            conversations.append(
                REQUEST_SYSTEM_THEN_AUDIO_TEST
                if validation_mode == ValidationMode.test
                else REQUEST_SYSTEM_THEN_AUDIO_TRAIN
            )

    if think:
        if validation_mode == ValidationMode.test:
            conversations.extend([REQUEST_MULTI_TURN_THINKING_TEST])
        else:
            conversations.extend([REQUEST_MULTI_TURN_THINKING_TRAIN])

    if image and think:
        if validation_mode == ValidationMode.test:
            conversations.extend([REQUEST_MULTI_TURN_IMAGE_AND_THINKING_TEST])
        else:
            conversations.extend([REQUEST_MULTI_TURN_IMAGE_AND_THINKING_TRAIN])

    # Message aggregation test fixtures (finetuning only since last msg must be assistant)
    if validation_mode == ValidationMode.finetuning:
        conversations.extend(
            [
                REQUEST_CONSECUTIVE_USERS_TRAIN,
                REQUEST_CONSECUTIVE_USERS_WITH_SYSTEM_TRAIN,
                REQUEST_SYSTEM_BETWEEN_USERS_TRAIN,
                REQUEST_CONSECUTIVE_ASSISTANTS_TRAIN,
                REQUEST_MULTIPLE_SYSTEMS_TRAIN,
                REQUEST_ASSISTANT_FIRST_TRAIN,
                REQUEST_ASSISTANT_FIRST_WITH_SYSTEM_TRAIN,
            ]
        )
        if tokenizer_version >= TokenizerVersion.v3:
            conversations.extend(
                [
                    REQUEST_CONSECUTIVE_USERS_TEXT_CHUNKS_TRAIN,
                    REQUEST_CONSECUTIVE_ASSISTANTS_TEXT_CHUNKS_TRAIN,
                    REQUEST_SYSTEM_TEXT_CHUNKS_TRAIN,
                ]
            )
        if image:
            conversations.extend(
                [
                    REQUEST_CONSECUTIVE_USERS_IMAGE_TRAIN,
                    REQUEST_CONSECUTIVE_USERS_MULTI_IMAGE_TRAIN,
                ]
            )
        if audio:
            conversations.append(REQUEST_CONSECUTIVE_USERS_AUDIO_TRAIN)
        if think:
            conversations.extend(
                [
                    REQUEST_CONSECUTIVE_ASSISTANTS_THINK_TRAIN,
                    REQUEST_CONSECUTIVE_SYSTEMS_THINK_TRAIN,
                ]
            )
    else:
        conversations.append(REQUEST_CONSECUTIVE_USERS_TEST)
        conversations.append(REQUEST_SYSTEM_BETWEEN_USERS_TEST)
        conversations.append(REQUEST_SYSTEM_ONLY_TEST)
        conversations.extend([REQUEST_ASSISTANT_FIRST_TEST, REQUEST_ASSISTANT_FIRST_WITH_SYSTEM_TEST])
        # v1-v3 skip the empty system message and render the rest as an empty user message
        if tokenizer_version < TokenizerVersion.v7:
            conversations.append(REQUEST_SYSTEM_ONLY_WITH_EMPTY_SYSTEM_TEST)

    # v7+ only: mid-conversation system messages and combined aggregation scenarios
    if tokenizer_version >= TokenizerVersion.v7 and validation_mode == ValidationMode.finetuning:
        conversations.extend(
            [
                REQUEST_MID_CONV_SYSTEM_TRAIN,
                REQUEST_MID_CONV_SYSTEM_WITH_CONSECUTIVE_USERS_TRAIN,
                REQUEST_CONSECUTIVE_ASSISTANTS_TOOL_CALLS_TRAIN,
            ]
        )

    # v7+ only: system messages after an assistant or tool message are read as user messages
    if tokenizer_version >= TokenizerVersion.v7:
        conversations.extend(
            [REQUEST_SYSTEM_AFTER_TOOL_TEST, REQUEST_SYSTEMS_AFTER_ASSISTANT_TEST]
            if validation_mode == ValidationMode.test
            else [REQUEST_SYSTEM_AFTER_TOOL_TRAIN, REQUEST_SYSTEMS_AFTER_ASSISTANT_TRAIN]
        )
        if audio and validation_mode == ValidationMode.test:
            conversations.append(REQUEST_AUDIO_THEN_SYSTEM_AFTER_ASSISTANT_TEST)

    # v15+ only: multimodal content in non-user messages (finetuning only)
    if tokenizer_version >= TokenizerVersion.v15 and validation_mode == ValidationMode.finetuning:
        if image:
            conversations.extend(
                [
                    REQUEST_TOOL_IMAGE_TRAIN,
                ]
            )
        if audio:
            conversations.append(REQUEST_SYSTEM_AUDIO_TRAIN)
            conversations.append(REQUEST_TOOL_AUDIO_TRAIN)

    # Empty content is skipped when same-role messages are merged (finetuning only)
    if validation_mode == ValidationMode.finetuning:
        conversations.extend(
            [REQUEST_EMPTY_CONTENT_TRAIN, REQUEST_EMPTY_SYSTEM_TEXT_CHUNK_TRAIN, REQUEST_EMPTY_TURN_TRAIN]
        )
        if tokenizer_version >= TokenizerVersion.v3:
            conversations.append(REQUEST_EMPTY_TEXT_CHUNKS_TRAIN)
        if tokenizer_version < TokenizerVersion.v7:
            conversations.append(REQUEST_EMPTY_SYSTEM_TRAIN)
        else:
            conversations.append(REQUEST_EMPTY_ASSISTANT_TRAIN)

    conversations = [c.model_copy(deep=True) for c in conversations]

    if think and tokenizer_version >= TokenizerVersion.v15:
        for conv in conversations:
            for message in conv.messages:
                if isinstance(message, SystemMessage) and isinstance(message.content, list):
                    message.content = [
                        TextChunk(text="\n".join([c.text for c in message.content if isinstance(c, TextChunk)]))
                    ]

    return conversations


def get_parity_conversations(config: TestConfig, mode: ValidationMode) -> list[ChatCompletionRequest]:
    r"""Return the conversations a config is parity-tested on in a validation mode.

    v2 rejects the two-result turn in `REQUEST_MULTI_TURN_WITH_TOOLS_CALLS_TRAIN_2`, both when
    encoding and in the generated template, so it is skipped in finetuning mode;
    `TestV2ToolResultParsing.test_parallel_tool_results_rejected` covers the rejection.

    Args:
        config: Test configuration selecting the conversations.
        mode: Validation mode selecting the conversations.

    Returns:
        The conversations to compare.
    """
    conversations = get_conversations(
        tokenizer_version=config.version,
        validation_mode=mode,
        image=config.image,
        audio=config.audio,
        think=config.think,
    )
    if config.version == TokenizerVersion.v2 and mode == ValidationMode.finetuning:
        return [
            conversation
            for conversation in conversations
            if conversation != REQUEST_MULTI_TURN_WITH_TOOLS_CALLS_TRAIN_2
        ]
    return conversations


def iter_render_args(config: TestConfig) -> Iterator[tuple[ValidationMode, int, dict[str, Any]]]:
    r"""Yield render kwargs for every conversation a config is parity-tested on.

    Args:
        config: Test configuration selecting the conversations.

    Yields:
        The validation mode, the conversation index, and the render kwargs.
    """
    for mode in (ValidationMode.finetuning, ValidationMode.test):
        for idx, request in enumerate(get_parity_conversations(config=config, mode=mode)):
            yield mode, idx, build_render_args(request=request)


def parse_tool_call_arguments(render_args: dict[str, Any]) -> dict[str, Any]:
    r"""Copy render kwargs with every tool-call `arguments` JSON string parsed into a dict."""
    dict_render_args = copy.deepcopy(render_args)
    for message in dict_render_args["messages"]:
        for tool_call in message.get("tool_calls") or []:
            tool_call["function"]["arguments"] = json.loads(tool_call["function"]["arguments"] or "{}")
    return dict_render_args
