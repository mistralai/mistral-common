# Guided generation

`mistral-common` can turn a [ChatCompletionRequest][mistral_common.protocol.instruct.request.ChatCompletionRequest] into a grammar that constrains what the model generates, for example to call a tool with valid arguments or to answer with JSON that follows a schema. The grammar is written in the [Lark syntax of llguidance](https://github.com/guidance-ai/llguidance/blob/main/docs/syntax.md) with the special tokens of the tokenizer, so an inference engine that supports llguidance can apply it.

It requires the `guidance` extra:

```sh
pip install "mistral-common[guidance]"
```

## Get the grammar of a request

[GrammarFactory][mistral_common.guidance.grammar_factory.GrammarFactory] generates the grammars of a tokenizer. It supports the Tekken tokenizers from version `v11`: check a tokenizer with [GrammarFactory.is_supported][mistral_common.guidance.grammar_factory.GrammarFactory.is_supported].

```python
from mistral_common.guidance.grammar_factory import GrammarFactory
from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Function, Tool, ToolChoiceEnum
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

tokenizer = MistralTokenizer.from_hf_hub("mistralai/Mistral-Small-3.2-24B-Instruct-2506")
factory = GrammarFactory(tokenizer=tokenizer)

request = ChatCompletionRequest(
    messages=[UserMessage(content="What's the weather like in Paris?")],
    tools=[
        Tool(
            function=Function(
                name="get_current_weather",
                description="Get the current weather",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"},
                        "format": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location", "format"],
                    "additionalProperties": False,
                },
                strict=True,
            )
        )
    ],
    tool_choice=ToolChoiceEnum.required,
)

grammar = factory.get_grammar_for_chat_request(request=request, template=factory.select_jinja_template())
```

[select_jinja_template][mistral_common.guidance.grammar_factory.GrammarFactory.select_jinja_template] returns the template that fits the tokenizer. [get_grammar_for_chat_request][mistral_common.guidance.grammar_factory.GrammarFactory.get_grammar_for_chat_request] returns `None` when there is nothing to constrain, for a text answer without tools.

## What the grammar allows

`tool_choice` decides between text and tool calls:

| `tool_choice` | Allowed output |
| --- | --- |
| `auto` *(default)* | Text, tool calls, or text followed by tool calls |
| `none` | Text only |
| `required` | Tool calls |
| [NamedToolChoice][mistral_common.protocol.instruct.tool_calls.NamedToolChoice] | Calls of this tool only |

- As soon as one tool sets `strict=True`, the model can only call the tools of the request, and the arguments of the strict tools must follow their `parameters` schema.
- Without any strict tool, the arguments can be any JSON object. The name of the tool is not constrained either, except by a `NamedToolChoice`.
- With `parallel_tool_calls=False`, the model can make only one call.

`response_format` constrains the text of the answer:

| `response_format` | Allowed answer |
| --- | --- |
| `text` *(default)* | Any text |
| `json_object` | Any JSON object or array |
| `json_schema` with `strict=False` *(default)* | Any JSON object or array |
| `json_schema` with `strict=True` | JSON that follows the schema |

With a JSON response format and tools, `auto` lets the model either answer with JSON or call tools, and `none` only allows the JSON answer. The other values of `tool_choice` raise an [InvalidRequestException][mistral_common.exceptions.InvalidRequestException].

With a tokenizer that has the `[THINK]` and `[/THINK]` tokens (version `v13` or later), the model can also think before text or tool calls, and write text before the tool calls that `tool_choice` requires. It can think before a JSON answer from version `v15` only.

## Apply the grammar

Inference engines apply the grammar at each generation step: they mask the tokens that it does not allow, then choose the next token. With `llguidance`, a greedy generation looks like this, where `model` returns the logits of the next token as a numpy array:

```python
import llguidance
import numpy as np

from mistral_common.tokens.tokenizers.base import MediaEncodingPolicy

tokens = tokenizer.encode_chat_completion(request, media_encoding_policy=MediaEncodingPolicy.TOKENIZED).tokens
matcher = llguidance.LLMatcher(factory.llg_tokenizer, grammar)

while not matcher.is_stopped():
    allowed = np.frombuffer(matcher.compute_logit_bias(), dtype=np.uint8) > 0
    next_token = int(np.where(allowed, model(tokens), -np.inf).argmax())
    matcher.consume_token(next_token)
    tokens.append(next_token)
```

## Without a request

[get_lark_for_json_schema][mistral_common.guidance.grammar_factory.GrammarFactory.get_lark_for_json_schema] returns the grammar of a JSON schema alone, and [get_lark_from_jinja][mistral_common.guidance.grammar_factory.GrammarFactory.get_lark_from_jinja] gives access to every option of the templates:

```python
grammar = factory.get_lark_for_json_schema(
    template=factory.select_jinja_template(),
    json_schema={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
)
```
