# Chat templates

`mistral-common` can generate a [Jinja](https://jinja.palletsprojects.com/) chat template for a Mistral tokenizer, such as the `chat_template.jinja` file of a Hugging Face model repository. The template renders OpenAI-format messages to the same prompt text as [MistralTokenizer.encode_chat_completion][mistral_common.tokens.tokenizers.mistral.MistralTokenizer.encode_chat_completion], so libraries that render chat templates, such as Transformers, build the same prompts as `mistral-common`.

## From a tokenizer file

[convert_tokenizer_to_chat_template][mistral_common.integrations.chat_templates.chat_templates.convert_tokenizer_to_chat_template] loads a tokenizer file (`tekken.json` or a SentencePiece `.model.vX` file), detects its version and features (images, audio, thinking, model settings) and returns the matching template:

```python
from huggingface_hub import hf_hub_download

from mistral_common.integrations.chat_templates.chat_templates import convert_tokenizer_to_chat_template

repo_id = "mistralai/Ministral-3-3B-Instruct-2512"
tokenizer_file = hf_hub_download(repo_id=repo_id, filename="tekken.json")

chat_template = convert_tokenizer_to_chat_template(
    tokenizer_file=tokenizer_file, system_prompt="You are a helpful assistant."
)

with open("chat_template.jinja", "w", encoding="utf-8") as f:
    f.write(chat_template)
```

- `system_prompt` is the default system prompt, rendered when the conversation does not start with a system message.
- By default the template reads the BOS and EOS tokens from the `bos_token` and `eos_token` variables. Pass `use_special_token_variables=False` to write them as literals.
- A v11 tokenizer file does not say whether the model thinks with plain `<think>` tags, so plain thinking is enabled for every v11 tokenizer without audio. Pass `plain_thinking_support=False` for a v11 model that does not think.

## Render the template

Render the template with the conversation as `messages` in the OpenAI format, and with `tools`, `bos_token` and `eos_token`. Templates for tokenizers with model settings also read `reasoning_effort` or `response_format`, depending on the settings that the tokenizer configures. For example, with Transformers:

```python
from transformers import PreTrainedTokenizerFast

hf_tokenizer = PreTrainedTokenizerFast.from_pretrained(pretrained_model_name_or_path=repo_id, fix_mistral_regex=True)
hf_tokenizer.apply_chat_template(
    conversation=[{"role": "user", "content": "Hello, how are you?"}], chat_template=chat_template, tokenize=False
)
# '<s>[SYSTEM_PROMPT]You are a helpful assistant.[/SYSTEM_PROMPT][INST]Hello, how are you?[/INST]'
```

For a conversation that `mistral-common` rejects, such as a system message after an assistant message, the template calls `raise_exception` with an error message, here `Unexpected role 'system' after role 'assistant'`. Transformers provides `raise_exception`; with another Jinja engine, define it as a function that raises.

The repository's tests check that Transformers' `apply_chat_template` produces the same tokens as `MistralTokenizer.encode_chat_completion`, and render every template variant with [minijinja](https://github.com/mitsuhiko/minijinja).

## Generation blocks

The template wraps each assistant turn, up to and including its EOS token, in a `{% generation %}` block. Transformers' `apply_chat_template` reads these blocks when you pass `return_assistant_tokens_mask=True`, and returns an `assistant_masks` field that marks the assistant tokens. TRL's `SFTTrainer` uses this mask to train on the assistant tokens only when you set `assistant_only_loss=True` in its `SFTConfig`. The blocks do not change the rendered text.

Jinja engines that do not know the `generation` tag fail to parse the template: plain Jinja2 raises `Encountered unknown tag 'generation'` and minijinja raises `unknown statement generation`. For these engines, generate the template without the blocks:

```python
chat_template = convert_tokenizer_to_chat_template(tokenizer_file=tokenizer_file, use_generation_blocks=False)
```

## Response templates

A chat template renders messages to a prompt. In the other direction, a [response template](https://huggingface.co/docs/transformers/en/chat_response_parsing) tells Transformers how to parse the output of the model to an assistant message with its `content`, `reasoning_content` and `tool_calls`. [convert_tokenizer_to_response_template][mistral_common.integrations.hf_tokenizers.response_template.convert_tokenizer_to_response_template] generates it for a `MistralTokenizer`:

```python
from mistral_common.integrations.hf_tokenizers.response_template import convert_tokenizer_to_response_template
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

tokenizer = MistralTokenizer.from_file(tokenizer_filename=tokenizer_file)
hf_tokenizer.response_template = convert_tokenizer_to_response_template(
    tokenizer=tokenizer, plain_thinking_support=None
)
```

Then `parse_response` parses the output of the model, given as text or as token ids. `prefix` is the prompt that the model received:

```python
def get_weather(city: str) -> str:
    """Get the current weather.

    Args:
        city: The name of the city.
    """


prompt = hf_tokenizer.apply_chat_template(
    conversation=[{"role": "user", "content": "What is the weather in Paris?"}],
    tools=[get_weather],
    chat_template=chat_template,
    tokenize=False,
)
output = 'Let me check.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>'

hf_tokenizer.parse_response(response=output, prefix=prompt)
# {'role': 'assistant', 'content': 'Let me check.', 'tool_calls': [{'type': 'function', 'function': {'name': 'get_weather', 'arguments': {'city': 'Paris'}}}]}
```

- The parts of the message are found with the special tokens, so decode the output with `skip_special_tokens=False` when you pass it as text.
- `plain_thinking_support` has the same meaning as for the chat template: `None` enables plain thinking for every v11 tokenizer without audio, `False` disables it.
- `hf_tokenizer.save_pretrained` saves the response template in `tokenizer_config.json`.

[generate_response_template][mistral_common.integrations.hf_tokenizers.response_template.generate_response_template] builds a response template from the tokenizer version and the [ThinkingMode][mistral_common.integrations.hf_tokenizers.response_template.ThinkingMode] instead of a tokenizer.

## Known limitations

### Tool result JSON parsing in v2 and v3 templates

In `v2` and `v3` tokenizers, `mistral-common` parses tool message `content` as JSON (mapping an empty string to `{}`) before embedding it in `[TOOL_RESULTS]` JSON. Because Jinja templates have no built-in `fromjson` filter, generated `v2` and `v3` templates only parse scalar JSON literals that can be represented safely across Jinja runtimes: empty strings (`""` as `{}`), `true`, `false`, `null`, canonical integers, and canonical finite floats.

The following tool result values stay quoted as strings in generated `v2` and `v3` templates instead of matching `mistral-common`'s JSON parsing:

- JSON objects and arrays (for example, `'{"ok": true}'` or `"[1, 2]"`)
- JSON-quoted strings (for example, `'"hello"'`)
- Non-canonical numbers (for example, `"1e3"`, `"1.50"`, `" 4 "`, `"-0"`, `"NaN"`, `"Infinity"`, `"-Infinity"`)

For exact prompt parity when `v2` or `v3` tool results contain structured JSON, use [MistralTokenizer.encode_chat_completion][mistral_common.tokens.tokenizers.mistral.MistralTokenizer.encode_chat_completion] directly (for example, `--tokenizer-mode mistral` in vLLM). Tokenizer versions `v7` and later embed tool results as raw text without JSON parsing and are not affected.

## Without a tokenizer file

[generate_chat_template][mistral_common.integrations.chat_templates.chat_templates.generate_chat_template] builds a template from the tokenizer version and features instead. Every argument except `use_generation_blocks` is required:

```python
from mistral_common.integrations.chat_templates.chat_templates import generate_chat_template
from mistral_common.tokens.tokenizers.base import TokenizerVersion

chat_template = generate_chat_template(
    spm=False,
    tokenizer_version=TokenizerVersion.v7,
    image_support=True,
    audio_support=False,
    thinking_support=False,
    default_system_prompt=None,
    plain_thinking_support=False,
    use_special_token_variables=True,
    model_settings_fields=None,
    reasoning_effort_values=None,
    reasoning_effort_default=None,
)
```

Combinations that no tokenizer supports raise a `ValueError`, for example `spm=True` with v11 or later. See [TemplateConfig][mistral_common.integrations.chat_templates.template_generator.TemplateConfig] for the rules.

## Command line

The repository's [`scripts/generate_chat_template.py`](https://github.com/mistralai/mistral-common/blob/main/scripts/generate_chat_template.py) writes a template to a file, from a tokenizer file or from flags:

```bash
python scripts/generate_chat_template.py --tokenizer_file tekken.json --default_system_prompt "You are a helpful assistant." --saving_path chat_template.jinja
python scripts/generate_chat_template.py --version v7 --image --saving_path chat_template.jinja
```

`--no_generation_blocks` leaves out the generation blocks, `--no_special_token_variables` writes literal BOS and EOS tokens, and `--plain_thinking` or `--no_plain_thinking` set plain thinking support, overriding the v11 detection with `--tokenizer_file`. Run the script with `--help` for all the options.
