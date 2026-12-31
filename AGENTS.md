# AGENTS.md

## Project overview

Mistral-Common is a preprocessing library for Mistral's Large Language Models (LLMs).
It encodes requests for Instruct, Transcription or Fill-In-The-Middle (FIM) tasks to tokens and optionally processed images or audios.
- Language: Python 3.11 to 3.15
- Package Manager: uv
- Testing: pytest
- Formatting and Linting: Ruff
- Type checker: mypy
- CI: GitHub Actions

## Project Structure

```
mistral-common/
├── src/
│   └── mistral_common/
│       ├── guidance/
│       ├── integrations/
│       ├── protocol/
│       ├── tokens/
│       ├── utils/
│       └── ...
├── scripts/
├── tests/
├── docs/
├── .github/
├── .pre-commit-config.yaml
├── pyproject.toml
└── README.md
```

### Root-level files in src/mistral_common/
- `audio.py`: Mel-scale conversions and mel filter bank utilities
- `base.py`: Base Pydantic model configuration
- `deprecation.py`: Deprecation utilities (`deprecated_import`, `warn_once`) for emitting one-shot warnings on moved or removed symbols
- `exceptions.py`: Custom exception classes for the library
- `image.py`: Image processing utilities including download and serialization
- `imports.py`: Import utilities and dependency checks
- `types.py`: Shared type aliases (`TimeoutType`, `JSONSchemaDict`)

### Protocol
- `src/mistral_common/protocol/`: Protocol handling
  - `instruct/`: Instruct protocol
    - `chunk.py`: Chunks content used by messages
    - `converters.py`: Converter helpers between `ChatCompletionRequest` and `Openai` requests
    - `messages.py`: Instruct messages definition
    - `normalize.py`: Normalizers for `ChatCompletionRequest`
    - `request.py`: Definition of `ChatCompletionRequest`. This is the entry point of user queries for Instruct requests
    - `tool_calls.py`: Tool calling logic
    - `validator.py`: Validators for `ChatCompletionRequest`
  - `fim/`: Fill-in-the-middle protocol
    - `request.py`: Definition of `FIMRequest`. This is the entry point of user queries for FIM requests
  - `transcription/`: Transcription protocol
    - `request.py`: Definition of `TranscriptionRequest`. This is the entry point of user queries for Transcription requests
  - `speech/`: Speech protocol
    - `request.py`: Definition of `SpeechRequest`. This is the entry point of user queries for Speech requests
  - `base.py`: Definition of `BaseCompletionRequest` subclassed by Instruct, FIM, Transcription, and Speech requests
  - `utils.py`: Utility functions

### Tokenization
- `src/mistral_common/tokens/`: Tokenization
  - `tokenizers/`: Tokenizer implementations
    - `audio.py`: Audio processing including `Audio` class and `AudioEncoder`
    - `base.py`: Base Tokenizer implementation
    - `image.py`: Image processing
    - `instruct.py`: Instruct Tokenizer that encodes requests via Tekken tokenizer
    - `mistral.py`: Mistral Tokenizer that normalizes and validates requests to pass them to an instruct tokenizer
    - `model_settings_builder.py`: Builders (`FieldBuilder`, `EnumBuilder`, `ModelSettingsBuilder`) for validating and constructing model settings
    - `sentencepiece.py`: Sentence Piece tokenizer (deprecated)
    - `tekken.py`: Tekken tokenizer used by all recent models
    - `utils.py`: Utility functions for the tokenizers

### Guidance (Grammar)
- `src/mistral_common/guidance/`: Creates Lark grammars for tool calls, JSON schema and reasoning using llguidance
  - `grammar_factory.py`: `GrammarFactory` that builds and renders Lark grammars from Jinja templates
  - `tokenizer.py`: Adapts Tekken tokenizer for llguidance
  - `data/`: Jinja-templated Lark grammar files for base, thinking (special tokens) and thinking (plain text) modes

### Integrations
- `src/mistral_common/integrations/`: Third-party framework integrations
  - `chat_templates/`: Chat template generation for HuggingFace Transformers
    - `chat_templates.py`: Public API for generating chat templates (`generate_chat_template`)
    - `template_generator.py`: Core template generation engine with `TemplateConfig` and `build_chat_template`
  - `hf_tokenizers/`: HuggingFace `response_template` generation for `parse_response`
    - `response_template.py`: `generate_response_template` / `convert_tokenizer_to_response_template` with `ThinkingMode`

### Utilities
- `src/mistral_common/utils/`: Shared utilities
  - `data_url.py`: Base64 data URL prefix stripping (`maybe_strip_base64_data_url_prefix`)
  - `download.py`: Download timeout validation and `MISTRAL_COMMON_DOWNLOAD_TIMEOUT` resolution
  - `file_uri.py`: Local path resolution of `file://` URIs (`file_uri_to_path`)
  - `json_utils.py`: Draft 7 JSON Schema validation (`validate_json_schema_by_draft7`)

### Scripts
- `scripts/generate_chat_template.py`: CLI for generating and saving chat templates
- `scripts/publish_docs.sh`: Builds documentation and pushes `site/` to the `gh-pages` branch
- `scripts/run_downstream_tests.py`: Runs this repository's downstream tests (`tests/integration/downstream/`) and vLLM's and Transformers' own Mistral tests against the latest releases

### Experimental
- `src/mistral_common/experimental/`: Experimental features
  - `utils.py`: Utility functions
  - `tools.py`: Tool calls parser
  - `think.py`: Thinking parser
  - `app/`: FastAPI application
    - `routers.py`: API routers
    - `main.py`: Application entry point
    - `models.py`: Pydantic models

### Data
- `src/mistral_common/data/`: Data files for tokenizers

### Other files and directories
- `tests/`: Test suite
- `docs/`: Documentation
- `.github/workflows/`: CI/CD workflows
- `.pre-commit-config.yaml`: Pre-commit hooks
- `pyproject.toml`: Project configuration

## Code Style Guidelines

### Style
- Respect ruff and mypy rules
- Naming: snake_case for functions/variables, PascalCase for classes
- Use Python functionalities supported by Python 3.11
- Call function arguments explicitly by keyword, not implicitly by position (e.g. `fn(x=1, y=2)`, not `fn(1, 2)`)

### Comments
- Do NOT write comments that paraphrase or restate what the code already says.
- Comments should explain the "why" (intent, rationale, non-obvious constraints), not the "what".

### Imports
- Use absolute imports for modules within the project
- Do NOT use wildcard imports
- Do NOT add import inside `__init__`
- Keep imports at module top-level; do NOT add function-local imports unless required for optional dependencies or circular imports
- Use `mistral_common.imports` helpers (`is_package_installed`, `assert_package_installed`, and the `is_*_installed` / `assert_*_installed` helpers) instead of ad-hoc `try/except ImportError` flags
- Use `TYPE_CHECKING` blocks for type-only imports
- Do NOT use `from __future__ import annotations`
- Keep module boundaries clean and avoid backwards imports across layers (e.g. audio utilities belong in `tokens/tokenizers/audio.py`, not imported from `protocol/instruct/chunk.py`)

### Type Hints (Required)
- Use Python's type hints extensively
- Use modern (Python 3.11+) typing module types
- Do NOT use `typing.cast`: fix the types instead (e.g. return `Self` from alternative constructors)

### Error Handling
- Use custom exceptions from `mistral_common.exceptions`
- Provide meaningful structural, enum, or type diagnostics (e.g. expected vs. actual Python type names, allowed enum/role/chunk values, HTTP status codes, schema validator keywords)
- Never expose sensitive user data in exception messages or chained tracebacks — including message text/chunks, tool names/arguments/JSON schemas/tool-call IDs, image/audio URLs, local file paths, base64 payloads, voice names, or Pydantic `input_value`
- Inherit Pydantic models from `MistralBase` (which sets `hide_input_in_errors=True`)
- Use `raise ... from None` when wrapping exceptions whose messages may contain sensitive user data (such as `requests`, `OSError`, or `jsonschema.exceptions.SchemaError`), and do not attach `request`/`response` objects to re-raised HTTP exceptions
- Prefer raising explicit exceptions over silent catch-and-fallback; do not swallow errors on malformed input or incompatible arguments
- Only catch and fall back when there is a concrete, documented rationale (e.g. a known compatibility boundary), and narrow the caught exception types so unrelated errors are never masked
- Handle enums, message roles, content chunk types, and tokenizer versions exhaustively with explicit branches and an `else: raise ...` or `typing.assert_never(...)` fallback—never rely on implicit `else:` fallthroughs or silent skips.

### FastAPI / Async
- Do NOT declare FastAPI route handlers as `async def` when they perform synchronous blocking I/O (e.g. `requests`) or CPU-bound work (e.g. tokenization/decoding); use plain `def` so FastAPI dispatches them to its worker threadpool instead of blocking the asyncio event loop.

### Docstrings (Required)
- Use Google-style docstrings
- One-liner for simple functions
- Multi-line with Args/Returns for complex ones
- Use `r"""` for raw docstrings
- Document all parameters and return values.
  - Do NOT put types in the docstring for parameters and return values.
  - For the returns sections, only describe the returned value and do not write its name
- Include examples where appropriate that can be tested via `doctest`

### Coverage
- Aim for high, meaningful coverage. Prioritise tests that verify behaviour over hitting a line-count target.
- New and changed code should be covered by tests.
- Avoid coverage-only comments. Prefer restructuring so branches are genuinely reachable and tested (e.g. validate inputs and test the error path) over excluding lines.

### Test quality
- Parametrize input, format, and mode variants with `@pytest.mark.parametrize` instead of copy-pasting near-identical test functions.
- Reuse existing test helpers and fixtures in the file or `tests/utils/` rather than rebuilding setup boilerplate.
- Test public behavior and contracts rather than private helpers or implementation details (for example, do not assert on internal cache parameters or patch private functions when a public boundary works).
- Keep unit tests under `tests/unit/` fast and isolated; put cross-component or tokenizer parity checks (such as `MistralTokenizer` against chat templates or HuggingFace Transformers) under `tests/integration/`.
- Any PR touching `integrations/chat_templates/` or request, tool, or media serialization must add real template-vs-tokenizer parity tests in `tests/integration/chat_templates/transformers/` (comparing `encode_transformers` / `encode_transformers_from_openai` against `encode_mistral_common`), not Jinja-only unit tests.
- Avoid redundant tests that duplicate coverage already provided by sibling tests in the same file.

### Test organization

- Unit tests under `tests/unit/` MUST strictly mirror the `src/mistral_common/` module structure 1:1 (for example, `src/mistral_common/protocol/instruct/validator.py` -> `tests/unit/protocol/instruct/test_validator.py`, and `src/mistral_common/deprecation.py` -> `tests/unit/test_deprecation.py`).
- Do NOT create ad-hoc feature- or topic-specific test files (e.g., `test_<feature>.py`) for code that lives in an existing source module. Add tests to the existing mirrored test file instead.
- If a test file grows too large, convert it into a test package at that same mirrored path (for example, `src/mistral_common/tokens/tokenizers/instruct.py` -> `tests/unit/tokens/tokenizers/instruct/`) rather than creating ad-hoc sibling test files.
- Tests for scripts in `scripts/` live under `tests/unit/scripts/`.
- Integration tests belong under `tests/integration/` and exercise public workflows.
- Shared test helpers (and their unit tests) live under `tests/utils/`, fixtures under `tests/fixtures/`, and test data under `tests/data/`.

## Development Workflow

1. Set up using uv (`pyproject.toml` pins `[tool.uv] required-version = "==0.12.6"`)

```bash
uv sync --frozen --all-extras --group dev --python 3.12
source .venv/bin/activate
uv run pre-commit install
```

2.  Make Changes
- Follow code style guidelines
- Write tests for new functionality
- Update documentation
- When adding dependencies, modify root `pyproject.toml`, then run `uv lock` followed by `uv sync --frozen`
- Backward Compatibility: Don't break existing functionality

3. Run checks

   - Verify the lockfile is up to date:

   ```bash
   uv lock --check
   ```

   - Lint and check formatting:

   ```bash
   uv run ruff check .
   uv run ruff format . --check
   ```

   - Run the type checker:

   ```bash
   uv run mypy .
   ```

   - Run unit tests with coverage:

   ```bash
   uv run pytest --cov=mistral_common tests/ --ignore=tests/integration -n auto --dist loadfile
   ```

   - Run doctests:

   ```bash
   uv run pytest --doctest-modules ./src
   ```

   - Run downstream compatibility tests against the latest released vLLM and
     Transformers. CI runs the same script on PRs labeled
     `run-downstream-tests`. `VLLM_VERSION` and `TRANSFORMERS_VERSION` pin a
     release, as do the `vllm_version` and `transformers_version` inputs of a
     manual CI run; exit code 1 means a test failed and 3 a setup step failed:

   ```bash
   python3 scripts/run_downstream_tests.py                    # all lanes
   python3 scripts/run_downstream_tests.py --only upstream-vllm
   ```

   - Run integration tests when changing chat templates, integrations, or
     tokenizer behavior those templates cover. Install the `test-integrations`
     dependency group first, otherwise the Transformers tests are skipped:

   ```bash
   uv sync --frozen --all-extras --group dev --group test-integrations
   uv run --no-sync python tests/integration/provision_tokenizers.py
   HF_HUB_OFFLINE=1 uv run --no-sync pytest tests/integration/ -n auto --dist loadfile
   ```

### Build documentation locally

The documentation is built with [Zensical](https://zensical.org) (a drop-in successor to MkDocs that reads `mkdocs.yml` natively):

```bash
uv sync --frozen --all-extras --group docs
uv run python docs/gen_api_pages.py  # generate the code reference pages
uv run zensical serve                # live preview at http://localhost:8000
```

Use `uv run zensical build` for a one-shot static build into `site/`.

To publish the docs to GitHub Pages, run `./scripts/publish_docs.sh [ref]` (builds from `origin/main` unless a tag/branch/SHA is given) — it pushes the built `site/` to the `gh-pages` branch, which is the Pages source.

### Commit
- After adding your changes before committing ensure pre-commit is installed or run it manually.
- Use imperative grammar, start with a verb and be concise.

## Additional Resources

- [Pydantic Documentation](https://docs.pydantic.dev/latest/)
- [Ruff Documentation](https://docs.astral.sh/ruff/)
- [Mypy Documentation](https://mypy.readthedocs.io/)
- [Pytest Documentation](https://docs.pytest.org/)
