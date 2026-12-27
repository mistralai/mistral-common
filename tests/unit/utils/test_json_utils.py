import json
from typing import Any

import pytest

from mistral_common.utils.json_utils import dumps_json, validate_json_schema_by_draft7


def test_valid_schema_passes() -> None:
    validate_json_schema_by_draft7(value={"type": "object"})


def test_invalid_schema_raises() -> None:
    with pytest.raises(ValueError, match=r"^Schema is not a valid Draft 7 JSON Schema\.$"):
        validate_json_schema_by_draft7(value={"type": 123})


def test_non_dict_schema_raises() -> None:
    with pytest.raises(ValueError, match=r"^Schema is not a valid Draft 7 JSON Schema\.$"):
        validate_json_schema_by_draft7(value="not a dict")  # type: ignore[arg-type]


def test_invalid_schema_error_suppresses_schema_error_cause() -> None:
    with pytest.raises(ValueError, match=r"^Schema is not a valid Draft 7 JSON Schema\.$") as excinfo:
        validate_json_schema_by_draft7(value={"type": 123})

    assert excinfo.value.__cause__ is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param({"text": "nice \ud83d"}, r'{"text": "nice \ud83d"}', id="unpaired-high-surrogate"),
        pytest.param({"text": "nice \ude00"}, r'{"text": "nice \ude00"}', id="unpaired-low-surrogate"),
        pytest.param({"\ud83d": "nice"}, r'{"\ud83d": "nice"}', id="surrogate-in-key"),
        pytest.param([{"text": ["café", "😀", "\ud83d"]}], '[{"text": ["café", "😀", "\\ud83d"]}]', id="nested"),
        pytest.param({"text": "café 😀"}, '{"text": "café 😀"}', id="non-ascii-unescaped"),
        pytest.param({"text": r"literal \ud83d"}, r'{"text": "literal \\ud83d"}', id="literal-escape-text"),
    ],
)
def test_dumps_json_keeps_unpaired_surrogates_escaped(value: Any, expected: str) -> None:
    dumped = dumps_json(value=value)

    assert dumped == expected
    assert dumped.encode(encoding="utf-8")
    assert json.loads(dumped) == value


def test_dumps_json_escapes_surrogate_pair_written_as_code_units() -> None:
    dumped = dumps_json(value={"text": "\ud83d\ude00"})

    assert dumped == r'{"text": "\ud83d\ude00"}'
    assert json.loads(dumped) == {"text": "😀"}
