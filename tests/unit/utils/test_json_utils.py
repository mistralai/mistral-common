from typing import Any

import pytest

from mistral_common.utils.json_utils import validate_json_schema_by_draft7


def test_valid_schema_passes() -> None:
    validate_json_schema_by_draft7(value={"type": "object"})


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param({"type": "string", "pattern": r"^[\p{L}\p{M}' -]{1,50}$"}, id="unicode-property"),
        pytest.param({"type": "string", "pattern": r"^(?<year>\d{4})-(?<month>\d{2})$"}, id="named-group"),
        pytest.param({"type": "object", "patternProperties": {r"^\p{Lu}": {}}}, id="pattern-properties"),
    ],
)
def test_ecma_262_pattern_passes(schema: dict[str, Any]) -> None:
    validate_json_schema_by_draft7(value=schema)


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
