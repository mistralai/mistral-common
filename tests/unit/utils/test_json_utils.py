from typing import Any
from unittest.mock import patch

import jsonschema
import pytest

from mistral_common.utils.json_utils import validate_json_schema_by_draft7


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


def test_equal_valid_schemas_are_checked_once() -> None:
    schema = {"type": "object", "title": "test_equal_valid_schemas_are_checked_once"}

    with patch.object(
        jsonschema.Draft7Validator, "check_schema", wraps=jsonschema.Draft7Validator.check_schema
    ) as check_schema:
        validate_json_schema_by_draft7(value=schema)
        validate_json_schema_by_draft7(value=schema.copy())

    check_schema.assert_called_once()


def test_invalid_schema_raises_on_every_call() -> None:
    schema = {"type": 123, "title": "test_invalid_schema_raises_on_every_call"}

    for _ in range(2):
        with pytest.raises(ValueError, match=r"^Schema is not a valid Draft 7 JSON Schema\.$"):
            validate_json_schema_by_draft7(value=schema)


def test_schema_modified_after_validation_is_checked_again() -> None:
    schema: dict[str, Any] = {"type": "object", "properties": {"city": {"type": "string"}}}
    validate_json_schema_by_draft7(value=schema)

    schema["properties"]["city"]["type"] = 123

    with pytest.raises(ValueError, match=r"^Schema is not a valid Draft 7 JSON Schema\.$"):
        validate_json_schema_by_draft7(value=schema)


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param({"default": object()}, id="not-serializable"),
        pytest.param({"description": "a" * 100_000}, id="large"),
    ],
)
def test_schema_that_cannot_be_cached_is_validated(extra: dict[str, Any]) -> None:
    validate_json_schema_by_draft7(value={"type": "object", **extra})

    with pytest.raises(ValueError, match=r"^Schema is not a valid Draft 7 JSON Schema\.$"):
        validate_json_schema_by_draft7(value={"type": 123, **extra})
