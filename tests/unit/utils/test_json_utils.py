import pytest

from mistral_common.utils.json_utils import validate_json_schema_by_draft7


def test_valid_schema_passes() -> None:
    validate_json_schema_by_draft7(value={"type": "object"})


def test_invalid_schema_raises() -> None:
    with pytest.raises(ValueError, match=r"Schema is not a valid Draft 7 JSON Schema \(failed `anyOf` check\)\."):
        validate_json_schema_by_draft7(value={"type": 123})


def test_non_dict_schema_raises() -> None:
    with pytest.raises(ValueError, match=r"Schema is not a valid Draft 7 JSON Schema \(failed `type` check\)\."):
        validate_json_schema_by_draft7(value="not a dict")  # type: ignore[arg-type]


def test_invalid_schema_error_suppresses_schema_error_cause() -> None:
    with pytest.raises(
        ValueError, match=r"Schema is not a valid Draft 7 JSON Schema \(failed `anyOf` check\)\."
    ) as excinfo:
        validate_json_schema_by_draft7(value={"type": 123})

    assert excinfo.value.__cause__ is None
