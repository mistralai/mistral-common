import json

import pytest

from mistral_common.utils.json_utils import json_dumps, validate_json_schema_by_draft7


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param({"text": "nice \ud83d"}, '{"text": "nice \\ud83d"}', id="high-surrogate"),
        pytest.param({"text": "nice \udc00"}, '{"text": "nice \\udc00"}', id="low-surrogate"),
        pytest.param({"\ud83d": "value"}, '{"\\ud83d": "value"}', id="surrogate-key"),
        pytest.param(
            {"city": "München", "note": "東京 😀"},
            '{"city": "München", "note": "東京 😀"}',
            id="non-ascii",
        ),
    ],
)
def test_json_dumps_escapes_lone_surrogates_and_keeps_non_ascii(value: dict[str, str], expected: str) -> None:
    dumped = json_dumps(obj=value)

    assert dumped == expected
    assert dumped.encode("utf-8").decode("utf-8") == dumped
    assert json.loads(dumped) == value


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
