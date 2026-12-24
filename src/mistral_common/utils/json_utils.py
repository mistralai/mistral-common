from typing import Any

import jsonschema
import jsonschema.exceptions

# `jsonschema` checks `pattern` with Python's `re` by default, which refuses valid ECMA 262 regular expressions.
_NO_FORMAT_CHECKER = jsonschema.FormatChecker(formats=())


def validate_json_schema_by_draft7(value: dict[str, Any]) -> None:
    r"""Validate that a dict is a valid Draft 7 JSON Schema.

    Callers add their own context to the error message.

    Args:
        value: The candidate JSON schema.

    Raises:
        ValueError: If the value is not a valid Draft 7 JSON Schema.
    """
    try:
        jsonschema.Draft7Validator.check_schema(value, format_checker=_NO_FORMAT_CHECKER)
    except jsonschema.exceptions.SchemaError:
        raise ValueError("Schema is not a valid Draft 7 JSON Schema.") from None
