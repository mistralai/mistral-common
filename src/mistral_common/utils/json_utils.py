import json
from typing import Any

import jsonschema
import jsonschema.exceptions


def json_dumps(obj: Any) -> str:
    r"""Serialize JSON with non-ASCII text preserved and lone surrogates escaped.

    Lone surrogates have no UTF-8 encoding. Emitting them as `\uXXXX` escapes
    keeps the result valid JSON that can always be encoded as UTF-8.

    Args:
        obj: The object to serialize.

    Returns:
        The serialized JSON.
    """
    serialized = json.dumps(obj=obj, ensure_ascii=False)
    return serialized.encode("utf-8", errors="backslashreplace").decode("utf-8")


def validate_json_schema_by_draft7(value: dict[str, Any]) -> None:
    r"""Validate that a dict is a valid Draft 7 JSON Schema.

    Callers add their own context to the error message.

    Args:
        value: The candidate JSON schema.

    Raises:
        ValueError: If the value is not a valid Draft 7 JSON Schema.
    """
    try:
        jsonschema.Draft7Validator.check_schema(value)
    except jsonschema.exceptions.SchemaError:
        raise ValueError("Schema is not a valid Draft 7 JSON Schema.") from None
