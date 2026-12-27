import json
import re
from typing import Any

import jsonschema
import jsonschema.exceptions

_SURROGATE = re.compile(r"[\ud800-\udfff]")


def dumps_json(value: Any) -> str:
    r"""Serialize a value to JSON, keeping non-ASCII text unescaped.

    Unpaired surrogates, which valid JSON can carry as escapes such as
    `\ud83d` (for example when a string was cut in the middle of an emoji),
    cannot be encoded as UTF-8, so they stay escaped. All other text is
    written exactly as `json.dumps(..., ensure_ascii=False)` writes it.

    Args:
        value: The value to serialize.

    Returns:
        The JSON string, which can always be encoded as UTF-8.
    """
    dumped = json.dumps(obj=value, ensure_ascii=False)
    return _SURROGATE.sub(repl=lambda match: f"\\u{ord(match.group()):04x}", string=dumped)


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
