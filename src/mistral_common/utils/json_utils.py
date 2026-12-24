import json
from functools import lru_cache
from typing import Any

import jsonschema
import jsonschema.exceptions

# Bound the memory that client-provided schemas can pin in the cache.
_MAX_CACHED_SCHEMAS = 1024
_MAX_CACHED_SCHEMA_CHARS = 64 * 1024


@lru_cache(maxsize=_MAX_CACHED_SCHEMAS)
def _cached_check_schema(schema_json: str) -> None:
    r"""Check a serialized schema against the Draft 7 metaschema.

    Only valid schemas are remembered: `lru_cache` does not cache exceptions.

    Args:
        schema_json: The candidate JSON schema, serialized as JSON.

    Raises:
        jsonschema.exceptions.SchemaError: If the schema is not a valid Draft 7 JSON Schema.
    """
    jsonschema.Draft7Validator.check_schema(json.loads(schema_json))


def validate_json_schema_by_draft7(value: dict[str, Any]) -> None:
    r"""Validate that a dict is a valid Draft 7 JSON Schema.

    Callers add their own context to the error message.

    Args:
        value: The candidate JSON schema.

    Raises:
        ValueError: If the value is not a valid Draft 7 JSON Schema.
    """
    try:
        schema_json = json.dumps(value)
    except (TypeError, ValueError):
        # Not serializable, so there is no key to look it up with.
        schema_json = None

    try:
        # Every turn of a conversation resends the same tools, and checking a schema
        # against the metaschema is much slower than serializing it.
        if schema_json is not None and len(schema_json) <= _MAX_CACHED_SCHEMA_CHARS:
            _cached_check_schema(schema_json)
        else:
            jsonschema.Draft7Validator.check_schema(value)
    except jsonschema.exceptions.SchemaError:
        raise ValueError("Schema is not a valid Draft 7 JSON Schema.") from None
