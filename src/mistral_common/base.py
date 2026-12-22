from pydantic import BaseModel, ConfigDict


class MistralBase(BaseModel):
    r"""Base class for all Mistral Pydantic models.

    Forbids extra attributes, validates default values, uses enum values, and
    hides input values in validation errors.

    Methods converting from external formats (e.g. `from_openai`) tolerate
    unknown fields by passing `extra="ignore"` to `model_validate`.
    """

    model_config = ConfigDict(
        extra="forbid",
        validate_default=True,
        use_enum_values=True,
        hide_input_in_errors=True,
    )
