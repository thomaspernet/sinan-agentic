"""Validation of the config mappings a YAML catalog declares.

Every catalog validates a declared mapping — an agent's model settings or
optional blocks, a hosted tool's config, a tool entry — against its pydantic
model through :func:`validate_declared`, so a typo fails with the same message
shape wherever it is declared: the owner that declared it and the offending key.
"""

from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

ConfigT = TypeVar("ConfigT", bound=BaseModel)


def validate_declared(model: type[ConfigT], owner: str, raw: Any) -> ConfigT:
    """Validate *raw* as *model*, naming *owner* and the offending key on failure.

    Raises:
        ValueError: When a value is not one the model accepts (``effort: hihg``),
            when *raw* carries a key the model does not define (models declared
            with ``extra="forbid"``), when *raw* is not a mapping, or when a
            cross-field check fails.
    """
    try:
        return model.model_validate(raw)
    except ValidationError as exc:
        error = exc.errors()[0]
        if not error["loc"]:
            raise ValueError(f"{owner} is invalid: {error['msg']}") from exc
        key = ".".join(str(part) for part in error["loc"])
        raise ValueError(
            f"{owner} has an invalid '{key}': {error['msg']} (got {error.get('input')!r})"
        ) from exc
