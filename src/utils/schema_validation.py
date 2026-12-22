"""Small deterministic JSON-Schema subset validator.

Author: Zachary Dakota Hulse
OPT#20: error/schema-validation. Cross-reference OPT#19 embedding-cache: validate
cache key and metadata payloads before cache reads/writes. This module supports a documented,
fail-closed subset instead of silently accepting unsupported schema keywords.
It has no network, filesystem, or telemetry behavior.
"""
from typing import Any, List, Mapping

import re

from src.utils.errors import SchemaValidationError


_SUPPORTED = {
    "type", "enum", "const", "required", "properties", "additionalProperties",
    "items", "minItems", "maxItems", "minLength", "maxLength", "minimum",
    "maximum", "minProperties", "maxProperties", "pattern",
}
_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
}


def _child_path(path: str, key: Any) -> str:
    return "{}[{}]".format(path, key) if isinstance(key, int) else (
        "{}.{}".format(path, key) if path else str(key)
    )


def _bound(schema: Mapping[str, Any], key: str, path: str) -> Any:
    value = schema[key]
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("{} at {} must be a non-negative integer".format(
            key, path or "$"))
    return value


def _validate(value: Any, schema: Mapping[str, Any], path: str,
              errors: List[str]) -> None:
    if not isinstance(schema, Mapping):
        raise ValueError("schema at {!r} must be an object".format(path or "$"))
    unsupported = sorted(set(schema) - _SUPPORTED)
    if unsupported:
        raise ValueError("unsupported schema keyword(s) at {}: {}".format(
            path or "$", ", ".join(unsupported)))

    expected = schema.get("type")
    if expected is not None:
        types = [expected] if isinstance(expected, str) else expected
        if (not isinstance(types, list) or not types
                or any(not isinstance(item, str) or item not in _TYPES
                       for item in types)):
            raise ValueError("invalid 'type' declaration at {}".format(path or "$"))
        if not any(_TYPES[item](value) for item in types):
            errors.append("{}: expected {}, got {}".format(
                path or "$", " or ".join(types), type(value).__name__))
            return

    if "const" in schema and value != schema["const"]:
        errors.append("{}: value does not match const".format(path or "$"))
    if "enum" in schema:
        if not isinstance(schema["enum"], list):
            raise ValueError("'enum' at {} must be an array".format(path or "$"))
        if value not in schema["enum"]:
            errors.append("{}: value is not one of the allowed enum values".format(
                path or "$"))

    if isinstance(value, str):
        if "minLength" in schema and len(value) < _bound(schema, "minLength", path):
            errors.append("{}: shorter than minLength".format(path or "$"))
        if "maxLength" in schema and len(value) > _bound(schema, "maxLength", path):
            errors.append("{}: longer than maxLength".format(path or "$"))
        if "pattern" in schema:
            try:
                matched = re.search(schema["pattern"], value) is not None
            except (TypeError, re.error) as exc:
                raise ValueError("invalid pattern at {}: {}".format(path or "$", exc))
            if not matched:
                errors.append("{}: string does not match pattern".format(path or "$"))

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        for key in ("minimum", "maximum"):
            if key in schema:
                limit = schema[key]
                if not isinstance(limit, (int, float)) or isinstance(limit, bool):
                    raise ValueError("{} at {} must be numeric".format(key, path or "$"))
                failed = value < limit if key == "minimum" else value > limit
                if failed:
                    errors.append("{}: {}".format(
                        path or "$", "below minimum" if key == "minimum"
                        else "above maximum"))

    if isinstance(value, list):
        if "minItems" in schema and len(value) < _bound(schema, "minItems", path):
            errors.append("{}: fewer than minItems".format(path or "$"))
        if "maxItems" in schema and len(value) > _bound(schema, "maxItems", path):
            errors.append("{}: more than maxItems".format(path or "$"))
        if "items" in schema:
            for index, item in enumerate(value):
                _validate(item, schema["items"], _child_path(path, index), errors)

    if isinstance(value, dict):
        if "minProperties" in schema and len(value) < _bound(schema, "minProperties", path):
            errors.append("{}: fewer than minProperties".format(path or "$"))
        if "maxProperties" in schema and len(value) > _bound(schema, "maxProperties", path):
            errors.append("{}: more than maxProperties".format(path or "$"))
        required = schema.get("required", [])
        properties = schema.get("properties", {})
        if not isinstance(required, list) or any(not isinstance(k, str) for k in required):
            raise ValueError("'required' at {} must be an array of strings".format(
                path or "$"))
        if not isinstance(properties, Mapping):
            raise ValueError("'properties' at {} must be an object".format(path or "$"))
        for key in required:
            if key not in value:
                errors.append("{}: missing required property {!r}".format(
                    path or "$", key))
        for key, child_schema in properties.items():
            if key in value:
                _validate(value[key], child_schema, _child_path(path, key), errors)
        additional = schema.get("additionalProperties", True)
        if not isinstance(additional, (bool, Mapping)):
            raise ValueError("'additionalProperties' at {} must be a boolean or object".format(
                path or "$"))
        for key in value:
            if key not in properties and additional is False:
                errors.append("{}: unexpected property {!r}".format(
                    _child_path(path, key), key))
            elif key not in properties and isinstance(additional, Mapping):
                _validate(value[key], additional, _child_path(path, key), errors)


def validate_schema(instance: Any, schema: Mapping[str, Any],
                    *, raise_on_error: bool = True) -> List[str]:
    """Return deterministic path-qualified errors; raise on violations by default.

    Unsupported/malformed schema declarations raise ValueError (fail closed).
    Instance violations accumulate in stable traversal order. The implementation
    supports only the keywords listed in _SUPPORTED; it is not full JSON Schema.
    """
    errors: List[str] = []
    _validate(instance, schema, "", errors)
    if errors and raise_on_error:
        raise SchemaValidationError(errors)
    return errors
