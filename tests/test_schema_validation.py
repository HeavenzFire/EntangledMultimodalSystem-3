"""OPT#20 schema-validation tests. Author: Zachary Dakota Hulse."""
import pytest

from src.utils.errors import SchemaValidationError
from src.utils.schema_validation import validate_schema


def test_valid_nested_object_passes():
    schema = {
        "type": "object", "required": ["name", "items"],
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "items": {"type": "array", "minItems": 1,
                      "items": {"type": "integer", "minimum": 0}},
        },
    }
    assert validate_schema({"name": "ok", "items": [0, 3]}, schema) == []


def test_collects_deterministic_nested_errors():
    schema = {
        "type": "object", "required": ["name"], "additionalProperties": False,
        "properties": {"name": {"type": "string", "minLength": 2}},
    }
    payload = {"name": "x", "extra": True}
    expected = ["$.name: shorter than minLength",
                "$.extra: unexpected property 'extra'"]
    assert validate_schema(payload, schema, raise_on_error=False) == expected
    assert validate_schema(payload, schema, raise_on_error=False) == expected


def test_raise_mode_exposes_machine_readable_errors():
    with pytest.raises(SchemaValidationError) as caught:
        validate_schema({"count": True}, {"type": "object", "properties": {
            "count": {"type": "integer"}}})
    assert caught.value.errors == ("$.count: expected integer, got bool",)


def test_boolean_is_not_integer_or_number():
    assert validate_schema(True, {"type": "integer"}, raise_on_error=False) == [
        "$: expected integer, got bool"]
    assert validate_schema(True, {"type": "number"}, raise_on_error=False) == [
        "$: expected number, got bool"]


def test_enum_const_pattern_and_bounds():
    schema = {"type": "string", "enum": ["abc", "xyz"], "const": "abc",
              "pattern": "^[a-z]+$", "maxLength": 4}
    assert validate_schema("ABC", schema, raise_on_error=False) == [
        "$: value does not match const",
        "$: value is not one of the allowed enum values",
        "$: string does not match pattern"]


def test_unsupported_schema_keyword_fails_closed():
    with pytest.raises(ValueError, match="unsupported schema keyword"):
        validate_schema({}, {"type": "object", "oneOf": []})


def test_malformed_schema_fails_closed():
    with pytest.raises(ValueError, match="required"):
        validate_schema({}, {"type": "object", "required": "name"})
