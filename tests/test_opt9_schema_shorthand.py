import unittest

from heavenzfire_prompt.schema_shorthand import (
    ShorthandError,
    canonical_json,
    decode_schema,
    encode_schema,
)


SAMPLE_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "TaskEnvelope",
    "description": "A task envelope with descriptions retained exactly.",
    "type": "object",
    "properties": {
        "task_id": {"type": "string", "description": "Stable task identifier"},
        "budget": {"type": "integer", "minimum": 0, "default": 4},
        "payload": {
            "oneOf": [
                {"type": "string", "maxLength": 2048},
                {"type": "array", "items": {"type": "object", "additionalProperties": True}},
            ]
        },
        "vendor_extension": {"x-vendor-mode": "opaque", "examples": [{"a": 1}]},
    },
    "required": ["task_id", "payload"],
    "additionalProperties": False,
}


class SchemaShorthandTests(unittest.TestCase):
    def test_round_trip_is_lossless(self):
        self.assertEqual(decode_schema(encode_schema(SAMPLE_SCHEMA)), SAMPLE_SCHEMA)

    def test_wire_representation_is_smaller_for_repetitive_schema(self):
        baseline = canonical_json(SAMPLE_SCHEMA).encode("utf-8")
        compact = encode_schema(SAMPLE_SCHEMA).encode("utf-8")
        self.assertLess(len(compact), len(baseline))

    def test_unknown_keys_and_values_are_preserved(self):
        schema = {"type": "string", "x-private": {"description": "keep me", "z": [1, 2]}}
        self.assertEqual(decode_schema(encode_schema(schema)), schema)

    def test_key_collision_is_rejected(self):
        with self.assertRaises(ShorthandError):
            encode_schema({"type": "string", "$t": "integer"})

    def test_bad_version_and_malformed_envelope_are_rejected(self):
        with self.assertRaises(ShorthandError):
            decode_schema('{"v":2,"schema":{}}')
        with self.assertRaises(ShorthandError):
            decode_schema('{"v":1,"schema":[]}')

    def test_invalid_json_is_rejected(self):
        with self.assertRaises(ShorthandError):
            decode_schema("{not-json}")


if __name__ == "__main__":
    unittest.main()
