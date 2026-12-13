import json
import tempfile
import unittest
from pathlib import Path

from src.knowledge import Assertion, Entity, KnowledgeAPI, KnowledgeGraph, Provenance


class KnowledgeGraphTests(unittest.TestCase):
    def setUp(self):
        self.graph = KnowledgeGraph()
        self.graph.add_entity(Entity("hf:earth", "Earth", "planet", ("Terra",)))
        self.graph.add_entity(Entity("hf:gaia", "Gaia", "mythic_entity", ("Earth",)))
        self.graph.add_entity(Entity("hf:solar-system", "Solar System", "system"))
        self.graph.add_entity(Entity("hf:milky-way", "Milky Way", "galaxy"))
        self.source_a = Provenance("NASA fact sheet", "https://example.invalid/nasa", method="document")
        self.source_b = Provenance("Archive record", "archive:42", method="document")

    def test_alias_resolution_preserves_ambiguity(self):
        self.assertEqual(self.graph.resolve("Terra").entity_id, "hf:earth")
        result = self.graph.resolve("Earth")
        self.assertEqual(result.status, "ambiguous")
        self.assertEqual(result.candidates, ("hf:earth", "hf:gaia"))

    def test_provenance_and_conflicting_claims_are_retained(self):
        a = self.graph.assert_fact("hf:earth", "located_in", "entity:hf:solar-system",
                                   self.source_a, confidence=0.95)
        b = self.graph.assert_fact("hf:earth", "located_in", "entity:hf:milky-way",
                                   self.source_b, confidence=0.8)
        self.assertEqual(len(self.graph.assertions), 2)
        self.assertEqual(self.graph.contradictions()[0]["kind"], "competing_values")
        self.assertNotEqual(a.id, b.id)

    def test_explicit_polarity_conflict(self):
        self.graph.assert_fact("hf:earth", "has_ring_system", True, self.source_a, polarity=True)
        self.graph.assert_fact("hf:earth", "has_ring_system", True, self.source_b, polarity=False)
        self.assertEqual(self.graph.contradictions()[0]["kind"], "polarity_conflict")

    def test_rejects_orphan_subject_and_bad_confidence(self):
        with self.assertRaises(KeyError):
            self.graph.assert_fact("missing", "related_to", "x", self.source_a)
        with self.assertRaises(ValueError):
            Assertion("x", "hf:earth", "p", "o", self.source_a, confidence=1.1)

    def test_atomic_round_trip(self):
        self.graph.assert_fact("hf:earth", "description", "home planet", self.source_a)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "graph.json"
            self.graph.save(path)
            restored = KnowledgeGraph.load(path)
            self.assertEqual(restored.to_dict(), self.graph.to_dict())

    def test_query_depth_and_api(self):
        self.graph.add_entity(Entity("hf:system", "Solar System", "system"))
        self.graph.assert_fact("hf:earth", "member_of", "entity:hf:system", self.source_a)
        self.assertEqual({e["id"] for e in self.graph.query("hf:earth", depth=0)["entities"]}, {"hf:earth"})
        result = self.graph.query("hf:earth", depth=1)
        self.assertEqual({e["id"] for e in result["entities"]}, {"hf:earth", "hf:system"})
        response = {}
        def start(status, headers):
            response["status"] = status
        body = b"".join(KnowledgeAPI(self.graph)(
            {"REQUEST_METHOD": "GET", "PATH_INFO": "/health", "QUERY_STRING": ""},
            start))
        self.assertEqual(response["status"], "200 OK")
        self.assertEqual(json.loads(body)["assertions"], 1)


if __name__ == "__main__":
    unittest.main()
