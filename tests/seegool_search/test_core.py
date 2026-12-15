"""Seegool W01 tests — Zachary Dakota Hulse."""
import unittest
from seegool.search import SearchDocument, parse_query, rank_documents

class SearchCoreTests(unittest.TestCase):
    def setUp(self):
        self.docs = [
            SearchDocument("b", "Sovereign search", "Private local index", "local:b", "local"),
            SearchDocument("a", "Search systems", "Sovereign web crawler and index", "local:a", "local"),
            SearchDocument("c", "Cooking notes", "Bread and soup", "local:c", "local"),
        ]

    def test_casefold_normalization(self):
        self.assertEqual(parse_query("SEARCH").terms, ("search",))

    def test_empty_query(self):
        self.assertEqual(rank_documents(parse_query("  "), self.docs), [])

    def test_irrelevant_documents_excluded(self):
        hits = rank_documents(parse_query("sovereign search"), self.docs)
        self.assertEqual({h.document.document_id for h in hits}, {"a", "b"})

    def test_title_match_weighted(self):
        hits = rank_documents(parse_query("sovereign search"), self.docs)
        scores = {h.document.document_id: h.score for h in hits}
        self.assertGreater(scores["b"], scores["a"])

    def test_ties_are_deterministic(self):
        docs = [SearchDocument("z", "alpha", "", "local:z"), SearchDocument("a", "alpha", "", "local:a")]
        hits = rank_documents(parse_query("alpha"), docs)
        self.assertEqual([h.document.document_id for h in hits], ["a", "z"])

    def test_provenance_is_preserved(self):
        hit = rank_documents(parse_query("sovereign"), self.docs)[0]
        self.assertTrue(hit.document.source_uri.startswith("local:"))
        self.assertIn("sovereign", hit.matched_terms)

if __name__ == "__main__":
    unittest.main()