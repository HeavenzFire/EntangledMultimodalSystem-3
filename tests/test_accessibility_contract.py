import unittest
from tools.accessibility_contract import audit

class AccessibilityContractTests(unittest.TestCase):
    def test_valid_minimal_document_passes(self):
        html='<html lang="en"><head><title>Home</title></head><body><h1>Home</h1><label for="q">Search</label><input id="q"><img src="x.png" alt="Map"><a href="/help">Help</a><button>Save</button></body></html>'
        self.assertEqual(audit(html), [])

    def test_missing_lang_title_h1_alt_and_control_name_fail(self):
        html='<html><body><img src="x"><button></button><input></body></html>'
        errors=audit(html)
        self.assertTrue(any("lang" in e for e in errors))
        self.assertTrue(any("title" in e for e in errors))
        self.assertTrue(any("h1" in e for e in errors))
        self.assertTrue(any("alt" in e for e in errors))
        self.assertTrue(any("button" in e for e in errors))
        self.assertTrue(any("input" in e for e for e in errors))

    def test_duplicate_ids_and_heading_jump_fail(self):
        html='<html lang="en"><head><title>x</title></head><body><h1>x</h1><h3>Skip</h3><div id="a"></div><div id="a"></div></body></html>'
        errors=audit(html)
        self.assertTrue(any("duplicate id" in e for e in errors))
        self.assertTrue(any("jumps" in e for e in errors))

if __name__=="__main__": unittest.main()
