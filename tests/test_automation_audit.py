import unittest

from scripts.automation_audit import audit_workflow


class WorkflowAuditTests(unittest.TestCase):
    def test_read_only_workflow_run_is_allowed(self):
        source = """on:
  workflow_run:
    workflows: [CI]
permissions:
  contents: read
jobs:
  record:
    permissions:
      contents: read
"""
        self.assertEqual(audit_workflow(source), [])

    def test_workflow_run_write_permission_is_rejected(self):
        source = """on:
  workflow_run:
permissions:
  contents: write
"""
        self.assertTrue(any("write permissions" in x for x in audit_workflow(source)))

    def test_workflow_run_checkout_is_rejected(self):
        source = """on:
  workflow_run:
jobs:
  deploy:
    steps:
      - uses: actions/checkout@v4
"""
        self.assertTrue(any("checkout" in x for x in audit_workflow(source)))

    def test_pull_request_target_checkout_is_rejected(self):
        source = """on:
  pull_request_target:
jobs:
  test:
    steps:
      - uses: actions/checkout@v4
"""
        self.assertTrue(any("untrusted code" in x for x in audit_workflow(source)))

    def test_write_all_is_rejected(self):
        self.assertTrue(audit_workflow("permissions:\n  write-all\n"))


if __name__ == "__main__":
    unittest.main()
