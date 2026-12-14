"""Static contract tests for the Windows-first hybrid deployment package.

These tests validate repository policy text/configuration. They do NOT execute Docker,
PowerShell, prove host egress enforcement, or measure application telemetry.
"""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "src" / "deploy"


class HybridDeploymentContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compose = (DEPLOY / "compose.yaml").read_text(encoding="utf-8")
        cls.deploy = (DEPLOY / "deploy-local.ps1").read_text(encoding="utf-8")
        cls.verify = (DEPLOY / "verify.ps1").read_text(encoding="utf-8")
        cls.cloud = (DEPLOY / "configure-cloud.ps1").read_text(encoding="utf-8")
        cls.remove = (DEPLOY / "remove-local.ps1").read_text(encoding="utf-8")
        cls.readme = (DEPLOY / "README.md").read_text(encoding="utf-8")

    def test_core_is_attached_only_to_internal_network(self):
        self.assertIn("internal: true", self.compose)
        self.assertRegex(self.compose, r"networks:\s+- isolated")
        self.assertNotIn("network_mode: host", self.compose)
        self.assertNotIn("privileged: true", self.compose)

    def test_api_is_loopback_only(self):
        self.assertIn('127.0.0.1:${HF_CORE_PORT:-18990}:8080', self.compose)
        self.assertIn("Exactly one isolated network is required", self.verify)
        self.assertIn("127.0.0.1:$Port", self.verify)

    def test_container_hardening_defaults_are_present(self):
        for directive in ("read_only: true", "cap_drop:", "ALL",
                          "no-new-privileges:true", "pids_limit:",
                          "mem_limit:", "cpus:", "tmpfs:"):
            self.assertIn(directive, self.compose)

    def test_telemetry_is_disabled_as_a_contract_not_claimed_proven(self):
        self.assertIn('HF_TELEMETRY_ENABLED: "false"', self.compose)
        self.assertIn("application telemetry is not measured", self.verify)
        self.assertIn("must independently honor it", self.readme)

    def test_cloud_configuration_is_non_activating_and_strict(self):
        self.assertIn("$Endpoint.Scheme -ne 'https'", self.cloud)
        self.assertIn("$Endpoint.Port -ne 443", self.cloud)
        self.assertIn("$normalizedAllowed -notcontains", self.cloud)
        self.assertIn("enabled = $false", self.cloud)
        self.assertIn("No cloud connection or deployment was made", self.cloud)
        self.assertNotIn("Invoke-WebRequest", self.cloud)
        self.assertNotIn("Invoke-RestMethod", self.cloud)

    def test_env_file_inputs_are_constrained_before_writing(self):
        self.assertIn("$imagePattern", self.deploy)
        self.assertIn("$Image -notmatch $imagePattern", self.deploy)
        self.assertRegex(self.deploy, r"DataDirectory -match")
        self.assertLess(self.deploy.index("$Image -notmatch"),
                        self.deploy.index("[System.IO.File]::WriteAllLines"))

    def test_acl_failure_fails_closed(self):
        self.assertIn("Could not harden deployment-state ACL; refusing deployment",
                      self.deploy)
        self.assertNotIn("Write-Warning", self.deploy)

    def test_rollback_preserves_persistent_data(self):
        self.assertIn("compose down --remove-orphans", self.remove)
        self.assertNotIn("down -v", self.remove)
        self.assertIn("Persistent data", self.remove)

    def test_documented_scope_does_not_overclaim_runtime_assurance(self):
        self.assertIn("not application-level telemetry", self.readme)
        self.assertIn("opaque image", self.readme)
        self.assertIn("No cloud connection", self.cloud)


if __name__ == "__main__":
    unittest.main()
