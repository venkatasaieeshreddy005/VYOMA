import re
import unittest
from pathlib import Path

from vyoma.orchestration.capabilities import BY_ID, CAPABILITIES

ROOT = Path(__file__).resolve().parents[1]
STATUSES = {"implemented", "partial", "stub", "broken", "not_present"}


class TestCapabilityRegistry(unittest.TestCase):
    def test_all_25_present_in_order(self):
        self.assertEqual([c.id for c in CAPABILITIES], [f"AI-{i:02d}" for i in range(1, 26)])

    def test_status_vocabulary_and_evidence_references_exist(self):
        for c in CAPABILITIES:
            self.assertIn(c.status, STATUSES, c.id)
            if c.status in ("implemented", "partial"):
                self.assertTrue(c.evidence, f"{c.id} claims {c.status} without evidence")
            for ref in c.evidence:
                path, cls = ref.split("::")
                f = ROOT / path
                self.assertTrue(f.is_file(), f"{c.id}: {path} missing")
                self.assertRegex(f.read_text(), rf"class {cls}\b", f"{c.id}: {cls} not found in {path}")

    def test_ml_capabilities_cannot_be_called_implemented_on_synthetic_data_only(self):
        for c in CAPABILITIES:
            if "ML" in c.kind.split("/") or c.kind == "ML":
                self.assertNotEqual((c.status, c.data_evidence), ("implemented", "SYNTHETIC_ONLY"), f"{c.id} overstates its evidence")

    def test_partial_capabilities_document_the_gap(self):
        for c in CAPABILITIES:
            if c.status != "implemented":
                self.assertTrue(c.gap, f"{c.id} must state what is missing")

    def test_no_stub_is_marked_implemented(self):
        # every 'implemented' capability's evidence tests are real classes with at least one test method
        for c in CAPABILITIES:
            if c.status == "implemented":
                for ref in c.evidence:
                    path, cls = ref.split("::")
                    body = (ROOT / path).read_text()
                    m = re.search(rf"class {cls}\b.*?(?=^class |\Z)", body, re.S | re.M)
                    self.assertIsNotNone(m)
                    self.assertRegex(m.group(0), r"def test_", f"{c.id}: {cls} has no tests")


if __name__ == "__main__":
    unittest.main()
