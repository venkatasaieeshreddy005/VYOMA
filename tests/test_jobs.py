import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

from tests.helpers import test_settings
from vyoma.core.errors import VyomaError
from vyoma.data import synthetic as S
from vyoma.data.provenance import DatasetCatalog, DatasetEntry, sha256_file
from vyoma.jobs import import_job_outputs, run_custom_job, run_training_job, unit_done
from vyoma.registry.store import ModelRegistry


class TestJobs(unittest.TestCase):
    def test_resume_skips_valid_units_and_redoes_corrupt_ones(self):
        out = Path(tempfile.mkdtemp())
        log = []
        s1 = run_training_job(["service_time"], out, log=log.append)
        self.assertEqual(s1["service_time"], "trained")
        self.assertTrue(unit_done(out / "service_time"))
        self.assertEqual(run_training_job(["service_time"], out, log=log.append)["service_time"], "skipped (valid checkpoint)")
        (out / "service_time" / "model.joblib").write_bytes(b"corrupt")  # simulated partial/overwritten artifact
        self.assertFalse(unit_done(out / "service_time"))
        self.assertEqual(run_training_job(["service_time"], out, log=log.append)["service_time"], "trained")
        self.assertTrue(unit_done(out / "service_time"))

    def test_incomplete_unit_without_done_marker_is_retrained(self):
        out = Path(tempfile.mkdtemp())
        run_training_job(["service_time"], out, log=lambda *_: None)
        (out / "service_time" / "DONE.json").unlink()  # runtime died before the marker was written
        self.assertEqual(run_training_job(["service_time"], out, log=lambda *_: None)["service_time"], "trained")

    def test_unknown_task_and_leftover_tmp_dirs(self):
        out = Path(tempfile.mkdtemp())
        with self.assertRaises(VyomaError):
            run_training_job(["nope"], out)
        (out / ".service_time.tmp").mkdir()
        (out / ".service_time.tmp" / "junk").write_text("x")
        run_training_job(["service_time"], out, log=lambda *_: None)
        self.assertFalse((out / ".service_time.tmp").exists())

    def test_import_registers_candidates_only_and_skips_invalid(self):
        out = Path(tempfile.mkdtemp())
        run_training_job(["service_time", "travel_time"], out, log=lambda *_: None)
        (out / "travel_time" / "model.joblib").write_bytes(b"bad")
        reg = ModelRegistry(Path(tempfile.mkdtemp()), b"k" * 32)
        done = import_job_outputs(out, reg)
        self.assertEqual([m["capability_id"] for m in done], ["AI-02"])
        self.assertEqual(done[0]["approval_status"], "CANDIDATE")
        self.assertIsNone(reg.champion_version("service_time"))
        self.assertIsNotNone(reg.load("service_time", "1.1.0"))

    def custom_setup(self, license="CC BY 4.0", checksum=True, verified=True):
        root = Path(tempfile.mkdtemp())
        (root / "raw").mkdir()
        df = S.service_times(n=1500).rename(columns={"service_min": "SRC_SERVICE", "date": "SRC_DATE", "order_id": "SRC_ID", "units": "SRC_UNITS"})
        f = root / "raw" / "d.csv"; df.to_csv(f, index=False)
        cat = DatasetCatalog(root / "cat.yaml")
        cat.add(DatasetEntry("ds1", "stand-in real dataset", "REAL", license=license, sha256=sha256_file(f) if checksum else "", verified=verified, allowed_claims="own geography only"))
        cat.save()
        cfg = {"dataset_id": "ds1", "file": "raw/d.csv", "task_id": "real_service", "capability": "AI-02", "kind": "regression", "target": "service_min", "time_col": "date", "id_col": "order_id",
               "features": ["units", "cod", "gated"], "naive_col": "units", "mapping": {"service_min": "SRC_SERVICE", "date": "SRC_DATE", "order_id": "SRC_ID", "units": "SRC_UNITS", "cod": "cod", "gated": "gated"}}
        (root / "cfg.yaml").write_text(yaml.safe_dump(cfg))
        return root

    def test_custom_job_end_to_end_with_license_gate_and_checksum(self):
        root = self.custom_setup()
        out = root / "out"
        self.assertEqual(run_custom_job(root / "cfg.yaml", root, root / "cat.yaml", out, log=lambda *_: None), "trained")
        rep = json.loads((out / "real_service" / "report.json").read_text())
        self.assertEqual(rep["dataset"]["origin"], "REAL")
        self.assertEqual(rep["evidence_class"], "REAL_OR_PROXY_DATA")
        self.assertTrue(rep["split"]["leakage_audit"]["passed"])
        self.assertEqual(run_custom_job(root / "cfg.yaml", root, root / "cat.yaml", out, log=lambda *_: None), "skipped")
        (root / "raw" / "d.csv").write_text((root / "raw" / "d.csv").read_text() + "\n")  # data changed after cataloguing
        with self.assertRaises(VyomaError) as cm:
            run_custom_job(root / "cfg.yaml", root, root / "cat.yaml", root / "out2", log=lambda *_: None)
        self.assertEqual(cm.exception.code, "INTEGRITY_ERROR")

    def test_custom_job_refuses_unknown_license_missing_keys_and_bad_paths(self):
        root = self.custom_setup(license="UNKNOWN")
        with self.assertRaises(VyomaError) as cm:
            run_custom_job(root / "cfg.yaml", root, root / "cat.yaml", root / "o", log=lambda *_: None)
        self.assertEqual(cm.exception.code, "FORBIDDEN")
        root = self.custom_setup()
        cfg = yaml.safe_load((root / "cfg.yaml").read_text())
        for bad in ({"file": "../../etc/passwd"}, {"mapping": {"service_min": "NOT_A_COLUMN"}}):
            (root / "bad.yaml").write_text(yaml.safe_dump({**cfg, **bad}))
            with self.assertRaises(VyomaError):
                run_custom_job(root / "bad.yaml", root, root / "cat.yaml", root / "o", log=lambda *_: None)
        (root / "bad.yaml").write_text(yaml.safe_dump({k: v for k, v in cfg.items() if k != "target"}))
        with self.assertRaises(VyomaError):
            run_custom_job(root / "bad.yaml", root, root / "cat.yaml", root / "o", log=lambda *_: None)

    def test_template_config_is_valid_yaml_with_placeholders(self):
        t = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "datasets" / "custom_task_template.yaml").read_text())
        self.assertTrue(any("SOURCE_" in v for v in t["mapping"].values()), "template must keep obvious placeholders")


if __name__ == "__main__":
    unittest.main()
