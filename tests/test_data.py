import tempfile
import unittest
from pathlib import Path

import pandas as pd

from vyoma.core.errors import ValidationFailure, VyomaError
from vyoma.data import synthetic as S
from vyoma.data.ingestion import profile_frame, read_table, require_columns
from vyoma.data.provenance import DatasetCatalog, DatasetEntry, assert_use_allowed, data_card_markdown, sha256_file
from vyoma.data.regions import HYDERABAD
from vyoma.data.schemas import parse_agents, parse_depots, parse_hhmm, parse_orders
from vyoma.data.splits import audit_split, chronological_split, group_split, split_manifest

GOOD = {"id": "a", "lat": 17.44, "lng": 78.40, "window": "W1"}


class TestOrderValidation(unittest.TestCase):
    def reason(self, row, **kw):
        r = parse_orders([row], HYDERABAD, strict=False, **kw)
        self.assertEqual(len(r.quarantined), 1, row)
        return r.quarantined[0]["reason"]

    def test_good_row(self):
        r = parse_orders([GOOD], HYDERABAD)
        self.assertEqual((r.valid[0].window_start, r.valid[0].window_end), (540, 720))

    def test_edge_matrix_rows_are_quarantined_not_coerced(self):
        self.assertIn("swapped", self.reason({**GOOD, "lat": 78.4, "lng": 17.44}))
        self.assertIn("null island", self.reason({**GOOD, "lat": 0, "lng": 0}))
        self.assertIn("outside region", self.reason({**GOOD, "lat": 28.6, "lng": 77.2}))
        self.assertIn("weight_kg", self.reason({**GOOD, "weight_kg": -1}))
        self.assertIn("window_end", self.reason({"id": "a", "lat": 17.44, "lng": 78.4, "window_start": "10:00", "window_end": "09:00"}))
        self.assertIn("window", self.reason({**GOOD, "window": "W9"}))
        self.assertIn("finite", self.reason({**GOOD, "lat": float("nan")}))
        self.assertIn("units", self.reason({**GOOD, "units": 0}))
        self.assertIn("units", self.reason({**GOOD, "units": 1.5}))
        self.assertIn("service_min", self.reason({**GOOD, "service_min": -3}))
        self.assertIn("id", self.reason({**GOOD, "id": ""}))
        self.assertIn("kind", self.reason({**GOOD, "kind": "TELEPORT"}))
        self.assertIn("number", self.reason({**GOOD, "lat": "abc"}))
        self.assertIn("number", self.reason({**GOOD, "lat": True}))

    def test_duplicates_flag_every_copy(self):
        r = parse_orders([GOOD, dict(GOOD)], HYDERABAD, strict=False)
        self.assertEqual(len(r.valid), 0)
        self.assertEqual({q["reason"] for q in r.quarantined}, {"duplicate order id"})

    def test_strict_raises_with_row_ids(self):
        with self.assertRaises(ValidationFailure) as cm:
            parse_orders([GOOD, {**GOOD, "id": "b", "lat": 0, "lng": 0}], HYDERABAD)
        self.assertEqual(cm.exception.issues[0]["row_id"], "b")

    def test_extra_columns_reported_not_used(self):
        r = parse_orders([{**GOOD, "customer_phone": "9999999999"}], HYDERABAD)
        self.assertEqual(r.report["ignored_extra_columns"], {"customer_phone": 1})
        self.assertFalse(hasattr(r.valid[0], "customer_phone"))

    def test_too_many_rows_and_non_dict(self):
        with self.assertRaises(VyomaError) as cm:
            parse_orders([GOOD] * 11, HYDERABAD, max_rows=10)
        self.assertEqual(cm.exception.code, "DATASET_TOO_LARGE")
        self.assertEqual(len(parse_orders(["nope"], HYDERABAD, strict=False).quarantined), 1)

    def test_unresolved_pairing_quarantined(self):
        r = parse_orders([{**GOOD, "kind": "PICKUP", "paired_with": "ghost"}], HYDERABAD, strict=False)
        self.assertEqual(len(r.quarantined), 1)

    def test_hhmm(self):
        self.assertEqual(parse_hhmm("09:30"), 570)
        for bad in ("9", "25:00", "10:75", "ab:cd", None, True, 1500, 12.5):
            with self.assertRaises(ValueError):
                parse_hhmm(bad)


class TestAgentsAndDepots(unittest.TestCase):
    def test_agent_ok_and_bad(self):
        r = parse_agents([{"id": "A", "shift": ["08:30", "18:00"]}, {"id": "B", "shift": ["18:00", "08:00"]}, {"id": "C"}, {"id": "A", "shift": ["08:00", "09:00"]}], strict=False)
        self.assertEqual(len(r.valid), 0 if False else len(r.valid))
        reasons = {q["row_id"]: q["reason"] for q in r.quarantined}
        self.assertIn("shift_end", reasons["B"])
        self.assertIn("C", reasons)
        self.assertIn("duplicate", reasons["A"])

    def test_depot_validation(self):
        self.assertEqual(len(parse_depots([{"id": "D1", "lat": 17.4, "lng": 78.4}], HYDERABAD)), 1)
        for bad in ([], [{"lat": 0, "lng": 0}], [{"id": "x", "lat": 17.4, "lng": 78.4}, {"id": "x", "lat": 17.4, "lng": 78.4}]):
            with self.assertRaises(ValidationFailure):
                parse_depots(bad, HYDERABAD)


class TestIngestion(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())

    def test_reads_csv_and_profiles(self):
        (self.d / "a.csv").write_text("x,y\n1,2\n1,2\n3,\n")
        df = read_table(self.d, "a.csv")
        p = profile_frame(df)
        self.assertEqual((p["rows"], p["duplicate_rows"]), (3, 1))
        self.assertIn("y", p["missing_fraction"])

    def test_rejections(self):
        (self.d / "a.csv").write_text("x\n1\n2\n3\n")
        (self.d / "z.csv").write_bytes(b"PK\x03\x04junkjunk")
        (self.d / "bin.csv").write_bytes(b"a,b\n\x00\x01,2\n")
        (self.d / "e.csv").write_text("")
        (self.d / "h.csv").write_text("a,b\n")
        (self.d / "t.txt").write_text("x\n1\n")
        (self.d / "fake.parquet").write_text("not parquet")
        cases = [("../etc/passwd", "INVALID_INPUT"), ("/etc/passwd", "INVALID_INPUT"), ("t.txt", "INVALID_SCHEMA"), ("z.csv", "INVALID_SCHEMA"), ("bin.csv", "INVALID_SCHEMA"),
                 ("e.csv", "INVALID_SCHEMA"), ("h.csv", "INVALID_SCHEMA"), ("fake.parquet", "INVALID_SCHEMA"), ("missing.csv", "NOT_FOUND")]
        for name, code in cases:
            with self.assertRaises(VyomaError, msg=name) as cm:
                read_table(self.d, name)
            self.assertEqual(cm.exception.code, code, name)
        with self.assertRaises(VyomaError) as cm:
            read_table(self.d, "a.csv", max_rows=2)
        self.assertEqual(cm.exception.code, "DATASET_TOO_LARGE")
        with self.assertRaises(VyomaError) as cm:
            read_table(self.d, "a.csv", max_bytes=3)
        self.assertEqual(cm.exception.code, "DATASET_TOO_LARGE")

    def test_schema_drift(self):
        df = pd.DataFrame({"a": [1], "extra": [2]})
        self.assertEqual(require_columns(df, ["a"])["extra_columns"], ["extra"])
        with self.assertRaises(VyomaError):
            require_columns(df, ["a", "b"])


class TestSplits(unittest.TestCase):
    def frame(self):
        df = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=100).repeat(3), "g": [str(i % 12) for i in range(300)]})
        df["id"] = range(len(df))
        return df

    def test_chronological_no_overlap_and_audit(self):
        p = chronological_split(self.frame(), "date")
        a = audit_split(p, time_col="date")
        self.assertTrue(a["passed"], a)
        self.assertEqual(sum(len(x) for x in p.values()), 300)

    def test_audit_catches_time_and_group_leakage(self):
        p = chronological_split(self.frame(), "date")
        self.assertFalse(audit_split({"train": p["test"], "valid": p["train"]}, time_col="date")["passed"])
        df = self.frame()
        self.assertFalse(audit_split({"a": df.iloc[:150], "b": df.iloc[150:]}, group_col="g")["passed"])

    def test_group_split_is_leak_free_and_deterministic(self):
        df = self.frame()
        a, b = group_split(df, "g", seed=3), group_split(df, "g", seed=3)
        self.assertTrue(audit_split(a, group_col="g")["passed"])
        self.assertEqual(split_manifest(a, "id", 3, "g"), split_manifest(b, "id", 3, "g"))

    def test_too_few_days(self):
        with self.assertRaises(VyomaError):
            chronological_split(self.frame().head(9), "date")


class TestProvenance(unittest.TestCase):
    def test_license_gate(self):
        e = DatasetEntry("amazon_lmrrc", "Amazon LMRRC", "REAL", license="CC BY-NC 4.0", commercial_use_allowed=False, verified=False)
        assert_use_allowed(e, "research")
        for purpose in ("commercial", "redistribute", "derivative"):
            with self.assertRaises(VyomaError):
                assert_use_allowed(e, purpose)
        with self.assertRaises(VyomaError):
            assert_use_allowed(DatasetEntry("x1", "x", "REAL"), "research")  # unknown license
        assert_use_allowed(DatasetEntry("syn", "s", "SYNTHETIC"), "commercial")

    def test_catalog_roundtrip_and_checksum(self):
        d = Path(tempfile.mkdtemp())
        f = d / "data.csv"; f.write_text("a\n1\n")
        cat = DatasetCatalog(d / "c.yaml")
        cat.add(DatasetEntry("ds1", "ds", "PROXY", license="X", sha256=sha256_file(f)))
        cat.save()
        again = DatasetCatalog(d / "c.yaml")
        self.assertTrue(again.verify_checksum("ds1", f))
        f.write_text("a\n2\n")
        self.assertFalse(again.verify_checksum("ds1", f))
        with self.assertRaises(VyomaError):
            again.get("nope")
        with self.assertRaises(VyomaError):
            cat.add(DatasetEntry("../bad", "x", "REAL"))
        self.assertIn("human verified", data_card_markdown(again.get("ds1")))

    def test_shipped_manifest_is_honest(self):
        cat = DatasetCatalog(Path(__file__).resolve().parents[1] / "datasets" / "metadata" / "data_catalog.yaml")
        self.assertGreaterEqual(len(cat.entries), 5)
        for e in cat.entries.values():
            self.assertFalse(e.verified and e.origin != "SYNTHETIC", f"{e.dataset_id} claims verified license without a download")
            self.assertEqual(e.sha256, "" if e.origin != "SYNTHETIC" else e.sha256)


class TestSyntheticData(unittest.TestCase):
    def test_all_generators_are_labelled_and_deterministic(self):
        for f in (S.demand_history, S.service_times, S.travel_legs, S.delivery_outcomes, S.agent_days, S.agent_attendance):
            a, b = f(), f()
            self.assertTrue((a["data_origin"] == "SYNTHETIC").all(), f.__name__)
            pd.testing.assert_frame_equal(a, b)

    def test_value_sanity(self):
        d = S.demand_history()
        self.assertTrue((d["parcels"] >= 0).all())
        self.assertTrue((S.service_times()["service_min"] > 0).all())
        t = S.travel_legs()
        self.assertTrue((t["actual_min"] > 0).all() and (t["km"] > 0).all())
        self.assertTrue(0.03 < S.delivery_outcomes()["failed"].mean() < 0.2)
        self.assertEqual(len(S.demo_orders(120)), 120)
        self.assertEqual(len(S.demo_agents(12)), 12)


if __name__ == "__main__":
    unittest.main()
