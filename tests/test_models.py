import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from vyoma.core.audit import AuditStore
from vyoma.core.errors import VyomaError
from vyoma.core.security import Principal
from vyoma.data import synthetic as S
from vyoma.explainability.local import occlusion_explain, permutation_importance
from vyoma.models import metrics as M
from vyoma.models.custom import apply_mapping, build_task
from vyoma.models.tasks import TASKS
from vyoma.models.training import train_anomaly, train_task
from vyoma.monitoring.drift import (ShadowRecorder, compare_champion_challenger, drift_report, performance_drift, psi, retraining_recommendation)
from vyoma.registry.store import ModelRegistry
from vyoma.reporting.cards import model_card
from vyoma.uncertainty.calibration import ProbCalibrator, choose_calibrator
from vyoma.uncertainty.conformal import CQR, SplitConformal
from vyoma.uncertainty.ood import OODDetector

_CACHE: dict = {}


def trained(task):
    """Train once per test run (deterministic seed) and share between tests."""
    if task not in _CACHE:
        raw = {"service_time": lambda: S.service_times(n=3000), "delivery_failure": lambda: S.delivery_outcomes(n=6000), "demand": lambda: S.demand_history(days=330),
               "travel_time": lambda: S.travel_legs(n=3000)}[task]()
        _CACHE[task] = train_task(TASKS[task], raw)
    return _CACHE[task]


class TestTraining(unittest.TestCase):
    def test_regression_report_is_complete_and_leak_free(self):
        b, r = trained("service_time")
        self.assertTrue(r["split"]["leakage_audit"]["passed"])
        self.assertEqual(set(r["split"]["sizes"]), {"train", "valid", "calib", "test"})
        for key in ("baselines", "candidates", "performance_gate", "test", "subgroups", "ablation", "feature_importance_permutation_test", "performance"):
            self.assertIn(key, r)
        self.assertEqual(r["evidence_class"], "SYNTHETIC_CONTROLLED_EXPERIMENT")
        self.assertIn("paired_bootstrap_abs_error_vs_best_baseline", r["test"])
        self.assertEqual(len(r["split"]["manifest"]["partitions"]), 4)
        imp = [x["importance"] for x in r["feature_importance_permutation_test"]]
        self.assertEqual(imp, sorted(imp, reverse=True))

    def test_candidate_beats_baseline_where_signal_exists(self):
        b, r = trained("service_time")
        self.assertTrue(r["performance_gate"]["passed"])
        self.assertLess(r["test"]["headline"]["mae"], r["test"]["best_baseline"]["mae"])
        self.assertTrue(r["test"]["paired_bootstrap_abs_error_vs_best_baseline"]["significant"])
        self.assertEqual(r["feature_importance_permutation_test"][0]["feature"], "units")  # the known strongest driver

    def test_conformal_coverage_close_to_nominal_on_untouched_test(self):
        for task in ("service_time", "travel_time"):
            b, r = trained(task)
            self.assertTrue(0.84 <= r["test"]["intervals"]["empirical_coverage"] <= 0.96, (task, r["test"]["intervals"]))
            self.assertEqual(b.empirical_coverage, r["test"]["intervals"]["empirical_coverage"])

    def test_travel_model_improves_on_routing_baseline(self):
        b, r = trained("travel_time")
        self.assertLess(r["test"]["headline"]["mae"], r["test"]["best_baseline"]["mae"])

    def test_gate_serves_baseline_when_candidate_not_better(self):
        b, r = trained("delivery_failure")
        if not r["performance_gate"]["passed"]:
            self.assertTrue(b.is_baseline)
            self.assertTrue(r["test"]["served_is_baseline"])
        else:
            self.assertFalse(b.is_baseline)

    def test_classification_calibration_and_bands(self):
        b, r = trained("delivery_failure")
        t = r["test"]
        self.assertLess(t["ece_calibrated"], 0.05)
        self.assertLessEqual(t["brier_calibrated"], t["brier_prevalence_baseline"] + 1e-3)
        self.assertGreater(t["pr_auc"], t["prevalence_test"])  # better than random ranking
        raw = S.delivery_outcomes(n=500, seed=99)
        out = b.predict(raw[b.features])
        self.assertTrue(((out["prediction"] >= 0) & (out["prediction"] <= 1)).all())
        self.assertTrue(set(out["risk_band"]) <= {"LOW", "MEDIUM", "HIGH", "INSUFFICIENT_EVIDENCE"})

    def test_demand_features_use_only_past_values(self):
        from vyoma.models.tasks import _demand_prepare
        h = S.demand_history(days=60)
        base = _demand_prepare(h)
        h2 = h.copy()
        last = h2["date"].max()
        h2.loc[h2["date"] == last, "parcels"] = 10_000  # change ONLY the final day's target
        pert = _demand_prepare(h2)
        key = lambda d: d[d["date"] < pd.Timestamp(last)].reset_index(drop=True)  # noqa: E731
        pd.testing.assert_frame_equal(key(base)[["lag1", "lag7", "lag14", "roll7", "roll28"]], key(pert)[["lag1", "lag7", "lag14", "roll7", "roll28"]])
        d_last = pert[pert["date"] == pd.Timestamp(last)]
        self.assertFalse((d_last["lag1"] == 10_000).any(), "a day's own target must not appear in its own lag features")

    def test_demand_reports_honest_gain_and_interval(self):
        b, r = trained("demand")
        self.assertIn("significant", r["test"]["paired_bootstrap_abs_error_vs_best_baseline"])
        self.assertTrue(0.80 <= r["test"]["intervals"]["empirical_coverage"] <= 0.97)

    def test_training_is_reproducible(self):
        raw = S.service_times(n=1500)
        _, r1 = train_task(TASKS["service_time"], raw)
        _, r2 = train_task(TASKS["service_time"], raw)
        self.assertAlmostEqual(r1["test"]["headline"]["mae"], r2["test"]["headline"]["mae"], places=9)
        self.assertEqual(r1["split"]["manifest"], r2["split"]["manifest"])

    def test_data_gate_edge_cases(self):
        spec = TASKS["delivery_failure"]
        raw = S.delivery_outcomes(n=1000)
        with self.assertRaises(VyomaError) as cm:
            train_task(spec, raw.assign(failed=0))  # one-class target
        self.assertEqual(cm.exception.code, "INVALID_INPUT")
        with self.assertRaises(VyomaError) as cm:
            train_task(spec, raw.assign(cod=np.nan))  # all-null feature
        self.assertEqual(cm.exception.code, "INVALID_SCHEMA")
        with self.assertRaises(VyomaError):
            train_task(spec, raw.drop(columns=["gated"]))  # schema mismatch
        with self.assertRaises(VyomaError):
            train_task(spec, raw.head(50))  # too few rows
        with self.assertRaises(VyomaError):
            train_task(TASKS["service_time"], S.service_times(n=500).assign(service_min=5.0))  # constant target
        with self.assertRaises(VyomaError):
            train_task(spec, raw.assign(failed=[None] * 10 + [0] * 990))  # null labels

    def test_custom_task_builder_blocks_leakage_and_maps_columns(self):
        with self.assertRaises(VyomaError):
            build_task("t", "AI-02", "regression", "y", "date", "id", ["a", "y"])
        spec = build_task("real_service", "AI-02", "regression", "y", "date", "id", ["a"])
        self.assertEqual(spec.primary, "mae")
        df = pd.DataFrame({"src_a": [1], "src_y": [2]})
        self.assertEqual(list(apply_mapping(df, {"a": "src_a", "y": "src_y"}, ["a", "y"]).columns), ["a", "y"])
        with self.assertRaises(VyomaError):
            apply_mapping(df, {"a": "nope"}, ["a"])

    def test_model_card_uses_real_numbers_and_discloses_synthetic(self):
        b, r = trained("service_time")
        card = model_card(b, r)
        self.assertIn("SYNTHETIC", card)
        self.assertIn(f"{r['test']['headline']['mae']:.4f}", card)
        self.assertIn("NOT evidence of real-world accuracy", card)


class TestBundle(unittest.TestCase):
    def test_missing_features_nan_and_ood(self):
        b, _ = trained("service_time")
        row = pd.DataFrame([{"units": 2, "cod": 1, "fragile": 0, "gated": 1, "floor": 3, "agent_code": 4}])
        self.assertEqual(len(b.predict(row)["prediction"]), 1)
        with self.assertRaises(VyomaError) as cm:
            b.predict(row.drop(columns=["floor"]))
        self.assertEqual(cm.exception.code, "INVALID_SCHEMA")
        with self.assertRaises(VyomaError) as cm:
            b.predict(row.assign(floor=np.nan))
        self.assertEqual(cm.exception.code, "INVALID_INPUT")
        weird = row.assign(units=500, floor=900)
        o = b.predict(weird)["ood"][0]
        self.assertTrue(o["ood"] and o["reasons"])

    def test_predictions_are_non_negative_and_intervals_ordered(self):
        b, _ = trained("service_time")
        X = S.service_times(n=300, seed=5)
        X["agent_code"] = X["agent"].astype(int)
        out = b.predict(X[b.features])
        self.assertTrue((out["prediction"] >= 0).all() and (out["lower"] <= out["upper"]).all() and (out["lower"] >= 0).all())


class TestUncertainty(unittest.TestCase):
    def test_split_conformal_coverage(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=8000); y = 2 * x + rng.normal(0, 1 + abs(x))
        c = SplitConformal(0.1).fit(y[:4000], 2 * x[:4000])
        lo, hi = c.interval(2 * x[4000:])
        self.assertAlmostEqual(M.interval_stats(y[4000:], lo, hi)["coverage"], 0.9, delta=0.025)

    def test_cqr_adapts_width_to_heteroscedasticity(self):
        rng = np.random.default_rng(1)
        x = rng.uniform(0, 1, 9000); y = rng.normal(0, 0.2 + 3 * x)
        from scipy.stats import norm
        sd = 0.2 + 3 * x
        lo, hi = norm.ppf(0.05) * sd, norm.ppf(0.95) * sd
        cqr = CQR(0.1).fit(y[:4500], lo[:4500], hi[:4500])
        l2, h2 = cqr.interval(lo[4500:], hi[4500:])
        self.assertAlmostEqual(M.interval_stats(y[4500:], l2, h2)["coverage"], 0.9, delta=0.03)
        self.assertGreater((h2 - l2)[x[4500:] > 0.8].mean(), 3 * (h2 - l2)[x[4500:] < 0.2].mean())

    def test_too_few_calibration_points(self):
        with self.assertRaises(ValueError):
            SplitConformal().fit(np.arange(5), np.arange(5))

    def test_calibration_fixes_overconfident_probabilities(self):
        rng = np.random.default_rng(2)
        true_p = rng.uniform(0.02, 0.4, 20000); y = (rng.random(20000) < true_p).astype(int)
        overconf = np.clip(true_p * 1.8, 0, 1)
        raw_ece = M.ece(y[10000:], overconf[10000:])
        cal = choose_calibrator(overconf[:5000], y[:5000], overconf[5000:10000], y[5000:10000])
        self.assertLess(M.ece(y[10000:], cal.transform(overconf[10000:])), raw_ece / 2)
        self.assertNotEqual(cal.method, "none")
        with self.assertRaises(ValueError):
            ProbCalibrator("magic")

    def test_ood_detector(self):
        rng = np.random.default_rng(3)
        X = pd.DataFrame(rng.normal(size=(3000, 3)), columns=list("abc"))
        d = OODDetector().fit(X)
        self.assertLess(np.mean([r["ood"] for r in d.check(X.sample(500, random_state=1))]), 0.05)
        self.assertTrue(d.check(pd.DataFrame([{"a": 50, "b": 0, "c": 0}]))[0]["ood"])
        self.assertIn("missing values", d.check(pd.DataFrame([{"a": np.nan, "b": 0, "c": 0}]))[0]["reasons"])


class TestMetrics(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(M.mae([1, 2], [2, 4]), 1.5)
        self.assertAlmostEqual(M.rmse([0, 0], [3, 4]), np.sqrt(12.5))
        self.assertAlmostEqual(M.wape([10, 10], [8, 13]), 0.25)
        self.assertAlmostEqual(M.pinball([10], [8], 0.9), 1.8)
        self.assertAlmostEqual(M.pinball([10], [12], 0.9), 0.2)
        self.assertEqual(M.ece([0, 1], [0.0, 1.0]), 0.0)
        self.assertTrue(np.isnan(M.pr_auc([0, 0, 0], [0.1, 0.2, 0.3])))
        self.assertTrue(np.isnan(M.wape([0, 0], [1, 1])))

    def test_paired_bootstrap_detects_real_difference_not_noise(self):
        rng = np.random.default_rng(0)
        a = rng.normal(1.0, 0.3, 2000); same = a + rng.normal(0, 0.01, 2000)
        self.assertFalse(M.paired_bootstrap_diff(a, a.copy())["significant"])
        self.assertTrue(M.paired_bootstrap_diff(a * 0.8, a)["significant"])
        self.assertAlmostEqual(M.paired_bootstrap_diff(same, a)["mean_diff"], 0, delta=0.01)


class TestExplainability(unittest.TestCase):
    def test_occlusion_attributes_to_the_driver(self):
        b, _ = trained("service_time")
        row = pd.DataFrame([{"units": 4, "cod": 0, "fragile": 0, "gated": 0, "floor": 5, "agent_code": 4}])
        top = occlusion_explain(b.predict_fn(), row, b.medians, top=2)
        self.assertEqual(top[0]["feature"], "units")
        self.assertGreater(top[0]["effect"], 0)

    def test_permutation_importance_on_known_function(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"signal": rng.normal(size=500), "noise": rng.normal(size=500)})
        y = 3 * X["signal"].to_numpy()
        imp = permutation_importance(lambda d: 3 * d["signal"].to_numpy(), X, y, M.mae, repeats=3)
        self.assertEqual(imp[0]["feature"], "signal")
        self.assertAlmostEqual(imp[1]["importance"], 0.0)


class TestAnomaly(unittest.TestCase):
    def test_isolation_forest_vs_baseline_on_injected_anomalies(self):
        b, r = train_anomaly(S.agent_days())
        res = r["results"]
        self.assertGreater(res["isolation_forest"]["pr_auc"], 0.6)
        self.assertGreater(res["isolation_forest"]["pr_auc"], res["robust_z_baseline"]["pr_auc"])
        self.assertIn("never evidence of misconduct", " ".join(r["limitations"]))
        self.assertTrue(r["split"]["leakage_audit"]["passed"])


class TestDrift(unittest.TestCase):
    def test_psi_and_report(self):
        rng = np.random.default_rng(0)
        a = rng.normal(0, 1, 5000)
        self.assertLess(psi(a, rng.normal(0, 1, 5000)), 0.05)
        self.assertGreater(psi(a, rng.normal(1.5, 1, 5000)), 0.25)
        ref = pd.DataFrame({"x": a, "y": rng.normal(size=5000)}); cur = pd.DataFrame({"x": rng.normal(1.5, 1, 5000), "y": rng.normal(size=5000)})
        rep = drift_report(ref, cur, ["x", "y"])
        self.assertEqual(rep["status"], "ALERT")
        self.assertEqual(rep["features"]["y"]["status"], "OK")
        self.assertIn("no automatic retrain", rep["recommendation"])
        self.assertFalse(retraining_recommendation(rep, None)["automatic_retraining"])
        self.assertEqual(drift_report(ref.head(50), cur, ["x"])["status"], "INSUFFICIENT_DATA")
        self.assertEqual(drift_report(ref, cur.drop(columns=["x"]), ["x"])["status"], "ALERT")

    def test_performance_drift(self):
        self.assertEqual(performance_drift([1, 2, 3], [1, 2, 3], 1.0)["status"], "OK")
        self.assertEqual(performance_drift([0, 0], [3, 3], 1.0)["status"], "ALERT")
        self.assertEqual(performance_drift([0, 0], [1, 1], 1.0)["status"], "OK")

    def test_champion_challenger_gates(self):
        rng = np.random.default_rng(0)
        y = rng.normal(10, 2, 3000)
        champ = y + rng.normal(0, 2, 3000)
        better = y + rng.normal(0, 1, 3000)
        worse = y + rng.normal(0, 3, 3000)
        self.assertTrue(compare_champion_challenger(y, champ, better)["passed"])
        self.assertFalse(compare_champion_challenger(y, champ, worse)["passed"])
        self.assertFalse(compare_champion_challenger(y, champ, champ.copy())["passed"])  # no improvement
        groups = np.where(np.arange(3000) % 2 == 0, "g1", "g2")
        mixed = np.where(groups == "g1", y + rng.normal(0, 0.3, 3000), y + rng.normal(0, 4, 3000))  # better overall? worse on g2
        rep = compare_champion_challenger(y, champ, mixed, groups=groups)
        self.assertTrue(any("subgroup" in x for x in rep["reasons"]))

    def test_shadow_recorder(self):
        d = Path(tempfile.mkdtemp())
        sh = ShadowRecorder(d / "shadow.jsonl")
        rng = np.random.default_rng(1)
        labels = {}
        for i in range(200):
            y = float(rng.normal(10, 2)); labels[f"r{i}"] = y
            sh.record(f"r{i}", y + float(rng.normal(0, 2)), y + float(rng.normal(0, 1)))
        self.assertTrue(sh.evaluate(labels)["passed"])
        self.assertFalse(sh.evaluate({"r0": 1.0})["passed"])


class TestRegistry(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.audit = AuditStore(":memory:")
        self.reg = ModelRegistry(self.root, b"k" * 32, self.audit)
        self.bundle, self.report = trained("service_time")
        self.admin, self.op = Principal("root", "admin"), Principal("op", "operator")

    def register(self):
        return self.reg.register_candidate(self.bundle, self.report, ["synthetic:service_time"], model_card=model_card(self.bundle, self.report))

    def test_manifest_has_all_spec_fields_and_is_signed(self):
        from vyoma.registry.store import MANIFEST_FIELDS
        m = self.register()
        for f in MANIFEST_FIELDS:
            self.assertIn(f, m)
        self.assertEqual(m["approval_status"], "CANDIDATE")
        self.assertEqual(len(m["sha256"]), 64)

    def test_no_auto_promotion_and_rbac(self):
        self.register()
        self.assertIsNone(self.reg.champion_version("service_time"))
        with self.assertRaises(VyomaError) as cm:
            self.reg.promote("service_time", "1.1.0", self.op, True)
        self.assertEqual(cm.exception.code, "FORBIDDEN")
        with self.assertRaises(VyomaError) as cm:
            self.reg.promote("service_time", "1.1.0", self.admin, False)
        self.assertEqual(cm.exception.code, "APPROVAL_REQUIRED")
        self.assertIsNone(self.reg.champion_version("service_time"))

    def test_second_promotion_needs_passing_comparison_then_rollback(self):
        self.register(); self.reg.promote("service_time", "1.1.0", self.admin, True)
        self.register()
        with self.assertRaises(VyomaError) as cm:
            self.reg.promote("service_time", "1.2.0", self.admin, True)  # no comparison
        self.assertEqual(cm.exception.code, "CONFLICT")
        with self.assertRaises(VyomaError):
            self.reg.promote("service_time", "1.2.0", self.admin, True, {"passed": False, "reasons": ["worse"]})
        self.assertEqual(self.reg.champion_version("service_time"), "1.1.0")
        self.reg.promote("service_time", "1.2.0", self.admin, True, {"passed": True})
        self.assertEqual(self.reg.rollback("service_time", self.admin, True)["champion"], "1.1.0")
        with self.assertRaises(VyomaError):
            self.reg.rollback("service_time", self.admin, True)  # nothing earlier
        actions = [e["action"] for e in self.audit.entries(50)]
        self.assertIn("model.promote", actions); self.assertIn("model.rollback", actions)

    def test_tampered_artifact_and_manifest_rejected(self):
        self.register()
        art = self.root / "service_time" / "1.1.0" / "model.joblib"
        original = art.read_bytes()
        art.write_bytes(original + b"x")
        with self.assertRaises(VyomaError) as cm:
            self.reg.load("service_time", "1.1.0")
        self.assertEqual(cm.exception.code, "INTEGRITY_ERROR")
        art.write_bytes(original)
        self.assertIsNotNone(self.reg.load("service_time", "1.1.0"))
        mf = self.root / "service_time" / "1.1.0" / "manifest.json"
        mf.write_text(mf.read_text().replace('"CANDIDATE"', '"CHAMPION"'))
        with self.assertRaises(VyomaError) as cm:
            self.reg.load("service_time", "1.1.0")
        self.assertEqual(cm.exception.code, "INTEGRITY_ERROR")

    def test_wrong_signing_key_rejects_registry(self):
        self.register()
        other = ModelRegistry(self.root, b"z" * 32)
        with self.assertRaises(VyomaError):
            other.load("service_time", "1.1.0")

    def test_rollback_aborts_if_target_corrupt(self):
        self.register(); self.reg.promote("service_time", "1.1.0", self.admin, True)
        self.register(); self.reg.promote("service_time", "1.2.0", self.admin, True, {"passed": True})
        (self.root / "service_time" / "1.1.0" / "model.joblib").write_bytes(b"junk")
        with self.assertRaises(VyomaError):
            self.reg.rollback("service_time", self.admin, True)
        self.assertEqual(self.reg.champion_version("service_time"), "1.2.0")  # state untouched

    def test_path_injection_and_champion_delete(self):
        self.register()
        for bad in ("../x", "a/b", ".."):
            with self.assertRaises(VyomaError):
                self.reg.load(bad, "1.1.0")
            with self.assertRaises(VyomaError):
                self.reg.load("service_time", bad)
        self.reg.promote("service_time", "1.1.0", self.admin, True)
        with self.assertRaises(VyomaError):
            self.reg.delete_version("service_time", "1.1.0", self.admin, True)
        self.register()
        with self.assertRaises(VyomaError):
            self.reg.delete_version("service_time", "1.2.0", self.op, True)
        self.reg.delete_version("service_time", "1.2.0", self.admin, True)
        self.assertEqual(self.reg.list_models()[0]["versions"], ["1.1.0"])

    def test_non_bundle_artifact_rejected(self):
        import joblib
        from vyoma.data.provenance import sha256_file
        from vyoma.registry.store import _sign
        import json
        self.register()
        d = self.root / "service_time" / "1.1.0"
        joblib.dump({"not": "a bundle"}, d / "model.joblib")
        m = json.loads((d / "manifest.json").read_text()); m["sha256"] = sha256_file(d / "model.joblib"); m["signature"] = _sign(m, b"k" * 32)
        (d / "manifest.json").write_text(json.dumps(m))
        with self.assertRaises(VyomaError):
            self.reg.load("service_time", "1.1.0")


if __name__ == "__main__":
    unittest.main()
