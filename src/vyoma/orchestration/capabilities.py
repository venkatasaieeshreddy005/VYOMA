"""Capability registry AI-01..AI-25 with evidence-backed status (spec 3.1, 4).

status vocabulary: implemented | partial | stub | broken | not_present.  ``evidence`` names the automated tests that back the
claim; ``tests/test_capability_registry.py`` fails if a referenced test does not exist, so a status cannot silently drift
away from reality. ``data_evidence`` says what data the capability was validated on.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Capability:
    id: str
    name: str
    kind: str
    status: str
    data_evidence: str
    evidence: tuple[str, ...]  # "tests/test_x.py::Class" references
    fallback: str
    gap: str = ""


C = Capability
CAPABILITIES: tuple[Capability, ...] = (
    C("AI-01", "Parcel demand forecasting", "ML", "partial", "SYNTHETIC_ONLY", ("tests/test_models.py::TestTraining",), "none (MODEL_NOT_AVAILABLE)", "no real-data training run yet; Colab notebook 04 is provided"),
    C("AI-02", "Service-time prediction", "ML", "partial", "SYNTHETIC_ONLY", ("tests/test_models.py::TestTraining", "tests/test_services.py::TestPredict"), "legacy rule 5 + units min", "no real-data training run yet"),
    C("AI-03", "Travel-time prediction", "ML/Geo", "partial", "SYNTHETIC_ONLY", ("tests/test_models.py::TestTraining", "tests/test_geo.py::TestMatrix"), "routing free-flow minutes", "no live traffic; synthetic congestion"),
    C("AI-04", "Delivery-failure risk", "ML", "partial", "SYNTHETIC_ONLY", ("tests/test_models.py::TestTraining",), "none (MODEL_NOT_AVAILABLE)", "synthetic labels; baseline may be served"),
    C("AI-05", "Workforce / no-show", "ML", "partial", "SYNTHETIC_ONLY", ("tests/test_models.py::TestTraining",), "none (MODEL_NOT_AVAILABLE)", "synthetic labels; operational features only"),
    C("AI-06", "Return-volume prediction", "ML", "partial", "SYNTHETIC_ONLY", ("tests/test_models.py::TestTraining",), "none (MODEL_NOT_AVAILABLE)", "synthetic returns derived from demand"),
    C("AI-07", "Dynamic slot capacity", "OPT", "implemented", "UNIT_TEST_INSTANCES", ("tests/test_capacity.py::TestSlotCapacity",), "n/a", "throughput/utilisation are caller-supplied assumptions"),
    C("AI-08", "Agent assignment", "OPT", "implemented", "SYNTHETIC_AND_FUZZED", ("tests/test_optimization.py::TestSolver", "tests/test_optimization.py::TestFuzz"), "zone first-fit baseline", ""),
    C("AI-09", "Multi-stop route optimization", "OPT", "implemented", "SYNTHETIC_AND_FUZZED", ("tests/test_optimization.py::TestSolver", "tests/test_optimization.py::TestValidator", "tests/test_optimization.py::TestFuzz"), "greedy insertion", "OR-Tools engine optional and not executed in the build sandbox; no road-network benchmark run yet"),
    C("AI-10", "Parcel consolidation", "RULE", "implemented", "UNIT_TEST_INSTANCES", ("tests/test_rules.py::TestRules",), "n/a", "counts saved stops only"),
    C("AI-11", "Warehouse-load analysis", "RULE", "implemented", "UNIT_TEST_INSTANCES", ("tests/test_rules.py::TestRules",), "n/a", "throughput is an input assumption"),
    C("AI-12", "Return-pickup optimization", "OPT", "implemented", "SYNTHETIC_AND_FUZZED", ("tests/test_optimization.py::TestPickupDelivery",), "n/a", "precedence + capacity validated; no real return data"),
    C("AI-13", "Shift optimization", "OPT", "implemented", "UNIT_TEST_INSTANCES", ("tests/test_capacity.py::TestShifts",), "n/a", "patterns/availability are caller-supplied"),
    C("AI-14", "Operations copilot", "LLM+tools", "partial", "UNIT_TEST_INSTANCES", ("tests/test_copilot.py::TestCopilot",), "rule planner (no LLM)", "Ollama path implemented but never run against a real Ollama"),
    C("AI-15", "Business advisor", "LLM+analytics", "partial", "UNIT_TEST_INSTANCES", ("tests/test_rules.py::TestRules",), "deterministic report", "templated explanations from verified metrics; no LLM advisor"),
    C("AI-16", "Branch performance intelligence", "RULE", "implemented", "UNIT_TEST_INSTANCES", ("tests/test_rules.py::TestRules",), "n/a", "no mix adjustment"),
    C("AI-17", "Cost optimization", "OPT/RULE", "partial", "ASSUMED_COEFFICIENTS", ("tests/test_rules.py::TestRules", "tests/test_optimization.py::TestSolver"), "n/a", "cost rates are assumptions; no actual cost data"),
    C("AI-18", "Anomaly detection", "ML", "partial", "SYNTHETIC_INJECTED", ("tests/test_models.py::TestAnomaly",), "robust z-score", "evaluated on injected anomalies only"),
    C("AI-19", "SLA risk monitoring", "ML/RULE", "partial", "SIMULATION_ESTIMATE", ("tests/test_optimization.py::TestRobustness", "tests/test_rules.py::TestRules"), "n/a", "probabilities come from Monte-Carlo replay, not a trained SLA classifier"),
    C("AI-20", "City digital twin", "SIM", "partial", "UNCALIBRATED_SIMULATION", ("tests/test_simulation.py::TestSimulation",), "n/a", "not calibrated to any real operator; in-house DES instead of SimPy"),
    C("AI-21", "Support assistance", "RULE/LLM", "partial", "UNIT_TEST_INSTANCES", ("tests/test_rules.py::TestRules",), "route to human", "keyword classifier + small static knowledge base; no LLM"),
    C("AI-22", "Delivery exception recommendations", "RULE", "implemented", "UNIT_TEST_INSTANCES", ("tests/test_rules.py::TestRules",), "n/a", ""),
    C("AI-23", "Return workflow recommendations", "RULE", "implemented", "UNIT_TEST_INSTANCES", ("tests/test_rules.py::TestRules",), "n/a", "policy dictionary is a demo default"),
    C("AI-24", "Partner integration monitoring", "RULE", "implemented", "UNIT_TEST_INSTANCES", ("tests/test_rules.py::TestRules",), "n/a", "no live connectors exist in this phase"),
    C("AI-25", "Automated operational reporting", "RULE", "implemented", "UNIT_TEST_INSTANCES", ("tests/test_rules.py::TestRules", "tests/test_services.py::TestOptimizeService"), "n/a", ""),
)
BY_ID = {c.id: c for c in CAPABILITIES}


def as_dicts() -> list[dict]:
    return [asdict(c) for c in CAPABILITIES]
