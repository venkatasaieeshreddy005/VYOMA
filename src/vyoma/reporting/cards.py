"""Model card rendering from ACTUAL report numbers (nothing is typed by hand)."""
from __future__ import annotations

from typing import Any

from vyoma.models.bundle import ModelBundle


def _f(v: Any) -> str:
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def model_card(bundle: ModelBundle, report: dict[str, Any]) -> str:
    L = [f"# Model card: {bundle.task_id} ({bundle.capability})", "",
         f"* **Served model:** `{bundle.model_name}` (baseline served: **{bundle.is_baseline}**)",
         f"* **Data origin:** **{bundle.data_origin}**  | evidence class: {report.get('evidence_class', 'n/a')}",
         f"* **Features:** {', '.join(bundle.features)}", f"* **Split:** {report.get('split', {}).get('strategy', 'n/a')} | leakage audit passed: {report.get('split', {}).get('leakage_audit', {}).get('passed')}", ""]
    gate = report.get("performance_gate")
    if gate:
        L += ["## Performance gate", f"* {gate['rule']}", f"* relative improvement on validation: {gate['relative_improvement']:+.2%} -> **{'PASSED' if gate['passed'] else 'NOT PASSED'}**", ""]
    t = report.get("test")
    if t:
        L += ["## Held-out test results (reported once)", "", "```", *[f"{k}: {_f(v)}" for k, v in t.items() if not isinstance(v, (list, dict))], "```", ""]
        for k in ("headline", "best_baseline", "intervals", "paired_bootstrap_abs_error_vs_best_baseline", "paired_bootstrap_sq_error_vs_prevalence", "recall_at_precision"):
            if isinstance(t.get(k), dict):
                L += [f"**{k}**: " + ", ".join(f"{a}={_f(b)}" for a, b in t[k].items() if not isinstance(b, (list, dict)))]
        L.append("")
    if report.get("results"):
        L += ["## Results", "```", *[f"{k}: {v}" for k, v in report["results"].items()], "```", ""]
    L += ["## Limitations", *[f"* {x}" for x in bundle.limitations], "",
          "_Synthetic-data metrics demonstrate pipeline correctness and recovery of a known signal; they are NOT evidence of real-world accuracy._" if bundle.data_origin == "SYNTHETIC" else ""]
    return "\n".join(L)
