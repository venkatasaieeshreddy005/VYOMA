"""Deterministic operational rules (AI-10, 11, 16, 17, 19, 21-25).

Re-implemented from the legacy SIE rules module with these fixes: deterministic group ids (the legacy used Python's
per-process salted ``hash()``), no hard-coded "monthly savings" constants, explicit evidence labels, minimum-sample
guards and human-approval flags. Every output states what is measured vs assumed.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Any

from vyoma.core.errors import VyomaError
from vyoma.geospatial.distance import grid_cell

# ------------------------------------------------------------------ AI-10 consolidation
def consolidate_parcels(orders: list[dict[str, Any]], max_units: int = 40, cell_deg: float = 0.01) -> dict[str, Any]:
    """Group orders that share a grid cell, window and vehicle requirements, up to ``max_units``. Counts saved STOPS (not rupees)."""
    buckets: dict[tuple, list[dict[str, Any]]] = {}
    for o in orders:
        key = (grid_cell(o["lat"], o["lng"], cell_deg), o.get("window"), tuple(sorted(o.get("requires", []))))
        buckets.setdefault(key, []).append(o)
    groups = []
    for key, items in sorted(buckets.items(), key=lambda kv: str(kv[0])):
        items = sorted(items, key=lambda o: o["id"])
        cur, units = [], 0
        for o in items:
            u = int(o.get("units", 1))
            if cur and units + u > max_units:
                groups.append((key, cur)); cur, units = [], 0
            cur.append(o); units += u
        if cur:
            groups.append((key, cur))
    out = []
    for key, members in groups:
        gid = "G" + hashlib.sha1("|".join(m["id"] for m in members).encode()).hexdigest()[:10]
        out.append({"group_id": gid, "order_ids": [m["id"] for m in members], "units": sum(int(m.get("units", 1)) for m in members), "cell": key[0], "window": key[1]})
    multi = [g for g in out if len(g["order_ids"]) > 1]
    return {"groups": out, "stops_before": len(orders), "stops_after": len(out), "stops_saved": len(orders) - len(out), "multi_order_groups": len(multi),
            "evidence": "RULE", "note": "saves stops only if consolidated parcels are really deliverable together; confirm with the customer/address data"}


# ------------------------------------------------------------------ AI-11 warehouse load
def warehouse_load(hourly_parcels: dict[int, float], staff_per_hour: dict[int, int], parcels_per_staff_hour: float = 40.0) -> dict[str, Any]:
    if parcels_per_staff_hour <= 0:
        raise VyomaError("INVALID_INPUT", "throughput must be positive")
    rows, bott = [], []
    for h in sorted(set(hourly_parcels) | set(staff_per_hour)):
        cap = staff_per_hour.get(h, 0) * parcels_per_staff_hour
        load = hourly_parcels.get(h, 0.0)
        ratio = (load / cap) if cap > 0 else (math.inf if load > 0 else 0.0)
        rows.append({"hour": h, "load": load, "capacity": cap, "load_ratio": None if math.isinf(ratio) else round(ratio, 3)})
        if ratio > 1.0:
            bott.append(h)
    return {"hours": rows, "bottleneck_hours": bott, "evidence": "RULE", "assumption": f"throughput {parcels_per_staff_hour} parcels per staff-hour (supplied/assumed)"}


# ------------------------------------------------------------------ AI-16 branch comparison
def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def branch_performance(branches: dict[str, dict[str, int]], min_n: int = 50) -> dict[str, Any]:
    """Success-rate comparison with Wilson intervals; a branch is flagged only if its interval excludes the network rate."""
    tot_s = sum(b["successes"] for b in branches.values())
    tot_n = sum(b["attempts"] for b in branches.values())
    net = tot_s / tot_n if tot_n else 0.0
    out = {}
    for name, b in sorted(branches.items()):
        n, s = b["attempts"], b["successes"]
        if n < min_n:
            out[name] = {"status": "INSUFFICIENT_DATA", "attempts": n}; continue
        lo, hi = wilson(s, n)
        out[name] = {"attempts": n, "success_rate": round(s / n, 4), "ci95": [round(lo, 4), round(hi, 4)],
                     "vs_network": "ABOVE" if lo > net else "BELOW" if hi < net else "NOT_DISTINGUISHABLE"}
    return {"network_success_rate": round(net, 4), "branches": out, "evidence": "RULE", "caveat": "no mix adjustment (zone difficulty, order types); do not rank branches on this alone"}


# ------------------------------------------------------------------ AI-17 cost model
DEFAULT_COST_ASSUMPTIONS = {"reattempt_cost_per_failed_delivery": 60.0, "note": "ASSUMED coefficients (rupees); replace with finance data"}


def estimate_plan_cost(plan: dict[str, Any], expected_failure_rate: float = 0.0, assumptions: dict[str, Any] | None = None) -> dict[str, Any]:
    a = {**DEFAULT_COST_ASSUMPTIONS, **(assumptions or {})}
    assigned = sum(len(r["stops"]) for r in plan["routes"])
    route_cost = sum(r["cost"] for r in plan["routes"])
    reattempt = assigned * expected_failure_rate * a["reattempt_cost_per_failed_delivery"]
    total = route_cost + reattempt
    return {"route_cost_estimated": round(route_cost, 2), "expected_reattempt_cost_estimated": round(reattempt, 2), "total_estimated": round(total, 2),
            "cost_per_delivery_estimated": round(total / assigned, 2) if assigned else None, "evidence": "ESTIMATE", "assumptions": a,
            "note": "route cost uses per-agent cost_per_km/cost_per_hour supplied in the input; nothing here is an actual or audited cost"}


# ------------------------------------------------------------------ AI-19 SLA risk monitoring
def sla_risk_summary(plan: dict[str, Any]) -> dict[str, Any]:
    rob = plan.get("robustness")
    if not rob:
        raise VyomaError("INVALID_INPUT", "plan has no robustness estimate; request mc_runs > 0")
    probs = rob["per_order_miss_probability"]
    high = [{"order_id": o, "p_miss": p} for o, p in probs.items() if p >= 0.5]
    medium = [{"order_id": o, "p_miss": p} for o, p in probs.items() if 0.2 <= p < 0.5]
    bands = {"HIGH": high, "MEDIUM": medium}
    return {"expected_sla_misses": rob["expected_sla_misses"], "ci95": rob["ci95"], "orders_above_20pct": bands, "overrun_probability": rob["overrun_probability"],
            "evidence": rob["evidence"], "assumptions": rob["assumptions"]}


# ------------------------------------------------------------------ AI-21 support assistance
_KB = {
    "WHERE_IS_MY_ORDER": "Share the order id; status and ETA come from the latest verified plan. ETAs are estimates with an interval, not guarantees.",
    "RESCHEDULE": "Rescheduling is possible before dispatch; an operator must approve the new window.",
    "ADDRESS_CHANGE": "Address changes after dispatch need operator approval and may be refused.",
    "DAMAGED": "Record photos and the order id; route to the returns workflow for an eligibility decision.",
    "PAYMENT": "COD and payment disputes are handled by the finance process; do not share payment details here.",
}
_INTENTS = {"WHERE_IS_MY_ORDER": r"\b(where|status|track|eta|late)\b", "RESCHEDULE": r"\b(reschedul|another day|later slot|postpone)",
            "ADDRESS_CHANGE": r"\b(address|wrong location|change location)\b", "DAMAGED": r"\b(damag|broken|torn|leak)", "PAYMENT": r"\b(cod|refund|payment|charge)"}


def classify_support(text: str) -> dict[str, Any]:
    t = text.lower()[:1000]
    hits = [k for k, rx in _INTENTS.items() if re.search(rx, t)]
    if len(hits) != 1:
        return {"intent": None, "confidence": "LOW", "guidance": "Unclear request: route to a human agent.", "matched": hits, "evidence": "RULE"}
    return {"intent": hits[0], "confidence": "MEDIUM", "guidance": _KB[hits[0]], "matched": hits, "evidence": "RULE", "requires_human_review": True}


# ------------------------------------------------------------------ AI-22 exception recommendations
def recommend_exception(reason: str, attempt_no: int, failure_risk: float | None = None, cod: bool = False) -> dict[str, Any]:
    table = {"CUSTOMER_UNAVAILABLE": "RETRY_LATER_SLOT", "ADDRESS_ISSUE": "CONTACT_CUSTOMER_TO_CONFIRM_ADDRESS", "ACCESS_BLOCKED": "RETRY_WITH_ACCESS_INSTRUCTIONS",
             "REFUSED": "RETURN_TO_SENDER_REVIEW", "DAMAGED": "OPEN_RETURN_WORKFLOW", "PAYMENT_ISSUE": "HOLD_AND_ESCALATE_TO_FINANCE"}
    if reason not in table:
        raise VyomaError("INVALID_INPUT", f"unknown exception reason; expected one of {sorted(table)}")
    action, codes = table[reason], [f"reason={reason}", f"attempt={attempt_no}"]
    if attempt_no >= 3 and action.startswith("RETRY"):
        action = "RETURN_TO_SENDER_REVIEW"; codes.append("max attempts reached")
    if failure_risk is not None and failure_risk >= 0.5 and action.startswith("RETRY"):
        codes.append("model-estimated failure risk is high: confirm availability before retrying")
    return {"recommended_action": action, "reason_codes": codes, "requires_human_approval": True, "evidence": "RULE"}


# ------------------------------------------------------------------ AI-23 return workflow
def return_workflow(state: str, days_since_delivery: int, category: str, policy: dict[str, Any] | None = None) -> dict[str, Any]:
    p = {"window_days": 7, "non_returnable": ["perishable", "hygiene"], **(policy or {})}
    reasons: list[str] = []
    if state != "DELIVERED":
        return {"workflow": "NOT_ELIGIBLE", "reasons": [f"order state is {state}, returns apply after delivery"], "evidence": "RULE"}
    if category in p["non_returnable"]:
        reasons.append(f"category {category} is non-returnable under policy")
    if days_since_delivery > p["window_days"]:
        reasons.append(f"{days_since_delivery} days since delivery exceeds the {p['window_days']}-day window")
    if reasons:
        return {"workflow": "NOT_ELIGIBLE", "reasons": reasons, "evidence": "RULE", "policy": p}
    return {"workflow": "RETURN_PICKUP", "reasons": ["within window and category allowed"], "requires_human_approval": True, "evidence": "RULE", "policy": p}


# ------------------------------------------------------------------ AI-24 partner connector monitoring
def connector_health(connectors: list[dict[str, Any]], now_ts: float, max_age_s: float = 900, max_error_rate: float = 0.05) -> dict[str, Any]:
    out = {}
    for c in connectors:
        issues = []
        age = now_ts - c["last_success_ts"]
        if age > max_age_s:
            issues.append(f"stale: last success {int(age)}s ago")
        if c.get("error_rate", 0) > max_error_rate:
            issues.append(f"error rate {c['error_rate']:.1%} above {max_error_rate:.0%}")
        if c.get("schema_hash") != c.get("expected_schema_hash"):
            issues.append("schema hash differs from the expected contract")
        out[c["name"]] = {"status": "DEGRADED" if issues else "HEALTHY", "issues": issues}
    return {"connectors": out, "evidence": "RULE"}


# ------------------------------------------------------------------ AI-25 reporting (verified numbers only)
def operations_report(plan: dict[str, Any], simulation: dict[str, Any] | None = None, drift: dict[str, Any] | None = None) -> str:
    o = plan["objectives"]
    lines = ["# Operations report", "", f"Plan status: **{plan['status']}** (validator passed: {plan['validator']['passed']}, {plan['validator']['checks']} checks).", "",
             "## Plan", f"* Orders assigned: {o['orders_assigned']}; unassigned: {o['unassigned_orders']}", f"* Agents used: {o['agents_used']}; distance {o['distance_km']} km",
             f"* Estimated cost: {o['total_cost']} (estimate from supplied rates)", f"* Late orders (within allowed lateness): {o['late_orders']}"]
    if plan["unassigned_orders"]:
        lines += ["", "## Unassigned orders"] + [f"* {u['order_id']}: {u['reason']} - {u.get('suggestion', '')}" for u in plan["unassigned_orders"][:50]]
    if plan.get("robustness"):
        r = plan["robustness"]
        lines += ["", "## SLA risk (SIMULATION_ESTIMATE)", f"* Expected misses {r['expected_sla_misses']} (95% interval {r['ci95'][0]}-{r['ci95'][1]}) over {r['runs']} runs"]
    if simulation:
        lines += ["", "## Simulation (SIMULATION_ESTIMATE)"]
        for k, v in simulation["metrics"].items():
            if k not in ("sla_rate_all_orders", "unserved", "estimated_cost"):
                continue
            if "delta" in v:  # paired comparison: intervention - baseline
                lines.append(f"* {k}: baseline {v['baseline']} -> intervention {v['intervention']} (delta {v['delta']}, 95% CI {v['delta_ci95'][0]} to {v['delta_ci95'][1]})")
            else:
                lines.append(f"* {k}: {v['mean']} (95% CI {v['ci95'][0]}-{v['ci95'][1]})")
        lines.append("* " + simulation.get("disclaimer", "Simulated results depend on the stated assumptions; they are not real-world measurements."))
    if drift:
        lines += ["", f"## Data drift: {drift['status']}", f"* {drift.get('recommendation', '')}"]
    lines += ["", "_All numbers above are copied from backend outputs; limitations: " + "; ".join(plan.get("limitations", [])[:3]) + "_"]
    return "\n".join(lines)
