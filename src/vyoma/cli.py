"""VYOMA command line: ``python -m vyoma.cli <command>``. Works on native Windows, Linux, macOS and in Docker."""
from __future__ import annotations

import argparse
import json
import secrets
import sys
import time
from pathlib import Path

from vyoma.core.config import get_settings
from vyoma.core.security import Principal

LOCAL_ADMIN = Principal("local-cli", "admin")  # the CLI runs on the operator's own machine; explicit --i-approve flags gate consequential steps


def _engine():
    from vyoma.orchestration.services import VyomaEngine
    return VyomaEngine(get_settings())


def cmd_keys(a) -> int:
    k = {r: secrets.token_urlsafe(32) for r in ("viewer", "operator", "admin")}
    print("# Put this in your .env (never commit it):")
    print("VYOMA_API_KEYS=" + ";".join(f"{r}-user:{r}:{k[r]}" for r in k))
    print("VYOMA_SIGNING_KEY=" + secrets.token_urlsafe(32))
    return 0


def cmd_capabilities(a) -> int:
    from vyoma.orchestration.capabilities import CAPABILITIES
    for c in CAPABILITIES:
        print(f"{c.id}  {c.status:<12} {c.data_evidence:<24} {c.name}")
    return 0


def cmd_make_demo_data(a) -> int:
    from vyoma.core.audit import canonical_json, sha256_text
    from vyoma.orchestration.demo import demo_payload
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = demo_payload()
    (out / "demo_scenario.json").write_text(json.dumps(p, indent=1), encoding="utf-8")
    import pandas as pd
    pd.DataFrame(p["orders"]).to_csv(out / "demo_orders.csv", index=False)
    pd.DataFrame(p["agents"]).drop(columns=["allows"]).to_csv(out / "demo_agents.csv", index=False)
    digest = sha256_text(canonical_json({"orders": p["orders"], "agents": p["agents"]}))
    (out / "demo_scenario.sha256").write_text(digest + "\n")
    print(f"wrote {out}/demo_scenario.json (+csv); content sha256 {digest}")
    return 0


def cmd_train(a) -> int:
    from vyoma.models.tasks import TASKS
    eng = _engine()
    tasks = list(TASKS) + ["anomaly"] if a.tasks == "all" else a.tasks.split(",")
    rows = []
    for t in tasks:
        t0 = time.perf_counter()
        r = eng.train_synthetic(t, LOCAL_ADMIN, a.seed)
        gate = (r.get("performance_gate") or {}).get("passed")
        rows.append((t, r["version"], gate, round(time.perf_counter() - t0, 1)))
        print(f"{t:<18} version {r['version']}  gate_passed={gate}  {rows[-1][3]}s  (CANDIDATE; not promoted)")
    return 0


def cmd_promote(a) -> int:
    eng = _engine()
    cmp = eng.compare_challenger(a.task, a.version, LOCAL_ADMIN)
    print("champion/challenger:", json.dumps({k: cmp[k] for k in ("passed", "reasons") if k in cmp}))
    if not a.i_approve:
        print("Dry run. Re-run with --i-approve to promote (a human decision is required).")
        return 2
    print(json.dumps(eng.promote_model(a.task, a.version, LOCAL_ADMIN, True, cmp["comparison_id"])))
    return 0


def cmd_rollback(a) -> int:
    if not a.i_approve:
        print("Re-run with --i-approve to roll back.")
        return 2
    print(json.dumps(_engine().rollback_model(a.task, LOCAL_ADMIN, True)))
    return 0


def cmd_verify(a) -> int:
    eng = _engine()
    bad = 0
    for m in eng.registry.list_models():
        for v in m["versions"]:
            try:
                eng.registry.verify(m["task"], v); print(f"OK    {m['task']} {v}")
            except Exception as exc:  # noqa: BLE001
                bad += 1; print(f"FAIL  {m['task']} {v}: {getattr(exc, 'code', type(exc).__name__)}")
    return 1 if bad else 0


def cmd_demo(a) -> int:
    """Runs the spec 19.1 workflow against actual backend code and writes outputs under artifacts/demo/."""
    eng = _engine()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    op = Principal("demo-operator", "operator")
    step = lambda s: print(f"\n=== {s}")  # noqa: E731
    step("1. data validation")
    scen = eng.scenario("demo")
    bad = {**scen, "orders": scen["orders"][:5] + [{"id": "BAD1", "lat": 0, "lng": 0, "window": "W1"}, {"id": "BAD2", "lat": 78.4, "lng": 17.4, "window": "W1"}]}
    v = eng.validate_dataset(bad)
    print(json.dumps({k: v[k] for k in ("rows_in", "rows_valid", "rows_quarantined", "quarantined")}, indent=1))
    use_models = False
    if not eng.registry.champion_version("service_time"):
        print("(no champion models registered: run `train` then `promote`; continuing with documented fallbacks)")
    else:
        use_models = True
    step("2. demand forecast")
    try:
        f = eng.forecast_demand(); print("expected total", f["total_expected"], "| first rows", f["forecast"][:2])
    except Exception as exc:  # noqa: BLE001
        print("skipped:", getattr(exc, "message", exc))
    step("3. service-time predictions")
    print(json.dumps(eng.predict("service_time", [{"units": 2, "cod": 1, "fragile": 0, "gated": 1, "floor": 3, "agent_code": 4}])["predictions"][:1]))
    step("4-5. assignment, routes, independent validation, unassigned reasons")
    pl = {**scen, "options": {**scen["options"], "use_models": use_models, "time_limit_s": a.time_limit, "mc_runs": 150}}
    r = eng.optimize(pl, op); p = r["plan"]
    print(p["status"], p["objectives"], "validator:", p["validator"]["passed"], p["validator"]["checks"], "checks | unassigned:", [(u["order_id"], u["reason"]) for u in p["unassigned_orders"]][:5])
    (out / "plan.json").write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
    step("6. Pareto alternatives")
    pa = {**pl, "options": {**pl["options"], "alternatives": True, "time_limit_s": a.time_limit, "mc_runs": 100}}
    ra = eng.optimize(pa, op)
    for n, alt in ra["alternatives"].items():
        print(f"{n:<18} non_dominated={alt['pareto']['non_dominated']!s:<5} {alt['objective_vector']}")
    (out / "alternatives.json").write_text(json.dumps(ra, indent=1, default=str), encoding="utf-8")
    step("7-8. what-if + digital-twin Monte Carlo (SIMULATION_ESTIMATE)")
    sim = eng.simulate({**scen, "runs": 100, "intervention": {"extra_agents": 2}}, op)
    m = sim["metrics"]["sla_rate_all_orders"]; print("two extra agents: SLA rate delta", m["delta"], "95% CI", m["delta_ci95"], "|", sim["disclaimer"])
    (out / "simulation.json").write_text(json.dumps(sim, indent=1, default=str), encoding="utf-8")
    step("9. copilot (rule planner; no LLM required)")
    c = eng.copilot.handle(op, "Generate a plan for scenario demo and identify SLA risks")
    print(c["summary"])
    step("10. decision trace + audit")
    print(json.dumps(eng.audit.get_trace(r["decision_trace_id"]), indent=1, default=str)[:900])
    print("audit chain intact:", eng.audit.verify_chain())
    step("failure demos")
    print("no agents ->", eng.optimize({**scen, "agents": [{**scen["agents"][0], "available": False}]}, op)["plan"]["status"])
    try:
        eng.validate_dataset({**scen, "orders": [{"id": "X", "lat": 0, "lng": 0, "window": "W1"}]}); print("invalid coordinates -> quarantined with row ids (see step 1)")
    except Exception as exc:  # noqa: BLE001
        print(exc)
    from vyoma.rules import ops
    (out / "report.md").write_text(ops.operations_report(p, sim), encoding="utf-8")
    print(f"\nOutputs written to {out}/")
    return 0


def cmd_benchmark(a) -> int:
    from vyoma.reporting.benchmark import run_benchmark
    rep = run_benchmark(Path(a.out), sizes=[int(x) for x in a.sizes.split(",")], seeds=a.seeds, time_limit_s=a.time_limit)
    print(json.dumps(rep["aggregate"], indent=1))
    return 0


def cmd_job_train(a) -> int:
    from vyoma.jobs import run_custom_job, run_training_job
    st = get_settings()
    if a.config:
        print(run_custom_job(Path(a.config), st.datasets_dir, Path("datasets/metadata/data_catalog.yaml"), Path(a.out), resume=not a.no_resume))
    else:
        tasks = ["demand", "returns", "service_time", "travel_time", "delivery_failure", "agent_no_show", "anomaly"] if a.tasks == "all" else a.tasks.split(",")
        print(json.dumps(run_training_job(tasks, Path(a.out), a.seed, resume=not a.no_resume), indent=1))
    return 0


def cmd_job_import(a) -> int:
    from vyoma.jobs import import_job_outputs
    for m in import_job_outputs(Path(a.dir), _engine().registry):
        print(f"registered {m['model_id']} as CANDIDATE (sha256 {m['sha256'][:12]}...)")
    return 0


def cmd_report(a) -> int:
    """Render docs/EVALUATION.md, model cards and data cards from the registry and benchmark JSON of the CURRENT state."""
    from vyoma.reporting.summary import render_evaluation, write_data_cards
    eng = _engine()
    reports, versions = {}, {}
    for m in eng.registry.list_models():
        v = m["champion"] or (m["versions"][-1] if m["versions"] else None)
        if v:
            reports[m["task"]], versions[m["task"]] = eng.registry.read_report(m["task"], v), v
            card = Path(a.docs) / "model_cards" / f"{m['task']}.md"
            card.parent.mkdir(parents=True, exist_ok=True)
            card.write_text((eng.registry._dir(m["task"], v) / "model_card.md").read_text(encoding="utf-8"), encoding="utf-8")
    bench_path = Path(a.bench)
    bench = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.is_file() else None
    Path(a.docs).mkdir(parents=True, exist_ok=True)
    (Path(a.docs) / "EVALUATION.md").write_text(render_evaluation(reports, bench, versions), encoding="utf-8")
    write_data_cards(Path("datasets/metadata/data_catalog.yaml"), Path(a.docs) / "data_cards")
    print(f"wrote {a.docs}/EVALUATION.md, model cards ({len(reports)}) and data cards")
    return 0


def cmd_serve(a) -> int:
    import ipaddress
    import os
    s = get_settings()
    host = s.host
    loopback = host == "localhost" or (ipaddress.ip_address(host).is_loopback if host.replace(".", "").isdigit() or ":" in host else False)
    if not loopback and os.environ.get("VYOMA_ALLOW_NONLOCAL_BIND") != "1":
        print("Refusing to bind a non-loopback address. Set VYOMA_ALLOW_NONLOCAL_BIND=1 only inside a container whose published port is 127.0.0.1-only.", file=sys.stderr)
        return 2
    import uvicorn  # imported only after the bind-safety check
    uvicorn.run("vyoma.api.factory:app", host=host, port=s.port, log_level="info")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vyoma")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("keys").set_defaults(fn=cmd_keys)
    sub.add_parser("capabilities").set_defaults(fn=cmd_capabilities)
    p = sub.add_parser("make-demo-data"); p.add_argument("--out", default="datasets/synthetic/demo"); p.set_defaults(fn=cmd_make_demo_data)
    p = sub.add_parser("train"); p.add_argument("--tasks", default="all"); p.add_argument("--seed", type=int, default=2026); p.set_defaults(fn=cmd_train)
    p = sub.add_parser("promote"); p.add_argument("task"); p.add_argument("version"); p.add_argument("--i-approve", action="store_true"); p.set_defaults(fn=cmd_promote)
    p = sub.add_parser("rollback"); p.add_argument("task"); p.add_argument("--i-approve", action="store_true"); p.set_defaults(fn=cmd_rollback)
    sub.add_parser("verify").set_defaults(fn=cmd_verify)
    p = sub.add_parser("demo"); p.add_argument("--out", default="artifacts/demo"); p.add_argument("--time-limit", type=float, default=15); p.set_defaults(fn=cmd_demo)
    p = sub.add_parser("benchmark"); p.add_argument("--out", default="artifacts/reports"); p.add_argument("--sizes", default="20,40,80,120"); p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--time-limit", type=float, default=5); p.set_defaults(fn=cmd_benchmark)
    p = sub.add_parser("job-train"); p.add_argument("--out", required=True); p.add_argument("--tasks", default="all"); p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--config"); p.add_argument("--no-resume", action="store_true"); p.set_defaults(fn=cmd_job_train)
    p = sub.add_parser("job-import"); p.add_argument("dir"); p.set_defaults(fn=cmd_job_import)
    p = sub.add_parser("report"); p.add_argument("--docs", default="docs"); p.add_argument("--bench", default="artifacts/reports/routing_benchmark.json"); p.set_defaults(fn=cmd_report)
    sub.add_parser("serve").set_defaults(fn=cmd_serve)
    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except Exception as exc:  # noqa: BLE001 - CLI shows a safe message
        print(f"error: {getattr(exc, 'code', type(exc).__name__)}: {getattr(exc, 'message', exc)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
