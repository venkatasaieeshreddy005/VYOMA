"""OPTIONAL OR-Tools routing engine (guarded import).

STATUS: written against the OR-Tools 9.x Python API but NOT EXECUTED in the build sandbox (OR-Tools could not be
installed offline). ``tests/test_ortools_engine.py`` runs only when ``ortools`` is importable. Whatever this engine
returns is re-simulated with the native scheduler and then passed through the independent validator; any problem makes
``engine.solve`` fall back to the native solver and record why.

Unsupported here (the native engine is used instead): required breaks, pickup orders / pairs, balance and slack weights,
and kg capacity limits.
"""
from __future__ import annotations

import time

from vyoma.optimization.model import Instance, simulate_route, total_objective, unassigned_penalty
from vyoma.optimization.solver import SolverResult

SCALE = 10  # time in tenths of a minute (ints required by OR-Tools)


def available() -> bool:
    try:
        import ortools  # noqa: F401
        return True
    except ImportError:
        return False


def supports(inst: Instance) -> str | None:
    """Return None if supported, else the reason it is not."""
    if any(a.break_min > 0 for a in inst.agents):
        return "required breaks are not modelled in the OR-Tools engine"
    if any(o.kind == "PICKUP" for o in inst.orders):
        return "pickup orders are not modelled in the OR-Tools engine"
    if inst.cfg.weights.balance > 0 or inst.cfg.weights.slack > 0:
        return "balance/slack weights are not modelled in the OR-Tools engine"
    if any(a.capacity_kg < 1e8 for a in inst.agents):
        return "kg capacity is not modelled in the OR-Tools engine"
    return None


def solve_ortools(inst: Instance) -> SolverResult:
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    t0 = time.perf_counter()
    D, N, R = inst.D, len(inst.orders), len(inst.agents)
    cfg = inst.cfg
    starts = [inst.depot_idx[a.depot_id] for a in inst.agents]
    mgr = pywrapcp.RoutingIndexManager(D + N, R, starts, starts)
    routing = pywrapcp.RoutingModel(mgr)
    svc = [0.0] * D + inst.service  # service time is paid when leaving a node
    # per-vehicle time and cost matrices (speed factor and cost rates differ by agent)
    time_cbs, cost_cbs = [], []
    for a in inst.agents:
        tmat = [[int(round(((inst.min[x][y] * a.speed_factor if inst.min[x][y] != float("inf") else 10_000.0) + svc[x]) * SCALE)) for y in range(D + N)] for x in range(D + N)]
        cmat = [[int(round((inst.km[x][y] * a.cost_per_km + inst.min[x][y] * a.speed_factor / 60.0 * a.cost_per_hour) * 100)) if inst.min[x][y] != float("inf") else 10**9
                 for y in range(D + N)] for x in range(D + N)]
        time_cbs.append(routing.RegisterTransitMatrix(tmat))
        cost_cbs.append(routing.RegisterTransitMatrix(cmat))
    for k in range(R):
        routing.SetArcCostEvaluatorOfVehicle(cost_cbs[k], k)
    horizon = 24 * 60 * SCALE
    routing.AddDimensionWithVehicleTransit(time_cbs, horizon, horizon, False, "Time")
    td = routing.GetDimensionOrDie("Time")
    for k, a in enumerate(inst.agents):
        td.CumulVar(routing.Start(k)).SetRange(int(a.shift_start * SCALE), int(a.shift_end * SCALE))
        td.CumulVar(routing.End(k)).SetRange(int(a.shift_start * SCALE), int((a.shift_end + cfg.overtime_allowance_min) * SCALE))
        routing.solver().Add(td.CumulVar(routing.End(k)) - td.CumulVar(routing.Start(k)) <= int(a.max_route_min * SCALE))
    for i, o in enumerate(inst.orders):
        idx = mgr.NodeToIndex(D + i)
        td.CumulVar(idx).SetRange(int(o.window_start * SCALE), int((o.window_end + cfg.max_late_min) * SCALE))
        if cfg.max_late_min > 0 and cfg.weights.late > 0:
            td.SetCumulVarSoftUpperBound(idx, int(o.window_end * SCALE), int(cfg.weights.late * 100 / SCALE))
        allowed = inst.eligible[i]
        routing.VehicleVar(idx).SetValues([-1] + list(allowed))
        routing.AddDisjunction([idx], int(unassigned_penalty(inst, i) * 100))
    # capacity (units) and stop count
    units = [0] * D + [o.units for o in inst.orders]
    ucb = routing.RegisterUnaryTransitVector(units)
    routing.AddDimensionWithVehicleCapacity(ucb, 0, [a.capacity_units for a in inst.agents], True, "Units")
    counts = routing.RegisterUnaryTransitVector([0] * D + [1] * N)
    routing.AddDimensionWithVehicleCapacity(counts, 0, [a.max_stops for a in inst.agents], True, "Stops")
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromMilliseconds(int(max(300, cfg.time_limit_s * 1000)))
    sol = routing.SolveWithParameters(params)
    if sol is None:
        raise RuntimeError("OR-Tools found no solution within the time limit")
    routes: list[list[int]] = []
    for k in range(R):
        seq, idx = [], routing.Start(k)
        while not routing.IsEnd(idx):
            node = mgr.IndexToNode(idx)
            if node >= D:
                seq.append(node - D)
            idx = sol.Value(routing.NextVar(idx))
        routes.append(seq)
    evals = [simulate_route(inst, k, seq) for k, seq in enumerate(routes)]
    if not all(e.ok for e in evals):
        raise RuntimeError("OR-Tools route failed re-simulation with the native scheduler")
    assigned = {i for r in routes for i in r}
    un = set(range(N)) - assigned
    return SolverResult(routes, evals, un, "BEST_FOUND", 0, time.perf_counter() - t0, total_objective(inst, evals, un), engine="ortools-GLS", stop_reason="time_limit")
