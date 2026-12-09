"""Native VRPTW solver: greedy insertion -> local search -> large-neighbourhood search (LNS).

Why this design (interview notes):
* Insertion heuristics give a fast feasible start; relocate/swap/2-opt polish it; LNS ("ruin and
  recreate") escapes local optima and is the state-of-the-art family for VRPTW-type problems at this size.
* Every candidate is checked by ``simulate_route`` (all hard constraints), so the search can never leave the
  feasible region; the independent validator re-checks the final output anyway.
* Search is seeded and bounded by time, iterations and a stall criterion. Optimality is NOT claimed except
  for the tiny instances solved exactly by enumeration (``solve_exact``).
"""
from __future__ import annotations

import itertools
import random
import time
from dataclasses import dataclass, field
from typing import Any

from vyoma.optimization.model import (EMPTY_EVAL, Instance, RouteEval, balance_term, route_objective, simulate_route,
                                      total_objective, unassigned_penalty)

OPT_EPS = 1e-7


@dataclass
class SolverResult:
    routes: list[list[int]]
    evals: list[RouteEval]
    unassigned: set[int]
    status: str
    iterations: int
    runtime_s: float
    objective: float
    engine: str = "native"
    stop_reason: str = ""
    notes: list[str] = field(default_factory=list)


class State:
    def __init__(self, inst: Instance) -> None:
        self.inst = inst
        R = len(inst.agents)
        self.routes: list[list[int]] = [[] for _ in range(R)]
        self.evals: list[RouteEval] = [EMPTY_EVAL] * R
        self.unassigned: set[int] = set(range(len(inst.orders)))
        self.obj_cache = 0.0
        self.recompute_total()

    def recompute_total(self) -> float:
        self.obj_cache = total_objective(self.inst, self.evals, self.unassigned)
        return self.obj_cache

    def copy(self) -> "State":
        c = State.__new__(State)
        c.inst, c.routes, c.evals, c.unassigned, c.obj_cache = self.inst, [list(r) for r in self.routes], list(self.evals), set(self.unassigned), self.obj_cache
        return c

    def total_with(self, changes: dict[int, RouteEval], unassigned_delta: float) -> float:
        """Objective if routes in ``changes`` take the given evals (unassigned_delta = penalty change)."""
        inst = self.inst
        base = self.obj_cache
        for k, ev in changes.items():
            base += route_objective(inst, ev) - route_objective(inst, self.evals[k])
        base += unassigned_delta
        if inst.cfg.weights.balance > 0:
            old_utils = [e.util for e in self.evals]
            new_utils = list(old_utils)
            for k, ev in changes.items():
                new_utils[k] = ev.util
            base += balance_term(inst, new_utils) - balance_term(inst, old_utils)
        return base

    def apply(self, changes: dict[int, tuple[list[int], RouteEval]], newly_assigned: tuple[int, ...] = (), newly_unassigned: tuple[int, ...] = ()) -> None:
        for k, (seq, ev) in changes.items():
            self.routes[k], self.evals[k] = seq, ev
        for i in newly_assigned:
            self.unassigned.discard(i)
        for i in newly_unassigned:
            self.unassigned.add(i)
        self.recompute_total()

    def route_of(self, i: int) -> int | None:
        for k, r in enumerate(self.routes):
            if i in r:
                return k
        return None


def _insert_positions(seq: list[int], unit: tuple[int, ...]):
    L = len(seq)
    if len(unit) == 1:
        for p in range(L + 1):
            yield seq[:p] + [unit[0]] + seq[p:]
    else:
        pk, dl = unit
        for p in range(L + 1):
            for q in range(p, L + 1):
                yield seq[:p] + [pk] + seq[p:q] + [dl] + seq[q:]


CONSTRUCT_PRUNE = False  # measured: pruning speeds construction but lowered final quality at >= 8 s budgets, so it is off by default
LS_BUDGET_FRACTION = 0.35  # share of the time limit the first local-search pass may use
PRUNE_K = 5  # candidate non-empty routes examined first (nearest by travel time); falls back to all routes if none is feasible


def _candidate_routes(st: State, unit: tuple[int, ...], skip_route: int | None, prune: bool) -> list[int]:
    inst = st.inst
    nd = inst.node[unit[0]]
    seen_empty: set = set()
    filled: list[tuple[float, int]] = []
    empty: list[int] = []
    for k in inst.eligible[unit[0]]:
        if k == skip_route or len(st.routes[k]) + len(unit) > inst.agents[k].max_stops:
            continue
        r = st.routes[k]
        if not r:
            if inst.sig[k] not in seen_empty:  # identical empty agents are symmetric: try only one
                seen_empty.add(inst.sig[k]); empty.append(k)
            continue
        dep = inst.depot_idx[inst.agents[k].depot_id]
        d = min(min(inst.min[nd][inst.node[i]] for i in r), inst.min[nd][dep])
        filled.append((d, k))
    filled.sort()
    keep = [k for _, k in (filled[:PRUNE_K] if prune else filled)]
    return keep + empty


def best_insertion(st: State, unit: tuple[int, ...], rng: random.Random | None = None, noise: float = 0.0,
                   skip_route: int | None = None, prune: bool = False) -> tuple[float, int, list[int], RouteEval] | None:
    """Best (total objective after insertion, route, new sequence, eval) for inserting ``unit``; None if impossible."""
    inst = st.inst
    pen = sum(unassigned_penalty(inst, i) for i in unit if i in st.unassigned)
    for use_prune in ((True, False) if prune else (False,)):
        best: tuple[float, int, list[int], RouteEval] | None = None
        cand = _candidate_routes(st, unit, skip_route, use_prune)
        for k in cand:
            for seq in _insert_positions(st.routes[k], unit):
                ev = simulate_route(inst, k, seq)
                if not ev.ok:
                    continue
                total = st.total_with({k: ev}, -pen)
                if noise and rng is not None:
                    total += rng.uniform(-noise, noise)
                if best is None or total < best[0] - 1e-12:
                    best = (total, k, seq, ev)
        if best is not None or len(cand) >= len([k for k in inst.eligible[unit[0]] if k != skip_route]):
            return best
    return None


def construct(st: State, order: list[int], rng: random.Random | None = None, noise: float = 0.0, deadline: float | None = None, prune: bool = False) -> bool:
    """Insert units greedily in the given order. Returns False if the deadline stopped construction early."""
    for u in order:
        if deadline is not None and time.perf_counter() > deadline:
            return False
        unit = st.inst.units[u]
        if not all(i in st.unassigned for i in unit):
            continue
        b = best_insertion(st, unit, rng, noise, prune=prune)
        if b is None:
            continue
        # insert only if it improves the objective vs leaving the unit unassigned
        if b[0] < st.obj_cache - OPT_EPS or noise:
            st.apply({b[1]: (b[2], b[3])}, newly_assigned=unit)
    return True


def _remove_unit(st: State, unit: tuple[int, ...]) -> tuple[bool, dict[int, tuple[list[int], RouteEval]]]:
    """Remove ``unit`` from its route if the remaining route is still feasible. Returns (ok, undo-info)."""
    k = st.route_of(unit[0])
    if k is None:
        return False, {}
    seq = [i for i in st.routes[k] if i not in unit]
    ev = simulate_route(st.inst, k, seq)
    if not ev.ok:
        return False, {}
    undo = {k: (st.routes[k], st.evals[k])}
    st.apply({k: (seq, ev)}, newly_unassigned=unit)
    return True, undo


def _restore(st: State, undo: dict[int, tuple[list[int], RouteEval]], unit: tuple[int, ...]) -> None:
    st.apply(undo, newly_assigned=unit)


def local_search(st: State, rng: random.Random, deadline: float) -> int:
    """Relocate and swap until no improving move (or deadline). Returns number of improving moves."""
    moves = 0
    improved = True
    while improved and time.perf_counter() < deadline:
        improved = False
        for u in rng.sample(range(len(st.inst.units)), len(st.inst.units)):
            if time.perf_counter() > deadline:
                break
            unit = st.inst.units[u]
            if any(i in st.unassigned for i in unit):
                continue
            before = st.obj_cache
            ok, undo = _remove_unit(st, unit)
            if not ok:
                continue
            b = best_insertion(st, unit)
            if b is not None and b[0] < before - OPT_EPS:
                st.apply({b[1]: (b[2], b[3])}, newly_assigned=unit)
                moves += 1; improved = True
            else:
                _restore(st, undo, unit)
        # 2-opt (segment reversal) inside routes without pickup/delivery pairs
        for k, seq in enumerate(list(st.routes)):
            if len(seq) < 3 or any(i in st.inst.pair_delivery or i in st.inst.pair_pickup for i in seq):
                continue
            for i in range(len(seq) - 1):
                for j in range(i + 1, len(seq)):
                    cand = seq[:i] + seq[i:j + 1][::-1] + seq[j + 1:]
                    ev = simulate_route(st.inst, k, cand)
                    if ev.ok and st.total_with({k: ev}, 0.0) < st.obj_cache - OPT_EPS:
                        st.apply({k: (cand, ev)}); seq = cand; moves += 1; improved = True
        # swap two single orders on different routes
        singles = [(k, i) for k, r in enumerate(st.routes) for i in r if len(st.inst.units[st.inst.unit_of[i]]) == 1]
        rng.shuffle(singles)
        for (k1, i1), (k2, i2) in itertools.combinations(singles[:60], 2):
            if k1 == k2 or time.perf_counter() > deadline:
                continue
            if i1 not in st.routes[k1] or i2 not in st.routes[k2]:
                continue
            if k2 not in st.inst.eligible[i1] or k1 not in st.inst.eligible[i2]:
                continue
            s1 = [i2 if x == i1 else x for x in st.routes[k1]]
            s2 = [i1 if x == i2 else x for x in st.routes[k2]]
            e1, e2 = simulate_route(st.inst, k1, s1), simulate_route(st.inst, k2, s2)
            if e1.ok and e2.ok and st.total_with({k1: e1, k2: e2}, 0.0) < st.obj_cache - OPT_EPS:
                st.apply({k1: (s1, e1), k2: (s2, e2)}); moves += 1; improved = True
    return moves


def _related_units(inst: Instance, seed_unit: int, q: int, rng: random.Random) -> list[int]:
    """Shaw-style relatedness: nearest units (by travel minutes) to the seed, with a little randomness."""
    s_node = inst.node[inst.units[seed_unit][0]]
    ranked = sorted(range(len(inst.units)), key=lambda u: inst.min[s_node][inst.node[inst.units[u][0]]] + rng.uniform(0, 3.0))
    return ranked[:q]


def lns(st: State, rng: random.Random, deadline: float, max_iter: int, stall: int) -> tuple[State, int, str]:
    best = st.copy()
    it, since_improve = 0, 0
    n_units = len(st.inst.units)
    if n_units == 0:
        return best, 0, "stall"
    while time.perf_counter() < deadline:
        if it >= max_iter:
            return best, it, "iteration_limit"
        if since_improve >= stall:
            return best, it, "stall"
        it += 1
        cand = st.copy()
        q = rng.randint(2, max(3, min(12, n_units // 5 + 2)))
        seed_u = rng.randrange(n_units)
        pool = _related_units(st.inst, seed_u, q + 4, rng) if rng.random() < 0.7 else rng.sample(range(n_units), min(q, n_units))
        removed = []
        for u in pool[:q]:
            unit = st.inst.units[u]
            if any(i in cand.unassigned for i in unit):
                continue
            ok, _ = _remove_unit(cand, unit)
            if ok:
                removed.append(u)
        reinsert = removed + [u for u in range(n_units) if any(i in cand.unassigned for i in st.inst.units[u]) and u not in removed]
        rng.shuffle(reinsert)
        reinsert.sort(key=lambda u: st.inst.orders[st.inst.units[u][0]].window_end + rng.uniform(0, 30))
        construct(cand, reinsert, rng, noise=5.0 * rng.random())
        if cand.obj_cache < st.obj_cache - OPT_EPS or (abs(cand.obj_cache - st.obj_cache) <= OPT_EPS and rng.random() < 0.3):
            st = cand
        if st.obj_cache < best.obj_cache - OPT_EPS:
            best = st.copy(); since_improve = 0
        else:
            since_improve += 1
    return best, it, "time_limit"


def solve_native(inst: Instance) -> SolverResult:
    cfg = inst.cfg
    t0 = time.perf_counter()
    deadline = t0 + cfg.time_limit_s
    rng = random.Random(cfg.seed)
    notes: list[str] = []
    if not inst.orders or not inst.agents:
        st = State(inst)
        return SolverResult(st.routes, st.evals, st.unassigned, "INFEASIBLE" if inst.orders else "FEASIBLE", 0, time.perf_counter() - t0, st.obj_cache, stop_reason="trivial")
    # two construction orders; keep the better one
    orders_a = sorted(range(len(inst.units)), key=lambda u: (inst.orders[inst.units[u][0]].priority, inst.orders[inst.units[u][0]].window_end))
    orders_b = sorted(range(len(inst.units)), key=lambda u: (-len(inst.eligible[inst.units[u][0]]) * -1, inst.orders[inst.units[u][0]].window_start))
    best: State | None = None
    complete = True
    for order in (orders_a, orders_b):
        st = State(inst)
        if not construct(st, order, deadline=deadline, prune=CONSTRUCT_PRUNE):
            complete = False
        if best is None or st.obj_cache < best.obj_cache:
            best = st
        if time.perf_counter() - t0 > 0.12 * cfg.time_limit_s:  # a second construction is only worth it when the first was cheap
            break
    assert best is not None
    if not complete and not any(best.routes):
        return SolverResult(best.routes, best.evals, best.unassigned, "TIMEOUT_NO_SOLUTION", 0, time.perf_counter() - t0, best.obj_cache, stop_reason="time_limit_in_construction")
    st = best
    local_search(st, rng, min(deadline, t0 + LS_BUDGET_FRACTION * cfg.time_limit_s))
    st, iters, stop = lns(st, rng, deadline, cfg.max_iterations, cfg.stall_iterations)
    local_search(st, rng, max(deadline, time.perf_counter() + 0.05) if stop != "time_limit" else deadline)
    status = "BEST_FOUND" if (stop == "time_limit" or not complete) else "FEASIBLE"
    if not any(st.routes) and inst.orders:
        status = "INFEASIBLE" if stop != "time_limit" else "TIMEOUT_NO_SOLUTION"
    return SolverResult(st.routes, st.evals, st.unassigned, status, iters, time.perf_counter() - t0, st.obj_cache, stop_reason=stop, notes=notes)


# ------------------------------------------------------------------ exact enumeration (tiny instances)
def solve_exact(inst: Instance, max_evals: int = 400_000) -> SolverResult | None:
    """Enumerate every assignment + sequence. Returns None if the instance is too large (no proof possible).

    Proves optimality of the *encoded* objective (spec status PROVEN_OPTIMAL). Pickup/delivery pairs are not supported.
    """
    t0 = time.perf_counter()
    n, R = len(inst.orders), len(inst.agents)
    if inst.pair_delivery or n == 0 or R == 0 or n > 8:
        return None
    best: dict[str, Any] = {"obj": float("inf"), "routes": None, "evals": None}
    count = [0]
    routes: list[list[int]] = [[] for _ in range(R)]

    def rec(k: int, remaining: frozenset[int], evals: list[RouteEval]) -> bool:
        if k == R:
            un = set(remaining)
            obj = total_objective(inst, evals, un)
            if obj < best["obj"] - 1e-9:
                best.update(obj=obj, routes=[list(r) for r in routes], evals=list(evals))
            return True
        elig = [i for i in remaining if k in inst.eligible[i]]
        for size in range(len(elig) + 1):
            for subset in itertools.combinations(sorted(elig), size):
                for perm in itertools.permutations(subset):
                    count[0] += 1
                    if count[0] > max_evals:
                        return False
                    ev = simulate_route(inst, k, list(perm))
                    if not ev.ok:
                        continue
                    routes[k] = list(perm)
                    if not rec(k + 1, remaining - frozenset(perm), evals + [ev]):
                        return False
                    routes[k] = []
        return True

    if not rec(0, frozenset(range(n)), []):
        return None
    un = set(range(n)) - {i for r in best["routes"] for i in r}
    return SolverResult(best["routes"], best["evals"], un, "PROVEN_OPTIMAL", count[0], time.perf_counter() - t0, best["obj"], engine="exact-enumeration", stop_reason="enumerated")
