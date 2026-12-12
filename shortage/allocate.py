"""Allocation of build orders to supply.

Feasibility of a set of accepted orders: for every component c and every week T, the quantity required by
accepted orders due by T must not exceed supply available by T. This is necessary and sufficient for
kitting each order by its due week.
"""
from ortools.sat.python import cp_model

from shortage.sim import W


def fcfs(orders, S):
    """First-come, first-served: accept an order in arrival order if it still fits."""
    used = {}  # (c, T) -> quantity committed to orders due by T
    accepted = []
    for i, o in enumerate(orders):
        ok = all(
            used.get((c, T), 0) + q <= S[c][T]
            for c, q in o["q"].items()
            for T in range(o["due"], W + 1)
        )
        if ok:
            accepted.append(i)
            for c, q in o["q"].items():
                for T in range(o["due"], W + 1):
                    used[(c, T)] = used.get((c, T), 0) + q
    return accepted


def cpsat(orders, S, time_limit=5.0):
    """Maximise the number of orders kitted on time under the planned supply."""
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{i}") for i in range(len(orders))]
    comps = sorted({c for o in orders for c in o["q"]})
    for c in comps:
        for T in range(1, W + 1):
            terms = [o["q"][c] * x[i] for i, o in enumerate(orders) if c in o["q"] and o["due"] <= T]
            if terms:
                m.Add(sum(terms) <= int(S[c][T]))
    m.Maximize(sum(x))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = 1
    status = solver.Solve(m)
    assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE), status
    return [i for i in range(len(orders)) if solver.Value(x[i])]


def realized_on_time(orders, accepted, S_real):
    """Execute accepted orders earliest-due-first against the supply that actually arrives.
    Returns the set of accepted orders that kit on time."""
    used, ok_set = {}, set()
    for i in sorted(accepted, key=lambda i: (orders[i]["due"], i)):
        o = orders[i]
        fits = all(
            used.get((c, T), 0) + q <= S_real[c][T]
            for c, q in o["q"].items()
            for T in range(o["due"], W + 1)
        )
        if fits:
            ok_set.add(i)
            for c, q in o["q"].items():
                for T in range(o["due"], W + 1):
                    used[(c, T)] = used.get((c, T), 0) + q
    return ok_set
