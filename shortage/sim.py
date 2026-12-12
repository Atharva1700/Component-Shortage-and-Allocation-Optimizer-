"""Scenario generator. A component has an inventory, a few scheduled deliveries, and a supplier whose
reliability drives the probability each delivery is late (1-3 weeks). Build orders arrive in a sequence,
each with a due week and a bill of component quantities. Realized late probabilities are hidden from
the planner; the risk model sees only supplier features."""
import math

W = 12  # planning horizon, weeks


def _sigmoid(x):
    return 1 / (1 + math.exp(-x))


def late_prob(sup, lead_wk, region):
    return _sigmoid(-1.5 + 2.5 * (1 - sup) + 0.3 * lead_wk / 6 + 0.4 * (region == 2))


def make_scenario(rng, n_comp=25, n_orders=30):
    comps = []
    for c in range(n_comp):
        sup = rng.random()
        lead = rng.randint(1, 6)
        region = rng.randint(0, 2)
        inv = rng.randint(0, 30)
        deliveries = []
        for _ in range(rng.randint(1, 3)):
            t = rng.randint(1, W)
            qty = rng.randint(20, 60)
            feats = (sup, lead, region, qty / 60, t / W)
            p = late_prob(sup, lead, region)
            late = rng.random() < p
            delay = rng.randint(1, 3) if late else 0
            deliveries.append({"t": t, "qty": qty, "feats": feats, "late": late, "delay": delay})
        comps.append({"inv": inv, "deliveries": deliveries})
    orders = []
    for _ in range(n_orders):
        k = rng.randint(3, 7)
        parts = {c: rng.randint(1, 6) for c in rng.sample(range(n_comp), k)}
        orders.append({"due": rng.randint(2, W), "q": parts})
    return {"comps": comps, "orders": orders}


def supply_plan(scn, p_hat=None):
    """Cumulative planned supply S[c][T] for T=1..W. p_hat(c, delivery_index) gives the risk-adjusted
    on-time probability; None means no haircut (trusts the schedule)."""
    S = []
    for c, comp in enumerate(scn["comps"]):
        row = [0.0] * (W + 1)
        for T in range(1, W + 1):
            v = comp["inv"]
            for j, d in enumerate(comp["deliveries"]):
                # expected value: on-time share arrives at t; the late share arrives ~2 weeks later
                # (mean of the 1-3 week delay), so it is shifted, not dropped
                p = 0.0 if p_hat is None else p_hat(c, j)
                if d["t"] <= T:
                    v += d["qty"] * (1.0 - p)
                if d["t"] + 2 <= T:
                    v += d["qty"] * p
            row[T] = v
        S.append(row)
    return S


def supply_real(scn):
    S = []
    for comp in scn["comps"]:
        row = [0.0] * (W + 1)
        for T in range(1, W + 1):
            v = comp["inv"]
            for d in comp["deliveries"]:
                if d["t"] + d["delay"] <= T:
                    v += d["qty"]
            row[T] = v
        S.append(row)
    return S
