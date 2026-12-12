"""1,000 shortage scenarios, three allocation arms, scored by missed build dates under realized supply.
  fcfs        first-come allocation on the planned supply (no risk model)
  cpsat       CP-SAT on the planned supply with no risk haircut
  cpsat_risk  CP-SAT on planned supply with the scikit-learn late-delivery haircut
Missed build dates = orders rejected at planning + accepted orders that miss their due week in execution."""
import csv
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shortage import allocate, risk  # noqa: E402
from shortage.sim import make_scenario, supply_plan, supply_real  # noqa: E402

N = 1000


def missed(orders, accepted, S_real):
    on_time = allocate.realized_on_time(orders, accepted, S_real)
    return len(orders) - len(on_time)


def main():
    model = risk.train(random.Random(999))
    rng = random.Random(42)
    rows = []
    t0 = time.perf_counter()
    for s in range(N):
        scn = make_scenario(rng)
        S_real = supply_real(scn)
        S_plain = supply_plan(scn)
        S_risk = supply_plan(scn, risk.p_hat_fn(model, scn))
        o = scn["orders"]
        acc_fcfs = allocate.fcfs(o, S_plain)
        acc_cp = allocate.cpsat(o, S_plain)
        acc_risk = allocate.cpsat(o, S_risk)
        rows.append({
            "scenario": s,
            "orders": len(o),
            "missed_fcfs": missed(o, acc_fcfs, S_real),
            "missed_cpsat": missed(o, acc_cp, S_real),
            "missed_cpsat_risk": missed(o, acc_risk, S_real),
        })
    elapsed = time.perf_counter() - t0
    tot = {k: sum(r[k] for r in rows) for k in ("orders", "missed_fcfs", "missed_cpsat", "missed_cpsat_risk")}
    red = lambda a, b: (a - b) / a if a else 0.0  # noqa: E731
    summary = {
        "scenarios": N,
        "total_orders": tot["orders"],
        "missed_fcfs": tot["missed_fcfs"],
        "missed_cpsat": tot["missed_cpsat"],
        "missed_cpsat_risk": tot["missed_cpsat_risk"],
        "reduction_cpsat_vs_fcfs": round(red(tot["missed_fcfs"], tot["missed_cpsat"]), 4),
        "reduction_cpsat_risk_vs_fcfs": round(red(tot["missed_fcfs"], tot["missed_cpsat_risk"]), 4),
        "scenarios_risk_better_than_fcfs": sum(r["missed_cpsat_risk"] < r["missed_fcfs"] for r in rows),
        "scenarios_risk_worse_than_fcfs": sum(r["missed_cpsat_risk"] > r["missed_fcfs"] for r in rows),
        "solve_and_score_seconds": round(elapsed, 1),
    }
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(ROOT / "results" / "scenarios.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = ["FCFS", "CP-SAT", "CP-SAT + risk"]
    vals = [tot["missed_fcfs"], tot["missed_cpsat"], tot["missed_cpsat_risk"]]
    ax.bar(labels, vals, color=["#888", "#3b7", "#27a"])
    ax.set_ylabel(f"missed build dates (of {tot['orders']})")
    ax.set_title(f"{N} simulated scenarios")
    plt.tight_layout()
    plt.savefig(ROOT / "results" / "missed_dates.png", dpi=110)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
