"""Hand-checked cases: a shortage that FCFS handles badly, feasibility of CP-SAT output, and
realized execution order."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shortage import allocate  # noqa: E402
from shortage.sim import W  # noqa: E402


def flat(inv):
    return [[inv] * (W + 1) for _ in range(2)]


def test_fcfs_takes_first_arrival_even_if_worse():
    # component 0 has 10 units; order 0 needs 10 and is due late, order 1 needs 10 and is due early.
    orders = [{"due": 10, "q": {0: 10}}, {"due": 2, "q": {0: 10}}]
    assert allocate.fcfs(orders, flat(10)) == [0]


def test_cpsat_picks_the_two_orders_that_fit():
    # 10 units: a big late order (needs 10) versus two small early orders that together fit.
    orders = [{"due": 10, "q": {0: 10}}, {"due": 2, "q": {0: 4}}, {"due": 3, "q": {0: 4}}]
    got = allocate.cpsat(orders, flat(10))
    assert sorted(got) == [1, 2]


def test_cpsat_respects_cumulative_supply():
    # both due week 3, but only 6 units have arrived by week 3 (12 by week 4): only one can kit on time
    orders = [{"due": 3, "q": {0: 6}}, {"due": 3, "q": {0: 6}}]
    S = [[0, 0, 6, 6, 12, 12] + [12] * (W - 5), [0] * (W + 1)]
    assert len(allocate.cpsat(orders, S)) == 1


def test_realized_execution_is_earliest_due_first():
    orders = [{"due": 9, "q": {0: 5}}, {"due": 2, "q": {0: 5}}]
    S_real = [[5] * (W + 1), [0] * (W + 1)]  # only 5 units ever arrive
    assert allocate.realized_on_time(orders, [0, 1], S_real) == {1}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
