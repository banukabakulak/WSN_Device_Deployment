"""Regression tests on the illustrative instance D (run: python -m pytest tests)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nad.cnad import solve_cnad      # noqa: E402
from nad.denad import solve_denad    # noqa: E402
from nad.design import check         # noqa: E402
from nad.greedy import solve_greedy  # noqa: E402
from nad.instance import generate    # noqa: E402


def test_methods_feasible_and_ordered():
    inst = generate("demo", 15, 2)
    g, d = solve_greedy(inst), solve_denad(inst, "highs", 60)
    res, c, _ = solve_cnad(inst, "highs", 120)
    for x in (g, d, c):
        assert check(inst, x)["feasible"]
    assert check(inst, c)["cost"] <= min(check(inst, g)["cost"], check(inst, d)["cost"]) + 1e-6


def test_redundancy():
    inst = generate("demo", 15, 1, lam=2, gamma=2)
    assert check(inst, solve_greedy(inst))["feasible"]
    assert check(inst, solve_denad(inst, "highs", 60))["feasible"]
