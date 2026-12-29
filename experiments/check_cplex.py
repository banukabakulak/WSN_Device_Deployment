"""Check that the CPLEX Python API is installed and has a full (not Community Edition) licence.

  python experiments/check_cplex.py
"""
import sys

try:
    import cplex
except ImportError:
    sys.exit("cplex is not importable: run setup.py of your CPLEX installation for this Python (see README).")
print("CPLEX Python API", cplex.__version__, "for Python", sys.version.split()[0])
c = cplex.Cplex()
c.set_results_stream(None)
c.set_log_stream(None)
n = 1500                       # Community Edition is limited to 1000 variables and 1000 constraints
c.variables.add(obj=[1.0] * n, lb=[0.0] * n, types="B" * n)
c.linear_constraints.add(lin_expr=[cplex.SparsePair([i], [1.0]) for i in range(n)], senses="G" * n, rhs=[1.0] * n)
try:
    c.solve()
    print("full licence: a", n, "x", n, "MIP was solved, objective", c.solution.get_objective_value())
except cplex.exceptions.CplexSolverError as e:
    sys.exit(f"CPLEX refused a {n}-variable model ({e}); this is the Community Edition. Use the CPLEX "
             "Python API of your full (academic) installation instead of the pip package.")
