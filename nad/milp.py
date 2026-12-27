"""A thin, solver-independent MILP layer with HiGHS and CPLEX back ends.

Expressions are dictionaries {variable index: coefficient}; a constant term is
kept under the key ``None``.  The model is assembled once and passed to the
solver in sparse form, which keeps model building fast for both back ends.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

INF = math.inf


def lin(*terms) -> Dict:
    """lin((coef, var), (coef, var), ..., const=...) -> expression dict."""
    e: Dict = {}
    for c, v in terms:
        add(e, v, c)
    return e


def add(e: Dict, v, c: float = 1.0) -> Dict:
    """In-place e += c * v, where v is a variable index, an expression or a constant (None)."""
    if c == 0:
        return e
    if isinstance(v, dict):
        for k, a in v.items():
            e[k] = e.get(k, 0.0) + c * a
    else:
        e[v] = e.get(v, 0.0) + c
    return e


def const(e: Dict, c: float) -> Dict:
    e[None] = e.get(None, 0.0) + c
    return e


@dataclass
class Result:
    status: str            # optimal | feasible | infeasible | timelimit_nosol | error
    obj: float
    bound: float
    gap: float
    time: float
    values: Optional[List[float]]
    nodes: int = 0

    @property
    def has_solution(self) -> bool:
        return self.values is not None


class Model:
    def __init__(self, name: str = "model"):
        self.name = name
        self.lb: List[float] = []
        self.ub: List[float] = []
        self.vtype: List[str] = []        # 'C', 'B', 'I'
        self.obj: List[float] = []
        self.vnames: List[str] = []
        self.rows: List = []              # (expr without const, lo, hi, name)
        self.obj_const = 0.0
        self.start: Optional[Dict[int, float]] = None

    # --------------------------------------------------------------
    def var(self, lb=0.0, ub=INF, vtype="C", obj=0.0, name="") -> int:
        if vtype == "B":
            lb, ub = max(lb, 0.0), min(ub, 1.0)
        self.lb.append(lb); self.ub.append(ub); self.vtype.append(vtype)
        self.obj.append(obj); self.vnames.append(name)
        return len(self.lb) - 1

    @property
    def nvars(self) -> int:
        return len(self.lb)

    def _row(self, e: Dict, lo: float, hi: float, name: str):
        c = e.get(None, 0.0)
        coefs = {k: a for k, a in e.items() if k is not None and a != 0}
        if not coefs:
            if lo - 1e-9 > c or c > hi + 1e-9:
                raise ValueError(f"constant constraint {name} is infeasible: {lo} <= {c} <= {hi}")
            return
        self.rows.append((coefs, lo - c, hi - c, name))

    def le(self, e: Dict, rhs: float = 0.0, name: str = ""):
        self._row(e, -INF, rhs, name)

    def ge(self, e: Dict, rhs: float = 0.0, name: str = ""):
        self._row(e, rhs, INF, name)

    def eq(self, e: Dict, rhs: float = 0.0, name: str = ""):
        self._row(e, rhs, rhs, name)

    def minimize(self, e: Dict):
        self.obj = [0.0] * self.nvars
        for k, a in e.items():
            if k is None:
                self.obj_const += a
            else:
                self.obj[k] += a

    def set_start(self, values: Dict[int, float]):
        self.start = values

    def value(self, values: List[float], e) -> float:
        if isinstance(e, dict):
            return sum(a * (values[k] if k is not None else 1.0) for k, a in e.items())
        return values[e]

    # --------------------------------------------------------------
    def solve(self, solver: str = "highs", time_limit: float = 300.0, gap: float = 1e-4,
              threads: int = 1, verbose: bool = False) -> Result:
        if solver == "highs":
            return self._solve_highs(time_limit, gap, threads, verbose)
        if solver == "cplex":
            return self._solve_cplex(time_limit, gap, threads, verbose)
        raise ValueError(solver)

    def _solve_highs(self, time_limit, gap, threads, verbose) -> Result:
        import highspy
        import numpy as np
        h = highspy.Highs()
        h.setOptionValue("output_flag", bool(verbose))
        h.setOptionValue("time_limit", float(time_limit))
        h.setOptionValue("mip_rel_gap", float(gap))
        h.setOptionValue("threads", int(threads))
        n = self.nvars
        lb = np.array([-highspy.kHighsInf if x == -INF else x for x in self.lb], dtype=float)
        ub = np.array([highspy.kHighsInf if x == INF else x for x in self.ub], dtype=float)
        h.addVars(n, lb, ub)
        h.changeColsCost(n, np.arange(n, dtype=np.int32), np.array(self.obj, dtype=float))
        ints = [k for k, t in enumerate(self.vtype) if t in "BI"]
        if ints:
            h.changeColsIntegrality(len(ints), np.array(ints, dtype=np.int32),
                                    np.array([highspy.HighsVarType.kInteger] * len(ints)))
        m = len(self.rows)
        lo = np.empty(m); hi = np.empty(m); starts = np.empty(m, dtype=np.int32)
        idx = []; val = []
        for r, (coefs, l, u, _) in enumerate(self.rows):
            lo[r] = -highspy.kHighsInf if l == -INF else l
            hi[r] = highspy.kHighsInf if u == INF else u
            starts[r] = len(idx)
            idx.extend(coefs.keys()); val.extend(coefs.values())
        h.addRows(m, lo, hi, len(idx), starts, np.array(idx, dtype=np.int32), np.array(val, dtype=float))
        if self.start is not None:
            sol = highspy.HighsSolution()
            col = [0.0] * n
            for k, v in self.start.items():
                col[k] = v
            sol.col_value = col
            sol.value_valid = True
            h.setSolution(sol)
        t0 = time.time()
        h.run()
        dt = time.time() - t0
        ms = h.getModelStatus()
        info = h.getInfo()
        status_map = {highspy.HighsModelStatus.kOptimal: "optimal",
                      highspy.HighsModelStatus.kInfeasible: "infeasible",
                      highspy.HighsModelStatus.kTimeLimit: "timelimit"}
        st = status_map.get(ms, str(ms))
        has = info.primal_solution_status == 2
        vals = list(h.getSolution().col_value) if has else None
        obj = info.objective_function_value + self.obj_const if has else INF
        bound = getattr(info, "mip_dual_bound", -INF)
        if not ints:
            bound = obj
        bound = bound + self.obj_const if bound not in (INF, -INF) else bound
        if st == "timelimit":
            st = "feasible" if has else "timelimit_nosol"
        g = (obj - bound) / max(abs(obj), 1e-9) if has and bound > -INF else INF
        return Result(st, obj, bound, max(g, 0.0) if g != INF else g, dt, vals,
                      int(getattr(info, "mip_node_count", 0)))

    def _solve_cplex(self, time_limit, gap, threads, verbose) -> Result:
        import cplex
        c = cplex.Cplex()
        if not verbose:
            c.set_log_stream(None); c.set_results_stream(None); c.set_warning_stream(None)
        c.parameters.timelimit.set(float(time_limit))
        c.parameters.mip.tolerances.mipgap.set(float(gap))
        c.parameters.threads.set(int(threads))
        c.objective.set_sense(c.objective.sense.minimize)
        ub = [cplex.infinity if x == INF else x for x in self.ub]
        lb = [-cplex.infinity if x == -INF else x for x in self.lb]
        has_int = any(t in "BI" for t in self.vtype)
        c.variables.add(obj=self.obj, lb=lb, ub=ub, types="".join(self.vtype) if has_int else "")
        lin_expr, senses, rhs, rng = [], [], [], []
        for coefs, l, u, _ in self.rows:
            lin_expr.append(cplex.SparsePair(ind=list(coefs.keys()), val=list(coefs.values())))
            if l == -INF:
                senses.append("L"); rhs.append(u); rng.append(0.0)
            elif u == INF:
                senses.append("G"); rhs.append(l); rng.append(0.0)
            elif l == u:
                senses.append("E"); rhs.append(l); rng.append(0.0)
            else:
                senses.append("R"); rhs.append(l); rng.append(u - l)
        c.linear_constraints.add(lin_expr=lin_expr, senses=senses, rhs=rhs, range_values=rng)
        if self.start is not None and has_int:
            ks = list(self.start.keys())
            c.MIP_starts.add(cplex.SparsePair(ind=ks, val=[self.start[k] for k in ks]),
                             c.MIP_starts.effort_level.solve_MIP)
        t0 = time.time()
        try:
            c.solve()
        except cplex.exceptions.CplexError as e:  # e.g. community-edition size limit
            return Result("error: " + str(e)[:80], INF, -INF, INF, time.time() - t0, None)
        dt = time.time() - t0
        sol = c.solution
        stc = sol.get_status()
        try:
            vals = sol.get_values(); obj = sol.get_objective_value() + self.obj_const
        except cplex.exceptions.CplexError:
            vals, obj = None, INF
        if has_int:
            try:
                bound = sol.MIP.get_best_objective() + self.obj_const
            except cplex.exceptions.CplexError:
                bound = -INF
            nodes = sol.progress.get_num_nodes_processed()
        else:
            bound, nodes = obj, 0
        s = sol.get_status_string(stc).lower()
        if vals is None:
            st = "infeasible" if "infeasible" in s else "timelimit_nosol"
        elif "optimal" in s and "tolerance" not in s or stc in (101, 102, 1):
            st = "optimal"
        else:
            st = "feasible"
        g = (obj - bound) / max(abs(obj), 1e-9) if vals is not None and bound > -INF else INF
        return Result(st, obj, bound, max(g, 0.0) if g != INF else g, dt, vals, nodes)
