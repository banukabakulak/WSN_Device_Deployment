"""Experiment driver for Sec. V of the article.

Examples (CPLEX, as in the article; replace by --solver highs without CPLEX):
  python experiments/run.py compare  --sizes S40 S60 S80 M100 M150 M200 L200 L250 L300 --seeds 0-9 --budget 300 --solver cplex
  python experiments/run.py tradeoff --instance M150 --seed 0 --solver cplex
  python experiments/run.py failures --instance M150 --seed 0 --solver cplex
  python experiments/run.py highrate --instance S60 --seeds 0-4 --solver cplex
  python experiments/run.py demo --solver cplex
Every run appends one JSON line to results/<experiment>.jsonl and is skipped if
it is already there, so interrupted campaigns can simply be restarted.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nad.cnad import solve_cnad                      # noqa: E402
from nad.denad import solve_denad                    # noqa: E402
from nad.design import Design, Node, check           # noqa: E402
from nad.failures import run_all                     # noqa: E402
from nad.greedy import solve_greedy                  # noqa: E402
from nad.instance import generate                    # noqa: E402
from nad.params import default_params                # noqa: E402

RES = os.path.join(os.path.dirname(__file__), "..", "results")


def parse_seeds(s):
    out = []
    for part in s:
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def split(name):
    size = "demo" if name.startswith("D") else name[0]
    N = 15 if name == "D" else int(name[1:])
    return size, N


def done_keys(path):
    keys = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                keys.add(json.loads(line)["key"])
            except Exception:
                pass
    return keys


def dump_design(d: Design):
    if d is None or not d.nodes:
        return None
    return {"nodes": {str(j): [sorted(n.sensors), n.trx, n.mem, n.bat] for j, n in d.nodes.items()},
            "routers": sorted(d.routers), "gateways": sorted(d.gateways),
            "parent": [[list(v), list(w)] for v, w in d.parent.items()]}


def load_design(x) -> Design:
    nodes = {int(j): Node(set(s), t, m, b) for j, (s, t, m, b) in x["nodes"].items()}
    return Design(nodes, set(x["routers"]), set(x["gateways"]),
                  {tuple(v): tuple(w) for v, w in x["parent"]})


def record(path, key, inst, method, d, extra=None):
    row = {"key": key, "instance": inst.name, "N": inst.N, "method": method,
           "delta": inst.delta, "lam": inst.lam, "gamma": inst.gamma, "eps": inst.eps}
    if d is not None and d.nodes:
        c = check(inst, d)
        row.update(feasible=c["feasible"], cost=c["cost"], violations=c["violations"][:5],
                   n_nodes=c["n_nodes"], n_routers=c["n_routers"], n_gateways=c["n_gateways"],
                   avg_hops=c["avg_hops"], max_hops=c["max_hops"], max_util=c["max_util"],
                   avg_util=c["avg_util"], min_life=c["min_life_periods"],
                   breakdown=d.breakdown(inst), time=d.info.get("time"), status=d.info.get("status"),
                   bound=d.info.get("bound"), gap_solver=d.info.get("gap"), profile=d.info.get("profile"),
                   passes=d.info.get("passes"), design=dump_design(d))
    else:
        row.update(feasible=False, cost=None, time=(d.info.get("time") if d is not None else None),
                   reason=(d.info.get("infeasible") if d is not None else "no design"))
    if extra:
        row.update(extra)
    with open(path, "a") as f:
        f.write(json.dumps(row, default=float) + "\n")
    print(f"{key}: {method} feasible={row.get('feasible')} cost={row.get('cost')} time={row.get('time')}", flush=True)
    return row


# ---------------------------------------------------------------------------------------
def safe_solve(meth, inst, a):
    """DeNAD or Greedy; an unexpected exception is logged and recorded as 'no design' instead of
    stopping the whole job."""
    import traceback
    try:
        return solve_denad(inst, a.solver, a.budget) if meth == "DeNAD" else solve_greedy(inst)
    except Exception:
        traceback.print_exc()
        return None


def filter_done(path, done, a):
    """--redo: recompute all runs of these methods; --redo-failed: recompute runs of these methods
    that gave no design.  New lines supersede old ones (report.py keeps the last line per key)."""
    if a.redo:
        done = {k for k in done if k.split("|")[1] not in a.redo}
    if a.redo_failed and os.path.exists(path):
        last = {}
        for line in open(path):
            r = json.loads(line)
            last[r["key"]] = r
        done = {k for k in done if not (k.split("|")[1] in a.redo_failed and not last[k].get("design"))}
    return done


def stored_design(path, key):
    """Design of a finished run (used as warm start when only CNAD-WS is redone)."""
    d = None
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if r.get("key") == key and r.get("design"):
                d = load_design(r["design"])
    return d


def stored_infeasible(path, key):
    for line in open(path):
        r = json.loads(line)
        if r.get("key") == key:
            return not r.get("design")
    return False


def run_compare(a):
    path = os.path.join(RES, a.out or "compare.jsonl")
    done = done_keys(path)
    done = filter_done(path, done, a)
    for name in a.sizes:
        size, N = split(name)
        for seed in parse_seeds(a.seeds):
            inst = generate(size, N, seed)
            base = f"{inst.name}"
            if f"{base}|Greedy" not in done:
                record(path, f"{base}|Greedy", inst, "Greedy", solve_greedy(inst, time_limit=a.budget))
            dn = stored_design(path, f"{base}|DeNAD") if f"{base}|DeNAD" in done else None
            if f"{base}|DeNAD" not in done or (f"{base}|CNAD-WS" not in done and dn is None
                                                 and not stored_infeasible(path, f"{base}|DeNAD")):
                dn = solve_denad(inst, a.solver, a.budget, threads=a.threads) if "threads" in solve_denad.__code__.co_varnames \
                    else solve_denad(inst, a.solver, a.budget)
                if f"{base}|DeNAD" not in done:
                    record(path, f"{base}|DeNAD", inst, "DeNAD", dn)
            if f"{base}|CNAD" not in done:
                res, d, model = solve_cnad(inst, a.solver, a.budget, threads=a.threads)
                record(path, f"{base}|CNAD", inst, "CNAD", d,
                       {"bound": res.bound, "status": res.status, "time": res.time,
                        "nvars": model.m.nvars, "nrows": len(model.m.rows)})
            if f"{base}|CNAD-WS" not in done:
                res, d, model = solve_cnad(inst, a.solver, a.budget, warm=dn if dn else None, threads=a.threads)
                record(path, f"{base}|CNAD-WS", inst, "CNAD-WS", d,
                       {"bound": res.bound, "status": res.status, "time": res.time})


def run_tradeoff(a):
    path = os.path.join(RES, a.out or "tradeoff.jsonl")
    done = done_keys(path)
    done = filter_done(path, done, a)
    size, N = split(a.instance)
    grid = [(lam, gam, 5, 1.0) for lam, gam in ((1, 1), (2, 2), (2, 1), (3, 3))] + \
           [(1, 1, dl, 1.0) for dl in (3, 4, 7)] + [(1, 1, 5, e) for e in (0.25, 0.5)]
    for seed in parse_seeds(a.seeds):
        for lam, gam, dl, eps in grid:
            inst = generate(size, N, seed, delta=dl, lam=lam, gamma=gam, eps=eps)
            for meth in a.methods:
                key = f"{inst.name}|{meth}|lam{lam}g{gam}d{dl}e{eps}"
                if key in done:
                    continue
                d = safe_solve(meth, inst, a)
                I = d.relayed(inst) if d is not None and d.nodes else {}
                extra = {"mean_relayed": (sum(I.values()) / max(1, len(I))) if I else None}
                record(path, key, inst, meth, d, extra)


def run_failures(a):
    path = os.path.join(RES, a.out or "failures.jsonl")
    done = done_keys(path)
    done = filter_done(path, done, a)
    size, N = split(a.instance)
    for seed in parse_seeds(a.seeds):
        for lam, gam in ((1, 1), (2, 2), (2, 1)):
            inst = generate(size, N, seed, lam=lam, gamma=gam)
            for meth in a.methods:
                key = f"{inst.name}|{meth}|lam{lam}g{gam}"
                if key in done:
                    continue
                d = safe_solve(meth, inst, a)
                extra = {}
                if d is not None and d.nodes:
                    inst1 = generate(size, N, seed, lam=lam, gamma=gam)
                    extra["failures"] = run_all(inst1, d, trials=a.trials)
                record(path, key, inst, meth, d, extra)


def run_highrate(a):
    path = os.path.join(RES, a.out or "highrate.jsonl")
    done = done_keys(path)
    done = filter_done(path, done, a)
    size, N = split(a.instance)
    for seed in parse_seeds(a.seeds):
        for scale in (1, 10, 30, 100, 150, 200, 300):
            params = default_params(payload_scale=scale)
            inst = generate(size, N, seed, params=params)
            for meth in a.methods:
                key = f"{inst.name}|{meth}|x{scale}"
                if key in done:
                    continue
                d = safe_solve(meth, inst, a)
                extra = {"scale": scale}
                if d is not None and d.nodes:
                    p = inst.params
                    I = d.relayed(inst)
                    mem = max((d.h_tilde(inst, (j, "n")) + I.get((j, "n"), 0)) /
                              sum(p.memories[m][1] * u for m, u in nd.mem.items()) for j, nd in d.nodes.items())
                    extra.update(mem_util=mem,
                                 mem_units=sum(sum(nd.mem.values()) for nd in d.nodes.values()),
                                 bat_units=sum(sum(nd.bat.values()) for nd in d.nodes.values()),
                                 trx_mix={t: sum(nd.trx == t for nd in d.nodes.values()) for t in inst.T})
                record(path, key, inst, meth, d, extra)


def run_demo(a):
    path = os.path.join(RES, a.out or "demo.jsonl")
    done = done_keys(path)
    inst = generate("demo", 15, a.demo_seed)
    if "D|Greedy" not in done:
        record(path, "D|Greedy", inst, "Greedy", solve_greedy(inst))
    dn = solve_denad(inst, a.solver, a.budget)
    if "D|DeNAD" not in done:
        record(path, "D|DeNAD", inst, "DeNAD", dn)
    if "D|CNAD" not in done:
        res, d, _ = solve_cnad(inst, a.solver, a.budget, threads=a.threads)
        record(path, "D|CNAD", inst, "CNAD", d, {"bound": res.bound, "status": res.status, "time": res.time})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["compare", "tradeoff", "failures", "highrate", "demo"])
    ap.add_argument("--solver", default="highs", choices=["highs", "cplex"])
    ap.add_argument("--budget", type=float, default=300.0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--sizes", nargs="+", default=["S40"])
    ap.add_argument("--instance", default="M150")
    ap.add_argument("--seeds", nargs="+", default=["0"])
    ap.add_argument("--methods", nargs="+", default=["DeNAD", "Greedy"])
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--demo-seed", type=int, default=2)
    ap.add_argument("--out", default=None)
    ap.add_argument("--redo", nargs="*", default=[], help="compare: methods to recompute, e.g. CNAD CNAD-WS")
    ap.add_argument("--redo-failed", nargs="*", default=[], help="compare: recompute failed runs of these methods")
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    {"compare": run_compare, "tradeoff": run_tradeoff, "failures": run_failures,
     "highrate": run_highrate, "demo": run_demo}[a.experiment](a)


if __name__ == "__main__":
    main()
