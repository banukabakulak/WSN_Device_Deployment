"""DeNAD: sequential fix-and-optimize heuristic with verification and repair
(Supplementary Sec. S-III)."""
from __future__ import annotations

import itertools
import math
import time
from typing import Dict, Optional, Set, Tuple

from .cnad import NADModel
from .design import Design, Node, check, disjoint_routes, unreachable_sources, repair_cuts, redundancy_deficient
from .instance import Instance
from .milp import Model, add, const, lin
import networkx as nx


# ---------------------------------------------------------------- GD
def stage_gd(inst: Instance, solver, tl) -> Optional[Set[int]]:
    m = Model("GD")
    x = {j: m.var(vtype="B") for j in range(inst.N)}
    for i in range(inst.N):
        m.ge(lin(*((1, x[j]) for j in range(inst.N) if inst.q_k["g"][j, i])), inst.f_g[i])
    m.minimize(lin(*((inst.params.std("g")["cost"], x[j]) for j in x)))
    r = m.solve(solver, tl)
    if not r.has_solution:
        return None
    return {j for j in x if r.values[x[j]] > 0.5}


# ---------------------------------------------------------------- SD
def stage_sd(inst: Instance, gws: Set[int], solver, tl) -> Optional[Dict[int, Set[str]]]:
    p, N = inst.params, inst.N
    m = Model("SD")
    xn = {j: m.var(vtype="B") for j in range(N)}
    s = {(j, t): m.var(vtype="B") for j in range(N) for t in inst.S}
    for j in range(N):
        for t in inst.S:
            m.le(lin((1, s[j, t]), (-1, xn[j])))
        m.le(lin((1, xn[j]), *((-1, s[j, t]) for t in inst.S)))
        m.le(lin(*((1, s[j, t]) for t in inst.S)), p.P)
        m.le(lin(*((p.sensor(t)["volume"], s[j, t]) for t in inst.S), (-p.V_bar, xn[j])))
    for i in range(N):
        for si, t in enumerate(inst.S):
            if inst.f_s[i, si]:
                m.ge(lin(*((1, s[j, t]) for j in range(N) if inst.p_s[t][j, i])), inst.f_s[i, si])
    for j in inst.actuators:   # (S85)
        e = lin(*((1, xn[i]) for i in range(N) if inst.q_k["a"][j, i]))
        c = sum(1 for i in gws if inst.q_k["a"][j, i])
        npts = sum(1 for i in range(N) if inst.q_k["a"][j, i])
        m.ge(e, min(inst.lam, npts) - c)
    obj = lin(*((p.c_p, xn[j]) for j in range(N)))
    for (j, t), v in s.items():
        add(obj, v, p.sensor(t)["cost"])
    m.minimize(obj)
    r = m.solve(solver, tl)
    if not r.has_solution:
        return None
    return {j: {t for t in inst.S if r.values[s[j, t]] > 0.5} for j in range(N) if r.values[xn[j]] > 0.5}


# ---------------------------------------------------------------- NTD
def stage_ntd(inst: Instance, sens: Dict[int, Set[str]], gws: Set[int], cuts: Set[Tuple[int, str]],
              solver, tl) -> Optional[Dict[int, str]]:
    p, N = inst.params, inst.N
    m = Model("NTD")
    ht = {j: p.packetize(sum(p.sensor(s)["h"] for s in sens[j])) for j in sens}
    mu = {j: p.mu_n + sum(p.sensor(s)["mu"] for s in sens[j]) for j in sens}
    t = {(j, k): m.var(vtype="B") for j in sens for k in inst.T if (j, k) not in cuts}
    act_h = p.std("a")["h_tilde"]
    for j in sens:
        m.eq(lin(*((1, t[j, k]) for k in inst.T if (j, k) in t)), 1)            # (S88)
        e = {}                                                                 # (S89)
        nbs = {k: sum(inst.q_t[k][j, i] for i in sens if i != j) + sum(inst.q_t[k][j, i] for i in gws) for k in inst.T}
        for k in inst.T:
            if (j, k) in t:
                add(e, t[j, k], nbs[k])
        m.ge(e, min(inst.lam, max(nbs.values())))
        e = {}                                                                 # (S90) with I^est (S86)
        for i in sens:
            if i == j:
                continue
            for k in inst.T:
                if (i, k) in t and inst.q_t[k][i, j]:
                    add(e, t[i, k], 2 * ht[i])
        const(e, ht[j] + mu[j] + 2 * (sum(act_h for i in inst.actuators if inst.q_k["a"][i, j])
                                      + inst.lam * p.std("r")["h_tilde"]))
        for k in inst.T:
            if (j, k) in t:
                add(e, t[j, k], -p.trx(k)["kappa"])
        m.le(e, 0)
    m.minimize(lin(*((p.trx(k)["cost"], v) for (j, k), v in t.items())))
    r = m.solve(solver, tl)
    if not r.has_solution:
        return None
    return {j: next(k for k in inst.T if (j, k) in t and r.values[t[j, k]] > 0.5) for j in sens}


# ---------------------------------------------------------------- NMD / NBD (exact per node)
def cheapest_mix(models: Dict[str, Tuple[float, float]], req: float, units: int, eta: int = 3):
    """Cheapest unit vector with sum <= units and capacity >= req.  Exact enumeration
    if units <= eta, otherwise cheapest single model (greedy mode of G-NMD/G-NBD)."""
    names = list(models)
    best = None
    if units <= eta:
        for total in range(1, units + 1):
            for combo in itertools.combinations_with_replacement(names, total):
                cap = sum(models[n][1] for n in combo)
                if cap + 1e-9 >= req:
                    cost = sum(models[n][0] for n in combo)
                    if best is None or cost < best[0] - 1e-9 or (abs(cost - best[0]) < 1e-9 and cap > best[1]):
                        cnt = {}
                        for n in combo:
                            cnt[n] = cnt.get(n, 0) + 1
                        best = (cost, cap, cnt)
    else:
        for n in names:
            u = max(1, math.ceil(req / models[n][1] - 1e-12))
            if u <= units:
                cost = u * models[n][0]
                if best is None or cost < best[0] - 1e-9:
                    best = (cost, u * models[n][1], {n: u})
    return None if best is None else best[2]


def size_memory_batteries(inst: Instance, d: Design, eta: int = 3) -> bool:
    p = inst.params
    I = d.relayed(inst)
    ok = True
    for j, nd in d.nodes.items():
        v = (j, "n")
        req_m = d.h_tilde(inst, v) + I.get(v, 0.0)
        mem = cheapest_mix(p.memories, req_m, p.C, eta)
        req_b = p.L * d.charge_per_period(inst, v, I.get(v, 0.0))
        bat = cheapest_mix(p.batteries, req_b, p.D, eta)
        if mem is None or bat is None:
            ok = False
            d.info.setdefault("hw_fail", []).append(j)
            mem = mem or {max(p.memories, key=lambda q: p.memories[q][1]): p.C}
            bat = bat or {max(p.batteries, key=lambda q: p.batteries[q][1]): p.D}
        nd.mem, nd.bat = mem, bat
    return ok


def vertex_cut(inst: Instance, d_fixed: Design, routers_val: Dict[int, float], o):
    """Minimum vertex cut separating source o from the gateways in the candidate graph
    (fixed nodes and gateways, a router slot at every point) with capacities 1 for fixed
    relays, x_r for router slots and gamma for gateways.  Returns (value, router slots, fixed part)."""
    p = inst.params
    H = nx.DiGraph()
    sink = ("SINK",)
    rel = [(j, "n") for j in d_fixed.nodes] + [(j, "r") for j in range(inst.N)]
    cap = {}
    for w in rel:
        if w == o:
            continue
        c = 1.0 if w[1] == "n" else routers_val.get(w[0], 0.0)
        H.add_edge((w, "in"), (w, "out"), capacity=c)
        cap[w] = c
    for g in d_fixed.gateways:
        H.add_edge(((g, "g"), "in"), sink, capacity=float(inst.gamma))
    def rng(x):
        return p.trx(d_fixed.nodes[x[0]].trx)["range"] if x[1] == "n" else p.std(x[1])["range"]
    targets = [w for w in rel if w != o] + [(g, "g") for g in d_fixed.gateways]
    for x in [o] + [w for w in rel if w != o]:
        a = (x, "src") if x == o else (x, "out")
        for w in targets:
            if w != x and inst.dist[x[0], w[0]] <= rng(x) + 1e-9:
                H.add_edge(a, (w, "in"), capacity=float("inf"))
    if (o, "src") not in H:
        return 0.0, set(), 0.0
    val, (S, T) = nx.minimum_cut(H, (o, "src"), sink)
    slots, fixed = set(), 0.0
    for w in rel:
        if w != o and (w, "in") in S and (w, "out") in T:
            if w[1] == "r":
                slots.add(w[0])
            else:
                fixed += 1.0
    for g in d_fixed.gateways:
        if ((g, "g"), "in") in S:
            fixed += inst.gamma
    return val, slots, fixed


def stage_rd(inst: Instance, partial: Design, solver, tl, max_rounds: int = 200, verbose: bool = False):
    """RD; for lambda >= 2 the flows (S46)-(S53) are replaced by vertex-cut inequalities that are
    separated by max-flow computations and added until every source has lambda disjoint routes."""
    if inst.lam < 2:
        rd = NADModel(inst, fixed=partial, clusters=False, objective="routers", slack=True)
        return rd.solve(solver=solver, time_limit=tl)
    t0 = time.time()
    rd = NADModel(inst, fixed=partial, clusters=False, objective="routers", slack=True, redundancy=False)
    # degree valid inequality (S54) for every possible source
    for v in [x for x in inst.V_src if rd.X(x)]:
        e = {}
        for w in rd.out[v]:
            add(e, rd.X(w))
        add(e, rd.X(v), -inst.lam_of(v))
        rd.m.ge(e, 0, "S54")
    res = d = None
    for _ in range(max_rounds):
        res, d = rd.solve(solver=solver, time_limit=max(1.0, tl - (time.time() - t0)))
        if d is None:
            return res, None
        rv = {j: (1.0 if j in d.routers else 0.0) for j in range(inst.N)}
        added = 0
        G = d.device_graph(inst)
        deficient = [o for o in sorted(d.deployed(inst))
                     if disjoint_routes(inst, d, G, o, inst.lam_of(o), inst.gamma) < inst.lam_of(o)]
        if time.time() - t0 > tl:
            return res, None
        for o in deficient:
            need = inst.lam_of(o)
            val, slots, fixed = vertex_cut(inst, partial, rv, o)
            if val < need - 1e-6:
                e = {}
                for j in slots:
                    add(e, rd.xr[j])
                if o[1] == "r":
                    add(e, rd.xr[o[0]], -(need - fixed))
                    rd.m.ge(e, 0, "cut")
                else:
                    rd.m.ge(e, need - fixed, "cut")
                added += 1
        if verbose:
            print("RD round", len(deficient), "deficient", added, "cuts", len(d.routers), "routers", flush=True)
        if not added:
            return res, d
    return res, None


# ---------------------------------------------------------------- DeNAD driver
def solve_denad(inst: Instance, solver="highs", time_limit=300.0, K=5, eta=3, verbose=False):
    t0 = time.time()
    rem = lambda: max(1.0, time_limit - (time.time() - t0))
    prof: Dict[str, float] = {}

    def timed(name, f, *a):
        s = time.time()
        r = f(*a)
        prof[name] = prof.get(name, 0.0) + time.time() - s
        return r

    gws = timed("GD", stage_gd, inst, solver, rem())
    if gws is None:
        return None
    sens = timed("SD", stage_sd, inst, gws, solver, rem())
    if sens is None:
        return None
    cuts: Set[Tuple[int, str]] = set()
    design = None
    for it in range(K):
        if time.time() - t0 > time_limit:
            break
        trx = timed("NTD", stage_ntd, inst, sens, gws, cuts, solver, rem())
        if trx is None:
            break
        partial = Design({j: Node(set(sens[j]), trx[j]) for j in sens}, set(), set(gws))
        unr = unreachable_sources(inst, partial) | redundancy_deficient(inst, partial)      # RD would be infeasible for these sources
        if unr:
            new = repair_cuts(inst, unr, trx, cuts)
            if not new:
                break
            cuts |= new
            continue
        s = time.time(); res, d_rd = stage_rd(inst, partial, solver, rem()); prof["RD"] = prof.get("RD", 0) + time.time() - s
        if d_rd is None:
            break
        sig = dict(d_rd.info.get("sigma", {}))
        cf_in = Design({j: Node(set(sens[j]), trx[j]) for j in sens}, set(d_rd.routers), set(gws))
        cf = NADModel(inst, fixed=cf_in, fix_routers=True, clusters=True, redundancy=False, objective="hops", slack=True)
        s = time.time(); res_cf, d_cf = cf.solve(solver=solver, time_limit=rem()); prof["CF"] = prof.get("CF", 0) + time.time() - s
        if d_cf is None:   # joint RD+CF
            jt = NADModel(inst, fixed=cf_in, fix_routers=True, clusters=True, redundancy=False, objective="hops",
                          slack=True, free_gateways=True) if inst.lam >= 2 else \
                NADModel(inst, fixed=partial, clusters=True, objective="routers", slack=True)
            s = time.time(); res_cf, d_cf = jt.solve(solver=solver, time_limit=rem()); prof["RD+CF"] = prof.get("RD+CF", 0) + time.time() - s
            if d_cf is None:   # release the gateways of GD as well (RD+CF+GD)
                jt = NADModel(inst, fixed=partial, clusters=True, objective="routers", slack=True, free_gateways=True,
                              redundancy=inst.lam < 2)
                s = time.time(); res_cf, d_cf = jt.solve(solver=solver, time_limit=rem()); prof["RD+CF+GD"] = prof.get("RD+CF+GD", 0) + time.time() - s
            if d_cf is None:
                break
        sig.update(d_cf.info.get("sigma", {}))
        if sig:   # repair: forbid the transceivers of overloaded nodes
            for j in sig:
                cuts.add((j, trx[j]))
            design = None
            continue
        s = time.time(); size_memory_batteries(inst, d_cf, eta); prof["NMD/NBD"] = time.time() - s
        design = d_cf
        design.info["passes"] = it + 1
        break
    if design is None:
        return None
    design.method = "DeNAD"
    design.info.update(time=time.time() - t0, profile=prof)
    return design
