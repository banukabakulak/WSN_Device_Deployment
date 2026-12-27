"""Failure models of Supplementary Sec. S-VI-A.

A failed device neither senses, transmits nor relays.  After removing the failed
set F we compute
  * connectivity retention: share of surviving sources that reach a surviving
    gateway within delta hops over any available link (mesh route repair);
  * coverage retention: share of required (i, s) coverage pairs still satisfied;
  * cascade size: number of surviving sources disconnected by F.
"""
from __future__ import annotations

import random
from collections import deque
from typing import Dict, Iterable, List, Set

from .design import Design
from .instance import Device, Instance


def _adjacency(inst: Instance, d: Design) -> Dict[Device, List[Device]]:
    """Reverse adjacency: for every relay/gateway w the sources that can send to it."""
    G = d.device_graph(inst)
    rev: Dict[Device, List[Device]] = {v: [] for v in G.nodes}
    for v, w in G.edges:
        rev[w].append(v)
    return rev


def connected_sources(inst: Instance, d: Design, failed: Set[Device], rev=None) -> Set[Device]:
    rev = rev or _adjacency(inst, d)
    depth: Dict[Device, int] = {}
    dq = deque()
    for g in d.gateways:
        gv = (g, "g")
        if gv not in failed:
            depth[gv] = 0
            dq.append(gv)
    while dq:
        w = dq.popleft()
        if depth[w] >= inst.delta:
            continue
        for v in rev.get(w, []):
            if v in failed or v in depth:
                continue
            depth[v] = depth[w] + 1
            if v[1] in "nr":
                dq.append(v)
    return {v for v in depth if v[1] != "g"}


def coverage_retention(inst: Instance, d: Design, failed: Set[Device]) -> float:
    req = sat = 0
    for i in range(inst.N):
        for si, s in enumerate(inst.S):
            f = inst.f_s[i, si]
            if f <= 0:
                continue
            req += 1
            have = sum(inst.p_s[s][j, i] for j, nd in d.nodes.items() if s in nd.sensors and (j, "n") not in failed)
            sat += have >= f
    return sat / req if req else 1.0


def evaluate(inst: Instance, d: Design, failed: Set[Device], rev=None) -> Dict:
    srcs = d.deployed(inst)
    alive = srcs - failed
    conn = connected_sources(inst, d, failed, rev)
    base = connected_sources(inst, d, set(), rev)
    return {"conn": len(conn & alive) / len(alive) if alive else 1.0,
            "cov": coverage_retention(inst, d, failed),
            "cascade": len((base & alive) - conn)}


def lifetimes(inst: Instance, d: Design) -> Dict[Device, float]:
    p = inst.params
    I = d.relayed(inst)
    out = {}
    for v in d.deployed(inst):
        if v[1] == "a":
            continue
        E = sum(p.batteries[b][1] * u for b, u in d.nodes[v[0]].bat.items()) if v[1] == "n" else p.std("r")["E_std"]
        out[v] = E / d.charge_per_period(inst, v, I.get(v, 0.0))
    return out


def run_all(inst: Instance, d: Design, trials: int = 100, phis=(0.05, 0.10, 0.20), seed: int = 0) -> Dict:
    rev = _adjacency(inst, d)
    res: Dict[str, Dict] = {}
    rng = random.Random(seed)
    cand = sorted(d.deployed(inst))
    for phi in phis:
        acc = {"conn": 0.0, "cov": 0.0, "cascade": 0.0}
        for _ in range(trials):
            F = {v for v in cand if rng.random() < phi}
            r = evaluate(inst, d, F, rev)
            for k in acc:
                acc[k] += r[k] / trials
        res[f"RND-{int(phi * 100)}"] = acc
    # single targeted failures
    relays = [v for v in cand if v[1] in "nr"]
    single = {v: evaluate(inst, d, {v}, rev) for v in relays}
    gws = {(g, "g"): evaluate(inst, d, {(g, "g")}, rev) for g in d.gateways}
    rtr = [single[v] for v in relays if v[1] == "r"]
    res["RTR-1"] = min(rtr, key=lambda r: r["conn"]) if rtr else {"conn": 1.0, "cov": 1.0, "cascade": 0}
    res["GW-1"] = min(gws.values(), key=lambda r: r["conn"]) if gws else {"conn": 1.0, "cov": 1.0, "cascade": 0}
    aps = [r for r in single.values() if r["cascade"] > 0]
    res["AP-worst"] = min(aps, key=lambda r: r["conn"]) if aps else {"conn": 1.0, "cov": 1.0, "cascade": 0}
    res["AP-avg"] = {k: sum(r[k] for r in aps) / len(aps) for k in ("conn", "cov", "cascade")} if aps \
        else {"conn": 1.0, "cov": 1.0, "cascade": 0}
    res["n_AP"] = len(aps)
    # energy-driven failures: the 10% battery-powered devices with the shortest lifetime fail
    lt = lifetimes(inst, d)
    k = max(1, round(0.10 * len(lt)))
    F = set(sorted(lt, key=lambda v: lt[v])[:k])
    res["ENG-10"] = evaluate(inst, d, F, rev)
    return res
