"""Design representation, evaluation and an independent feasibility checker.

The checker re-evaluates every constraint family (F1)-(F8) of the revised CNAD
model (Supplementary Sec. S-II) from the primitive decisions of a design, so the
designs of all three methods are verified in the same way.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx

from .instance import Device, Instance

TOL = 1e-6


@dataclass
class Node:
    sensors: Set[str]
    trx: Optional[str] = None
    mem: Dict[str, int] = field(default_factory=dict)
    bat: Dict[str, int] = field(default_factory=dict)


@dataclass
class Design:
    nodes: Dict[int, Node]
    routers: Set[int]
    gateways: Set[int]
    parent: Dict[Device, Device] = field(default_factory=dict)
    method: str = ""
    info: Dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    def deployed(self, inst: Instance) -> Set[Device]:
        s = {(j, "n") for j in self.nodes} | {(j, "r") for j in self.routers} | {(j, "a") for j in inst.actuators}
        return s

    def is_deployed(self, inst: Instance, v: Device) -> bool:
        j, k = v
        return (k == "n" and j in self.nodes) or (k == "r" and j in self.routers) or \
               (k == "g" and j in self.gateways) or (k == "a" and j in inst.act)

    # ---------------- traffic -----------------------------------------
    def h(self, inst: Instance, j: int) -> float:
        p = inst.params
        return sum(p.sensor(s)["h"] for s in self.nodes[j].sensors)

    def h_tilde(self, inst: Instance, v: Device) -> float:
        p = inst.params
        j, k = v
        if k == "n":
            return p.packetize(self.h(inst, j))
        return p.std(k)["h_tilde"]

    def mu(self, inst: Instance, v: Device) -> float:
        p = inst.params
        j, k = v
        if k == "n":
            return p.mu_n + sum(p.sensor(s)["mu"] for s in self.nodes[j].sensors)
        return p.std(k)["mu"]

    def children(self) -> Dict[Device, List[Device]]:
        ch: Dict[Device, List[Device]] = {}
        for v, w in self.parent.items():
            ch.setdefault(w, []).append(v)
        return ch

    def relayed(self, inst: Instance) -> Dict[Device, float]:
        """I_v: packetized uplink of all descendants of v in the primary forest."""
        ch = self.children()
        memo: Dict[Device, float] = {}

        def sub(v):  # traffic of subtree rooted at v (including v)
            if v in memo:
                return memo[v]
            stack, order, seen = [v], [], set()
            while stack:
                x = stack.pop()
                if x in seen:
                    raise ValueError("cycle in routing")
                seen.add(x); order.append(x)
                stack.extend(ch.get(x, []))
            for x in reversed(order):
                memo[x] = self.h_tilde(inst, x) + sum(memo[c] for c in ch.get(x, []))
            return memo[v]
        I = {}
        for v in self.deployed(inst) | {(g, "g") for g in self.gateways}:
            I[v] = sum(sub(c) for c in ch.get(v, []))
        return I

    def root_and_hops(self) -> Tuple[Dict[Device, Device], Dict[Device, int]]:
        root, hops = {}, {}
        for v in self.parent:
            path, x = [], v
            while x in self.parent and x not in root:
                path.append(x)
                x = self.parent[x]
                if len(path) > 10_000:
                    raise ValueError("cycle")
            if x in root:
                r, base = root[x], hops[x]
            else:
                r, base = x, 0
            for t, y in enumerate(reversed(path)):
                root[y] = r
                hops[y] = base + t + 1
        return root, hops

    # ---------------- energy and cost ---------------------------------
    def charge_per_period(self, inst: Instance, v: Device, I: float) -> float:
        p = inst.params
        j, k = v
        mu = self.mu(inst, v)
        X = self.h_tilde(inst, v) + I
        if k == "n":
            tr = p.trx(self.nodes[j].trx)
            return tr["e_a"] + sum(p.sensor(s)["e"] for s in self.nodes[j].sensors) \
                + tr["e_rx"] * (I + mu) + tr["e_tx"] * X
        sd = p.std(k)
        return sd["e_a"] + sd["e_rx"] * (I + mu) + sd["e_tx"] * X

    def node_cost(self, inst: Instance, j: int) -> float:
        p = inst.params
        nd = self.nodes[j]
        c = p.c_p + sum(p.sensor(s)["cost"] for s in nd.sensors)
        c += p.trx(nd.trx)["cost"] if nd.trx else 0.0
        c += sum(p.memories[m][0] * u for m, u in nd.mem.items())
        c += sum(p.batteries[b][0] * u for b, u in nd.bat.items())
        return c

    def cost(self, inst: Instance) -> float:
        p = inst.params
        return sum(self.node_cost(inst, j) for j in self.nodes) + p.std("r")["cost"] * len(self.routers) \
            + p.std("g")["cost"] * len(self.gateways)

    def breakdown(self, inst: Instance) -> Dict[str, float]:
        p = inst.params
        b = {"boxes": p.c_p * len(self.nodes),
             "sensors": sum(p.sensor(s)["cost"] for nd in self.nodes.values() for s in nd.sensors),
             "transceivers": sum(p.trx(nd.trx)["cost"] for nd in self.nodes.values() if nd.trx),
             "memory": sum(p.memories[m][0] * u for nd in self.nodes.values() for m, u in nd.mem.items()),
             "batteries": sum(p.batteries[x][0] * u for nd in self.nodes.values() for x, u in nd.bat.items()),
             "routers": p.std("r")["cost"] * len(self.routers),
             "gateways": p.std("g")["cost"] * len(self.gateways)}
        b["total"] = sum(b.values())
        return b

    # ---------------- link availability -------------------------------
    def link_ok(self, inst: Instance, v: Device, w: Device) -> bool:
        j, k = v
        i = w[0]
        if w[1] == "a" or not self.is_deployed(inst, w) or v == w:
            return False
        dij = inst.dist[j, i]
        if k == "n":
            t = self.nodes[j].trx
            return t is not None and dij <= inst.params.trx(t)["range"] + 1e-9
        return dij <= inst.params.std(k)["range"] + 1e-9

    def device_graph(self, inst: Instance) -> nx.DiGraph:
        G = nx.DiGraph()
        dep = self.deployed(inst)
        gws = {(g, "g") for g in self.gateways}
        G.add_nodes_from(dep | gws)
        targets = [w for w in dep if w[1] in "nr"] + list(gws)
        for v in dep:
            for w in targets:
                if self.link_ok(inst, v, w):
                    G.add_edge(v, w)
        return G


# ----------------------------------------------------------------------
def disjoint_routes(inst: Instance, design: Design, G: nx.DiGraph, o: Device, lam: int, gamma: int) -> int:
    """Maximum number of internally vertex-disjoint routes from o to the gateways (capped at lam)."""
    H = nx.DiGraph()
    sink = ("SINK", "")
    for v in G.nodes:
        if v[1] in "nr" and v != o:
            H.add_edge((v, "in"), (v, "out"), capacity=1)
    for v, w in G.edges:
        if w == o:
            continue
        a = (v, "out") if (v[1] in "nr" and v != o) else (v, "o")
        b = (w, "in") if w[1] in "nr" else (w, "o")
        H.add_edge(a, b, capacity=1)
    for g in design.gateways:
        H.add_edge(((g, "g"), "o"), sink, capacity=gamma)
    src = (o, "o")
    if src not in H or sink not in H:
        return 0
    return int(min(lam, nx.maximum_flow_value(H, src, sink)))


def check(inst: Instance, d: Design, full: bool = True) -> Dict:
    """Verify all constraint families; returns {'feasible': bool, 'violations': [...], metrics...}."""
    p = inst.params
    viol: List[str] = []
    N = inst.N
    dep = d.deployed(inst)
    # (F1) composition
    for j, nd in d.nodes.items():
        if not nd.sensors:
            viol.append(f"F1 node {j} has no sensor")
        if len(nd.sensors) > p.P:
            viol.append(f"F1 node {j} exceeds pins")
        if sum(p.sensor(s)["volume"] for s in nd.sensors) > p.V_bar + TOL:
            viol.append(f"F1 node {j} exceeds volume")
        if nd.trx is None:
            viol.append(f"F1 node {j} has no transceiver")
        if sum(nd.mem.values()) < 1 or sum(nd.mem.values()) > p.C:
            viol.append(f"F1 node {j} memory units {sum(nd.mem.values())}")
        if sum(nd.bat.values()) < 1 or sum(nd.bat.values()) > p.D:
            viol.append(f"F1 node {j} battery units {sum(nd.bat.values())}")
    # (F2) coverage
    for i in range(N):
        for si, s in enumerate(inst.S):
            have = sum(inst.p_s[s][j, i] for j, nd in d.nodes.items() if s in nd.sensors)
            if have < inst.f_s[i, si]:
                viol.append(f"F2 point {i} type {s}: {have}<{inst.f_s[i, si]}")
    # (F3) gateway coverage
    for (j, k) in dep:
        cov = sum(inst.q_k["g"][g, j] for g in d.gateways)
        if cov < inst.f_g[j]:
            viol.append(f"F3 device {(j, k)} covered by {cov} gateways")
    # (F4) routing
    try:
        root, hops = d.root_and_hops()
    except ValueError:
        return {"feasible": False, "violations": ["F4 routing cycle"]}
    for v in dep:
        if v not in d.parent:
            viol.append(f"F4 {v} has no next hop")
            continue
        w = d.parent[v]
        if not d.link_ok(inst, v, w):
            viol.append(f"F4 link {v}->{w} unavailable")
        if root.get(v, (None, None))[1] != "g":
            viol.append(f"F4 route of {v} does not end at a gateway")
        elif hops[v] > inst.delta:
            viol.append(f"F4 {v} has {hops[v]} > delta hops")
    # (F5) clusters = roots; root gateway must cover the source
    for v in dep:
        r = root.get(v)
        if r and r[1] == "g" and inst.q_k["g"][r[0], v[0]] == 0:
            viol.append(f"F5 cluster gateway {r[0]} does not cover {v}")
    # (F6)/(F7) traffic, airtime, memory, energy
    I = d.relayed(inst)
    life = {}
    util = {}
    for v in dep:
        j, k = v
        X = d.h_tilde(inst, v) + I.get(v, 0.0)
        mu = d.mu(inst, v)
        air = X + I.get(v, 0.0) + mu
        cap = p.trx(d.nodes[j].trx)["kappa"] if k == "n" and d.nodes[j].trx else p.std(k)["kappa"] if k != "n" else 0
        util[v] = air / cap if cap else math.inf
        if air > cap + TOL:
            viol.append(f"F7 airtime {v}: {air:.2f}>{cap:.2f}")
        Ehat = d.charge_per_period(inst, v, I.get(v, 0.0)) if (k != "n" or d.nodes[j].trx) else math.inf
        if k == "n":
            Mj = sum(p.memories[m][1] * u for m, u in d.nodes[j].mem.items())
            if Mj < d.h_tilde(inst, v) + I.get(v, 0.0) - TOL:
                viol.append(f"F7 memory {v}")
            Ej = sum(p.batteries[b][1] * u for b, u in d.nodes[j].bat.items())
            life[v] = Ej / Ehat if Ehat > 0 else math.inf
            if Ej < p.L * Ehat - TOL:
                viol.append(f"F7 lifetime {v}: {Ej:.0f}<{p.L * Ehat:.0f}")
        else:
            life[v] = p.std(k)["E_std"] / Ehat
            if p.L * Ehat > p.std(k)["E_std"] + TOL:
                viol.append(f"F7 std lifetime {v}")
    # (F8) balance
    load = {g: 0.0 for g in d.gateways}
    for v in dep:
        r = root.get(v)
        if r and r[1] == "g":
            load[r[0]] += d.h_tilde(inst, v) + d.mu(inst, v)
    if d.gateways:
        mean = sum(load.values()) / len(d.gateways)
        for g, o in load.items():
            if o < (1 - inst.eps) * mean - TOL or o > (1 + inst.eps) * mean + TOL:
                viol.append(f"F8 load of gateway {g}: {o:.2f} vs mean {mean:.2f}")
    else:
        viol.append("no gateway")
    # (F8) redundancy
    if full and inst.lam >= 2:
        G = d.device_graph(inst)
        for o in dep:
            if disjoint_routes(inst, d, G, o, inst.lam_of(o), inst.gamma) < inst.lam_of(o):
                viol.append(f"F8 {o} has fewer than {inst.lam_of(o)} disjoint routes")
    hl = list(hops.values()) or [0]
    return {"feasible": not viol, "violations": viol, "cost": d.cost(inst),
            "n_nodes": len(d.nodes), "n_routers": len(d.routers), "n_gateways": len(d.gateways),
            "avg_hops": sum(hl) / len(hl), "max_hops": max(hl),
            "max_util": max(util.values()) if util else 0.0,
            "avg_util": sum(util.values()) / len(util) if util else 0.0,
            "min_life_periods": min(life.values()) if life else math.inf,
            "loads": load, "relayed": I}


def unreachable_sources(inst: Instance, d: Design) -> Set[Device]:
    """Sources of d that cannot reach a gateway covering them within delta hops even if a
    router were deployed at every free point (hop-bounded, route-consistent reachability)."""
    from collections import deque
    full = Design(d.nodes, set(range(inst.N)), d.gateways)
    dep = d.deployed(inst)
    allrel = [w for w in full.deployed(inst) if w[1] in "nr"]
    ok: Set[Device] = set()
    for g in d.gateways:
        cov = lambda v: inst.q_k["g"][g, v[0]] == 1
        depth = {(g, "g"): 0}
        dq = deque([(g, "g")])
        while dq:
            w = dq.popleft()
            if depth[w] >= inst.delta:
                continue
            for v in allrel + [x for x in dep if x[1] == "a"]:
                if v in depth or not cov(v):
                    continue
                if full.link_ok(inst, v, w):
                    depth[v] = depth[w] + 1
                    if v[1] in "nr":
                        dq.append(v)
        ok |= {v for v in depth if v in dep}
    return dep - ok


def repair_cuts(inst: Instance, unreachable: Set[Device], trx: Dict[int, str], cuts: Set) -> Set:
    """Transceivers to forbid when sources are unreachable: the radio of an unreachable
    sensor node, and for an unreachable actuator the radios of the sensor nodes in its range
    (its only possible next hops apart from routers).  Only radios that leave a longer-range
    alternative are cut."""
    p = inst.params
    new = set()

    def cut(j):
        t = trx[j]
        longer = [u for u in inst.T if p.trx(u)["range"] > p.trx(t)["range"] and (j, u) not in cuts]
        if longer and (j, t) not in cuts:
            new.add((j, t))
    for (j, k) in unreachable:
        if k == "n":
            cut(j)
        else:
            for i in trx:
                if inst.dist[j, i] <= p.std(k)["range"] + 1e-9:
                    cut(i)
    return new


def redundancy_deficient(inst: Instance, d: Design) -> Set[Device]:
    """Sources that have fewer than lambda vertex-disjoint routes even with a router at every
    free point (for lambda >= 2); RD/G-RD cannot repair these by adding routers."""
    if inst.lam < 2:
        return set()
    full = Design(d.nodes, set(range(inst.N)), d.gateways)
    G = full.device_graph(inst)
    return {o for o in d.deployed(inst) if disjoint_routes(inst, full, G, o, inst.lam_of(o), inst.gamma) < inst.lam_of(o)}


def repair_gateways(inst: Instance, d: Design, bad: Set[Device], max_new: int = 10) -> Set[int]:
    """Gateway repair for sources whose lambda routes cannot be completed with the current
    gateways (relevant for gamma < lambda): add, one at a time, the candidate point whose gateway
    repairs the most deficient sources (ties: closest to them).  Returns the added points."""
    added: Set[int] = set()
    gws = set(d.gateways)
    bad = set(bad)
    for _ in range(max_new):
        if not bad:
            break
        best, best_key = None, None
        cands = sorted({i for o in bad for i in range(inst.N)
                        if i not in gws and inst.dist[o[0], i] <= 2 * inst.params.std("g")["range"]})
        for i in cands:
            full = Design(d.nodes, set(range(inst.N)), gws | {i})
            G = full.device_graph(inst)
            fixed = sum(1 for o in bad if disjoint_routes(inst, full, G, o, inst.lam_of(o), inst.gamma) >= inst.lam_of(o))
            key = (fixed, -min(inst.dist[o[0], i] for o in bad))
            if fixed and (best_key is None or key > best_key):
                best, best_key = i, key
        if best is None:
            break
        gws.add(best)
        added.add(best)
        full = Design(d.nodes, set(range(inst.N)), gws)
        G = full.device_graph(inst)
        bad = {o for o in bad if disjoint_routes(inst, full, G, o, inst.lam_of(o), inst.gamma) < inst.lam_of(o)}
    return added if not bad else set()
