"""Greedy heuristic: rules G-GD ... G-NBD (Supplementary Sec. S-IV, Algorithms S1-S7)."""
from __future__ import annotations

import math
import time
from collections import deque
from typing import Dict, List, Optional, Set, Tuple

from .denad import cheapest_mix
from .design import Design, Node, disjoint_routes, unreachable_sources, repair_cuts, redundancy_deficient, repair_gateways
from .instance import Device, Instance


class GreedyInfeasible(Exception):
    pass


# ------------------------------------------------------------ G-GD (Alg. S1)
def g_gd(inst: Instance) -> Set[int]:
    N, q = inst.N, inst.q_k["g"]
    U = {i: int(inst.f_g[i]) for i in range(N) if inst.f_g[i] > 0}
    x: Set[int] = set()
    gain = {j: sum(q[j, i] for i in U) for j in range(N)}
    while U:
        j = max((j for j in range(N) if j not in x), key=lambda j: (gain[j], -j))
        if gain[j] == 0:
            raise GreedyInfeasible("G-GD")
        x.add(j)
        for i in list(U):
            if q[j, i]:
                U[i] -= 1
                if U[i] <= 0:
                    del U[i]
                    for jj in range(N):
                        gain[jj] -= q[jj, i]
    return x


# ------------------------------------------------------------ G-SD (Alg. S2)
def g_sd(inst: Instance, gws: Set[int]) -> Dict[int, Set[str]]:
    p, N = inst.params, inst.N
    nodes: Dict[int, Set[str]] = {}
    pins = {j: p.P for j in range(N)}
    vol = {j: p.V_bar for j in range(N)}
    for si, s in enumerate(inst.S):
        ps = inst.p_s[s]
        Vs = p.sensor(s)["volume"]
        U = {i: int(inst.f_s[i, si]) for i in range(N) if inst.f_s[i, si] > 0}
        while U:
            gain = {j: sum(ps[j, i] for i in U) for j in range(N)
                    if s not in nodes.get(j, set()) and pins[j] >= 1 and Vs <= vol[j] + 1e-9}
            ex = [j for j in gain if j in nodes and gain[j] > 0]
            if ex:
                j = max(ex, key=lambda j: (gain[j], -j))
            else:
                cand = [j for j in gain if j not in nodes]
                if not cand:
                    raise GreedyInfeasible("G-SD coverage")
                j = max(cand, key=lambda j: (gain[j], -j))
                if gain[j] == 0:
                    raise GreedyInfeasible("G-SD coverage")
                nodes[j] = set()
            nodes[j].add(s); pins[j] -= 1; vol[j] -= Vs
            for i in list(U):
                if ps[j, i]:
                    U[i] -= 1
                    if U[i] <= 0:
                        del U[i]
    # actuator neighbours (S85)
    cheapest = min(inst.S, key=lambda s: p.sensor(s)["cost"])
    qa = inst.q_k["a"]

    def deficit(a):
        need = min(inst.lam, sum(qa[a, i] for i in range(N)))
        return need - sum(qa[a, i] for i in set(nodes) | gws)
    deficient = [a for a in inst.actuators if deficit(a) > 0]
    while deficient:
        cand = [i for i in range(N) if i not in nodes and any(qa[a, i] for a in deficient)]
        if not cand:
            raise GreedyInfeasible("G-SD actuator")
        i = max(cand, key=lambda i: (sum(qa[a, i] for a in deficient), -i))
        nodes[i] = {cheapest}
        deficient = [a for a in inst.actuators if deficit(a) > 0]
    return nodes


# ------------------------------------------------------------ G-NTD (Alg. S3)
def g_ntd(inst: Instance, sens: Dict[int, Set[str]], gws: Set[int], cuts: Set[Tuple[int, str]]) -> Dict[int, str]:
    p = inst.params
    T = inst.T
    ht = {j: p.packetize(sum(p.sensor(s)["h"] for s in sens[j])) for j in sens}
    mu = {j: p.mu_n + sum(p.sensor(s)["mu"] for s in sens[j]) for j in sens}
    longest = max(T, key=lambda t: p.trx(t)["range"])
    trx: Dict[int, str] = {}
    act_h, rtr_h = p.std("a")["h_tilde"], p.std("r")["h_tilde"]
    for _ in range(len(T)):
        changed = False
        for j in sorted(sens):
            Iest = sum(ht[i] for i in sens if i != j and inst.q_t[trx.get(i, longest)][i, j]) \
                + sum(act_h for a in inst.actuators if inst.q_k["a"][a, j]) + inst.lam * rtr_h
            adm = []
            nb = {t: sum(inst.q_t[t][j, i] for i in sens if i != j) + sum(inst.q_t[t][j, i] for i in gws) for t in T}
            need = min(inst.lam, max(nb.values()))   # routers added later can supply missing neighbours
            for t in T:
                if (j, t) in cuts:
                    continue
                Nt = nb[t]
                Bt = p.trx(t)["kappa"] - (ht[j] + 2 * Iest + mu[j])
                if Nt >= need and Bt >= 0:
                    adm.append((t, Nt, Bt))
            if j in trx:
                cur = trx[j]
                adm = [a for a in adm if p.trx(a[0])["cost"] < p.trx(cur)["cost"]
                       and p.trx(a[0])["range"] <= p.trx(cur)["range"]]
            if not adm:
                if j not in trx:
                    raise GreedyInfeasible(f"G-NTD node {j}")
                continue
            t = max(adm, key=lambda a: (a[1] * a[2] / p.trx(a[0])["cost"], -p.trx(a[0])["cost"]))[0]
            trx[j] = t
            changed = True
        if not changed:
            break
    return trx


# ------------------------------------------------------------ helpers for G-RD / G-CF
class Forest:
    """Primary routing forest with incremental bookkeeping."""

    def __init__(self, inst: Instance, d: Design):
        self.inst, self.d = inst, d

    def bfs(self):
        inst, d = self.inst, self.d
        dep = sorted(d.deployed(inst))
        parent: Dict[Device, Device] = {}
        depth: Dict[Device, int] = {}
        root: Dict[Device, int] = {}
        dq = deque()
        for g in sorted(d.gateways):
            gv = (g, "g"); depth[gv] = 0; root[gv] = g; dq.append(gv)
        unplaced = set(dep)
        while dq:
            w = dq.popleft()
            if depth[w] >= inst.delta:
                continue
            for v in sorted(unplaced):
                if inst.q_k["g"][root[w], v[0]] and d.link_ok(inst, v, w):
                    parent[v] = w; depth[v] = depth[w] + 1; root[v] = root[w]
                    unplaced.discard(v)
                    if v[1] in "nr":
                        dq.append(v)
        d.parent = parent
        return unplaced


def subtree(ch: Dict[Device, List[Device]], u: Device) -> List[Device]:
    out, st = [], [u]
    while st:
        x = st.pop(); out.append(x); st.extend(ch.get(x, []))
    return out


def height(ch, u) -> int:
    best, st = 0, [(u, 0)]
    while st:
        x, h = st.pop()
        best = max(best, h)
        st.extend((c, h + 1) for c in ch.get(x, []))
    return best


def relay_slack(inst: Instance, d: Design, v: Device, I: float) -> Tuple[float, str]:
    p = inst.params
    j, k = v
    ht, mu = d.h_tilde(inst, v), d.mu(inst, v)
    if k == "n":
        tr = p.trx(d.nodes[j].trx)
        air = 0.5 * (tr["kappa"] - ht - mu) - I
        mem = p.C * max(q[1] for q in p.memories.values()) - ht - I
        es = sum(p.sensor(s)["e"] for s in d.nodes[j].sensors)
        bat = (p.D * max(q[1] for q in p.batteries.values()) / p.L - tr["e_a"] - es - tr["e_rx"] * mu
               - tr["e_tx"] * ht) / (tr["e_rx"] + tr["e_tx"]) - I
        return min((air, "air"), (mem, "mem"), (bat, "bat"))
    sd = p.std(k)
    air = 0.5 * (sd["kappa"] - ht - mu) - I
    life = (sd["E_std"] / p.L - sd["e_a"] - sd["e_rx"] * mu - sd["e_tx"] * ht) / (sd["e_rx"] + sd["e_tx"]) - I
    return min((air, "air"), (life, "life"))


def path_to_root(d: Design, w: Device) -> List[Device]:
    out = []
    while w[1] != "g":
        out.append(w); w = d.parent[w]
    return out


# ------------------------------------------------------------ G-RD (Alg. S4)
def _augment(inst: Instance, d: Design, v: Device, depth: Dict[Device, int], root: Dict[Device, int]):
    """Cheapest route for an unplaced source v: a chain of unplaced relays or new routers at free
    points, ending at a device already in the tree of a gateway g (or at g), such that g covers
    every device of the chain and the hop bound holds.  Cost = number of new routers."""
    p = inst.params
    rr = p.std("r")["range"]
    placed = set(depth)
    best = None
    for g in d.gateways:
        if inst.q_k["g"][g, v[0]] == 0:
            continue
        # 0-1 BFS over (device, hops used); new router slots cost 1
        start = (v, 0)
        dist = {start: 0}
        prev = {}
        dq = deque([start])
        while dq:
            x, hx = dq.popleft()
            cx = dist[(x, hx)]
            if best is not None and cx >= best[0]:
                continue
            # attach to the forest of g
            for w in [(g, "g")] + [w for w in placed if w[1] in "nr" and root.get(w) == g]:
                dw = depth[w]
                if hx + 1 + dw <= inst.delta and _can_link(inst, d, x, w):
                    key = (cx, hx + 1 + dw)
                    if best is None or key < (best[0], best[1]):
                        best = (cx, hx + 1 + dw, g, w, x, hx, prev, dist)
            if hx + 1 >= inst.delta:
                continue
            # extend through an unplaced relay or a new router covered by g
            for j in range(inst.N):
                if inst.q_k["g"][g, j] == 0:
                    continue
                for y, c in (((j, "n"), 0), ((j, "r"), 0 if j in d.routers else 1)):
                    if y == x or y in placed or (y[1] == "n" and j not in d.nodes):
                        continue
                    if y[1] == "r" and inst.dist[j, x[0]] > _range(inst, d, x) + 1e-9:
                        continue
                    if y[1] == "n" and not d.link_ok(inst, x, y):
                        continue
                    st = (y, hx + 1)
                    nc = cx + c
                    if nc < dist.get(st, 10 ** 9):
                        dist[st] = nc; prev[st] = (x, hx)
                        (dq.appendleft if c == 0 else dq.append)(st)
    if best is None:
        return None
    cost, hops, g, w, x, hx, prev, dist = best
    chain = [x]
    st = (x, hx)
    while st in prev:
        st = prev[st]
        chain.append(st[0])
    chain.reverse()          # v, y1, y2, ..., x
    return g, w, chain


def _range(inst, d, x):
    p = inst.params
    if x[1] == "n":
        return p.trx(d.nodes[x[0]].trx)["range"]
    return p.std(x[1])["range"]


def _can_link(inst, d, x, w):
    if w[1] == "a" or x == w:
        return False
    if not d.is_deployed(inst, w):
        return False
    return inst.dist[x[0], w[0]] <= _range(inst, d, x) + 1e-9


def _redundancy_routers(inst: Instance, d: Design, o: Device) -> Optional[Set[int]]:
    """Min-cost flow of value lambda from o to the gateways in which new routers cost 1
    (node capacity 1, gateway capacity gamma); returns the routers to add."""
    import networkx as nx
    p = inst.params
    rr = p.std("r")["range"]
    H = nx.DiGraph()
    sink = ("SINK",)
    rel = [w for w in d.deployed(inst) if w[1] in "nr"] + [(j, "r") for j in range(inst.N) if j not in d.routers]
    for w in rel:
        if w == o:
            continue
        H.add_edge((w, "in"), (w, "out"), capacity=1, weight=(0 if d.is_deployed(inst, w) else 1))
    for g in d.gateways:
        H.add_edge(((g, "g"), "in"), sink, capacity=inst.gamma, weight=0)
    srcs = [o] + [w for w in rel if w != o]
    targets = [w for w in rel if w != o] + [(g, "g") for g in d.gateways]
    for x in srcs:
        rx = rr if (x[1] == "r") else _range(inst, d, x)
        a = (x, "src") if x == o else (x, "out")
        for w in targets:
            if w == x or inst.dist[x[0], w[0]] > rx + 1e-9:
                continue
            H.add_edge(a, (w, "in"), capacity=1, weight=0)
    H.add_node((o, "src"))
    H.nodes[(o, "src")]["demand"] = -inst.lam_of(o)
    H.add_node(sink); H.nodes[sink]["demand"] = inst.lam_of(o)
    try:
        flow = nx.min_cost_flow(H)
    except nx.NetworkXUnfeasible:
        return None
    return {w[0] for w in rel if w[1] == "r" and w[0] not in d.routers and w != o
            and flow.get((w, "in"), {}).get((w, "out"), 0) > 0}


def g_rd(inst: Instance, d: Design) -> Set[int]:
    """Adds routers to d (in place) and builds the forest. Returns nodes needing transceiver repair."""
    p = inst.params
    F = Forest(inst, d)
    # ---- Phase 1: hop-bounded connectivity by cheapest augmenting routes
    unplaced = F.bfs()
    root, hops = {}, {}
    for _ in range(4 * inst.N + 10):
        root_map, hop_map = d.root_and_hops()
        depth = {(g, "g"): 0 for g in d.gateways}
        depth.update(hop_map)
        rootg = {(g, "g"): g for g in d.gateways}
        rootg.update({v: r[0] for v, r in root_map.items()})
        unplaced = [v for v in d.deployed(inst) if v not in d.parent]
        if not unplaced:
            break
        best = None
        for v in sorted(unplaced):
            r = _augment(inst, d, v, depth, rootg)
            if r is None:
                continue
            g, w, chain = r
            cost = sum(1 for y in chain[1:] if y[1] == "r" and y[0] not in d.routers)
            if best is None or (cost, len(chain)) < best[0]:
                best = ((cost, len(chain)), w, chain)
        if best is None:
            if not getattr(d, "_rebuilt", False):
                d._rebuilt = True            # rebuild routes without the BFS seed, most constrained first
                d.parent = {}
                order = sorted(d.deployed(inst), key=lambda v: (len([g for g in d.gateways if inst.q_k["g"][g, v[0]]]),
                                                                -min(inst.dist[v[0], g] for g in d.gateways)))
                for v in order:
                    root_map, hop_map = d.root_and_hops()
                    depth = {(g, "g"): 0 for g in d.gateways}; depth.update(hop_map)
                    rootg = {(g, "g"): g for g in d.gateways}; rootg.update({x: r[0] for x, r in root_map.items()})
                    if v in d.parent:
                        continue
                    r = _augment(inst, d, v, depth, rootg)
                    if r is None:
                        raise GreedyInfeasible("G-RD phase 1")
                    g, w, chain = r
                    for y in chain:
                        if y[1] == "r":
                            d.routers.add(y[0])
                    for a_, b_ in zip(chain, chain[1:] + [w]):
                        d.parent[a_] = b_
                continue
            raise GreedyInfeasible("G-RD phase 1")
        _, w, chain = best
        for y in chain:
            if y[1] == "r":
                d.routers.add(y[0])
        for a_, b_ in zip(chain, chain[1:] + [w]):
            d.parent[a_] = b_
    # ---- Phase 1b: lambda vertex-disjoint routes (min-cost flow per deficient source)
    if inst.lam >= 2:
        for _ in range(inst.N + 1):
            G = d.device_graph(inst)
            deficient = [o for o in sorted(d.deployed(inst)) if disjoint_routes(inst, d, G, o, inst.lam_of(o), inst.gamma) < inst.lam_of(o)]
            if not deficient:
                break
            add = _redundancy_routers(inst, d, deficient[0])
            if not add:
                raise GreedyInfeasible("G-RD redundancy")
            for j in add:
                d.routers.add(j)
            # new routers need primary routes
            for _r in range(len(add) + 1):
                root_map, hop_map = d.root_and_hops()
                depth = {(g, "g"): 0 for g in d.gateways}; depth.update(hop_map)
                rootg = {(g, "g"): g for g in d.gateways}; rootg.update({v: r[0] for v, r in root_map.items()})
                un = [v for v in d.deployed(inst) if v not in d.parent]
                if not un:
                    break
                for v in un:
                    r = _augment(inst, d, v, depth, rootg)
                    if r is None:
                        raise GreedyInfeasible("G-RD phase 1b route")
                    g, w, chain = r
                    for y in chain:
                        if y[1] == "r":
                            d.routers.add(y[0])
                    for a_, b_ in zip(chain, chain[1:] + [w]):
                        d.parent[a_] = b_
                    break
    # ---- Phase 2
    repair: Set[int] = set()
    budget = len(d.deployed(inst)) + inst.N
    for _ in range(budget):
        I = d.relayed(inst)
        slack = {v: relay_slack(inst, d, v, I.get(v, 0.0)) for v in d.deployed(inst) if v[1] in "nr"}
        over = [v for v, (s, _) in slack.items() if s < -1e-9 and not (v[1] == "n" and v[0] in repair)]
        if not over:
            break
        v = min(over, key=lambda x: slack[x][0])
        if not _relieve(inst, d, v, slack):
            if v[1] == "n" and slack[v][1] in ("air", "bat"):
                repair.add(v[0])
            else:
                raise GreedyInfeasible(f"G-RD phase 2 {v} ({slack[v][1]})")
    return repair


def _route_ok(inst, d, w, amount, slack, extra_hops, devices, root_of):
    """w can absorb `amount` on its route, hop bound and coverage hold."""
    _, hops = None, None
    path = path_to_root(d, w) if w[1] != "g" else []
    g = root_of(w)
    if any(inst.q_k["g"][g, x[0]] == 0 for x in devices):
        return False
    if len(path) + extra_hops > inst.delta:
        return False
    return all(slack[x][0] >= amount - 1e-9 for x in path)


def _relieve(inst: Instance, d: Design, v: Device, slack) -> bool:
    p = inst.params
    ch = d.children()
    kids = ch.get(v, [])
    root, _ = d.root_and_hops()
    root_of = lambda w: w[0] if w[1] == "g" else root[w][0]
    relays = [w for w in d.deployed(inst) if w[1] in "nr"] + [(g, "g") for g in d.gateways]
    sub = {u: subtree(ch, u) for u in kids}
    amt = {u: sum(d.h_tilde(inst, x) for x in sub[u]) for u in kids}
    hgt = {u: height(ch, u) for u in kids}
    # existing parents
    best = None
    for u in kids:
        su = set(sub[u])
        for w in relays:
            if w in su or w == v or not d.link_ok(inst, u, w):
                continue
            if _route_ok(inst, d, w, amt[u], slack, 1 + hgt[u], sub[u], root_of) and \
                    (w[1] == "g" or slack[w][0] >= amt[u] - 1e-9):
                if best is None or amt[u] > best[0]:
                    best = (amt[u], u, w)
    if best:
        d.parent[best[1]] = best[2]
        return True
    # new router
    hr = p.std("r")["h_tilde"]
    vsub = set(subtree(ch, v))
    bestr = None
    for j in range(inst.N):
        if j in d.routers:
            continue
        r = (j, "r")
        Nj = sum(1 for w in relays if w[0] != j or w[1] != "r" if inst.dist[j, w[0]] <= p.std("r")["range"])
        if Nj < inst.lam:
            continue
        reach = [u for u in kids if inst.dist[u[0], j] <= (p.trx(d.nodes[u[0]].trx)["range"] if u[1] == "n"
                                                          else p.std(u[1])["range"]) + 1e-9]
        if not reach:
            continue
        for w in relays:
            if w in vsub or inst.dist[j, w[0]] > p.std("r")["range"] + 1e-9:
                continue
            g = root_of(w)
            if inst.q_k["g"][g, j] == 0:
                continue
            path = path_to_root(d, w) if w[1] != "g" else []
            moved, total = [], 0.0
            for u in sorted(reach, key=lambda u: -amt[u]):
                if len(path) + 2 + hgt[u] > inst.delta or any(inst.q_k["g"][g, x[0]] == 0 for x in sub[u]):
                    continue
                tot2 = total + amt[u]
                if not all(slack[x][0] >= hr + tot2 - 1e-9 for x in path):
                    continue
                if w[1] != "g" and slack[w][0] < hr + tot2 - 1e-9:
                    continue
                d.routers.add(j)
                s_r = relay_slack(inst, d, r, tot2)[0]
                d.routers.discard(j)
                if s_r < 0:
                    continue
                moved.append(u); total = tot2
            if moved and (bestr is None or total > bestr[0]):
                bestr = (total, j, w, moved)
    if bestr:
        _, j, w, moved = bestr
        d.routers.add(j)
        d.parent[(j, "r")] = w
        for u in moved:
            d.parent[u] = (j, "r")
        return True
    return False


# ------------------------------------------------------------ G-CF (Alg. S5)
def g_cf(inst: Instance, d: Design):
    p = inst.params
    eps = inst.eps
    G = len(d.gateways)
    for _ in range(len(d.deployed(inst)) + 1):
        root, hops = d.root_and_hops()
        W = {v: d.h_tilde(inst, v) + d.mu(inst, v) for v in d.deployed(inst)}
        load = {g: 0.0 for g in d.gateways}
        for v, r in root.items():
            if v in W:
                load[r[0]] += W[v]
        mean = sum(load.values()) / G
        lo, hi = (1 - eps) * mean, (1 + eps) * mean
        phi = lambda L: sum(max(0, x - hi) + max(0, lo - x) for x in L.values())
        cur = phi(load)
        if cur <= 1e-9:
            return
        I = d.relayed(inst)
        slack = {v: relay_slack(inst, d, v, I.get(v, 0.0)) for v in d.deployed(inst) if v[1] in "nr"}
        ch = d.children()
        relays = [w for w in d.deployed(inst) if w[1] in "nr"] + [(g, "g") for g in d.gateways]
        best = None
        for u in d.deployed(inst):
            su = subtree(ch, u)
            sset = set(su)
            gi = root[u][0]
            Wu = sum(W[x] for x in su)
            hu = sum(d.h_tilde(inst, x) for x in su)
            hg = height(ch, u)
            for w in relays:
                if w in sset:
                    continue
                gj = w[0] if w[1] == "g" else root[w][0]
                if gj == gi or not d.link_ok(inst, u, w):
                    continue
                if any(inst.q_k["g"][gj, x[0]] == 0 for x in su):
                    continue
                dw = 0 if w[1] == "g" else hops[w]
                if dw + 1 + hg > inst.delta:
                    continue
                path = path_to_root(d, w) if w[1] != "g" else []
                if not all(slack[x][0] >= hu - 1e-9 for x in path):
                    continue
                L2 = dict(load); L2[gi] -= Wu; L2[gj] += Wu
                if L2[gj] > hi + 1e-9 and load[gj] <= hi:
                    continue
                dec = cur - phi(L2)
                if dec > 1e-9 and (best is None or dec > best[0]):
                    best = (dec, u, w)
        if best is None:
            # (C5) no subtree move helps: deploy a router inside an underloaded cluster,
            # which adds its own load there and offers a new parent for later moves
            if not _cf_router(inst, d, load, lo, hi, phi, cur, root, hops, slack, relays):
                # (C6) last resort: an additional gateway next to the overloaded cluster
                if not _cf_gateway(inst, d, load, hi, root):
                    raise GreedyInfeasible("G-CF")
                G = len(d.gateways)
            continue
        d.parent[best[1]] = best[2]
    raise GreedyInfeasible("G-CF cap")


def _cf_gateway(inst, d, load, hi, root) -> bool:
    over = [g for g in d.gateways if load[g] > hi + 1e-9]
    if not over:
        return False
    best = None
    for j in range(inst.N):
        if j in d.gateways:
            continue
        cnt = sum(1 for v in d.deployed(inst) if root.get(v, (None,))[0] in over
                  and inst.q_k["g"][j, v[0]] and inst.dist[v[0], j] <= _range(inst, d, v) + 1e-9)
        if cnt and (best is None or cnt > best[0]):
            best = (cnt, j)
    if best is None:
        return False
    d.gateways.add(best[1])
    return True


def _cf_router(inst, d, load, lo, hi, phi, cur, root, hops, slack, relays) -> bool:
    p = inst.params
    rr = p.std("r")["range"]
    Wr = p.std("r")["h_tilde"] + p.std("r")["mu"]
    hr = p.std("r")["h_tilde"]
    best = None
    for g in [g for g in d.gateways if load[g] < lo - 1e-9]:
        L2 = dict(load); L2[g] += Wr
        if phi(L2) >= cur - 1e-9:
            continue
        for j in range(inst.N):
            if j in d.routers or inst.q_k["g"][g, j] == 0:
                continue
            for w in relays:
                gw = w[0] if w[1] == "g" else root[w][0]
                if gw != g or inst.dist[j, w[0]] > rr + 1e-9:
                    continue
                dw = 0 if w[1] == "g" else hops[w]
                if dw + 1 > inst.delta:
                    continue
                path = path_to_root(d, w) if w[1] != "g" else []
                if not all(slack[x][0] >= hr - 1e-9 for x in path):
                    continue
                reach = sum(1 for v in d.deployed(inst) if (v[0] != j) and root.get(v, (None,))[0] != g
                            and inst.q_k["g"][g, v[0]] and d.link_ok(inst, v, w if False else v) is not None
                            and inst.dist[v[0], j] <= (p.trx(d.nodes[v[0]].trx)["range"] if v[1] == "n"
                                                       else p.std(v[1])["range"]))
                key = (cur - phi(L2), reach, -dw)
                if best is None or key > best[0]:
                    best = (key, j, w)
    if best is not None:
        _, j, w = best
        d.routers.add(j)
        d.parent[(j, "r")] = w
        return True
    # overloaded cluster: a new router in another cluster adopts one of its subtrees
    ch = d.children()
    bestm = None
    for g in [g for g in d.gateways if load[g] > hi + 1e-9]:
        for u in [v for v in d.deployed(inst) if root.get(v, (None,))[0] == g]:
            su = subtree(ch, u)
            Wu = sum(d.h_tilde(inst, x) + d.mu(inst, x) for x in su)
            hu = sum(d.h_tilde(inst, x) for x in su)
            hg = height(ch, u)
            ru = _range(inst, d, u)
            for j in range(inst.N):
                if j in d.routers or inst.dist[u[0], j] > ru + 1e-9:
                    continue
                for w in relays:
                    g2 = w[0] if w[1] == "g" else root[w][0]
                    if g2 == g or inst.dist[j, w[0]] > rr + 1e-9 or inst.q_k["g"][g2, j] == 0:
                        continue
                    if any(inst.q_k["g"][g2, x[0]] == 0 for x in su):
                        continue
                    dw = 0 if w[1] == "g" else hops[w]
                    if dw + 2 + hg > inst.delta:
                        continue
                    path = path_to_root(d, w) if w[1] != "g" else []
                    if not all(slack[x][0] >= hr + hu - 1e-9 for x in path):
                        continue
                    d.routers.add(j)
                    ok = relay_slack(inst, d, (j, "r"), hu)[0] >= 0
                    d.routers.discard(j)
                    if not ok:
                        continue
                    L2 = dict(load); L2[g] -= Wu; L2[g2] += Wu + Wr
                    dec = cur - phi(L2)
                    if dec > 1e-9 and (bestm is None or dec > bestm[0]):
                        bestm = (dec, j, w, u)
    if bestm is None:
        return False
    _, j, w, u = bestm
    d.routers.add(j)
    d.parent[(j, "r")] = w
    d.parent[u] = (j, "r")
    return True


# ------------------------------------------------------------ driver
def solve_greedy(inst: Instance, K: int = 8, eta: int = 3, time_limit: float = 300.0):
    t0 = time.time()
    prof: Dict[str, float] = {}

    def timed(name, f, *a):
        s = time.time(); r = f(*a); prof[name] = prof.get(name, 0.0) + time.time() - s; return r
    try:
        gws = timed("G-GD", g_gd, inst)
        sens = timed("G-SD", g_sd, inst, gws)
        cuts: Set[Tuple[int, str]] = set()
        for it in range(K):
            trx = timed("G-NTD", g_ntd, inst, sens, gws, cuts)
            d = Design({j: Node(set(sens[j]), trx[j]) for j in sens}, set(), set(gws))
            unr = unreachable_sources(inst, d) | redundancy_deficient(inst, d)   # no set of routers can connect these sources
            if unr:
                new = repair_cuts(inst, unr, trx, cuts)
                if not new:
                    extra = repair_gateways(inst, d, unr)
                    if not extra:
                        raise GreedyInfeasible("G-RD unreachable source")
                    gws = set(gws) | extra
                    continue
                cuts |= new
                continue
            rep = timed("G-RD", g_rd, inst, d)
            if rep:
                for j in rep:
                    cuts.add((j, trx[j]))
                continue
            timed("G-CF", g_cf, inst, d)
            p = inst.params
            I = d.relayed(inst)
            s = time.time()
            for j, nd in d.nodes.items():
                v = (j, "n")
                nd.mem = cheapest_mix(p.memories, d.h_tilde(inst, v) + I.get(v, 0.0), p.C, eta)
                nd.bat = cheapest_mix(p.batteries, p.L * d.charge_per_period(inst, v, I.get(v, 0.0)), p.D, eta)
                if nd.mem is None or nd.bat is None:
                    raise GreedyInfeasible(f"G-NMD/G-NBD node {j}")
            prof["G-NMD/NBD"] = time.time() - s
            d.method = "Greedy"
            d.info.update(time=time.time() - t0, profile=prof, passes=it + 1)
            return d
        return None
    except GreedyInfeasible as e:
        return Design({}, set(), set(), method="Greedy", info={"infeasible": str(e), "time": time.time() - t0})
