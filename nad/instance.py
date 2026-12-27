"""Instance generation and the index sets of the NAD model (Supplementary Sec. S-I)."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from .params import Params, default_params

REGIONS = {  # km x km
    "demo": (5, 4), "S": (10, 8), "M": (15, 14), "L": (20, 18),
}
SEEDS = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]

Device = Tuple[int, str]          # (point j, type k), k in {n, a, r, g}


@dataclass
class Instance:
    name: str
    xy: np.ndarray                   # |N| x 2 coordinates (km)
    f_s: np.ndarray                  # |N| x |S| coverage requirements f_is
    f_g: np.ndarray                  # |N| gateway coverage requirement f_ig
    actuators: List[int]             # points j with xbar_ja = 1
    params: Params
    delta: int = 5
    lam: int = 1
    gamma: int = 1                   # only used when lam >= 2 (1 or lam)
    eps: float = 1.0
    # filled by build()
    dist: np.ndarray = field(default=None, repr=False)

    # ------------------------------------------------------------------
    def __post_init__(self):
        self.build()

    @property
    def N(self) -> int:
        return len(self.xy)

    @property
    def S(self) -> List[str]:
        return list(self.params.sensors)

    @property
    def T(self) -> List[str]:
        return list(self.params.transceivers)

    @property
    def B(self) -> List[str]:
        return list(self.params.batteries)

    @property
    def M(self) -> List[str]:
        return list(self.params.memories)

    def build(self):
        p = self.params
        d = self.xy[:, None, :] - self.xy[None, :, :]
        self.dist = np.sqrt((d ** 2).sum(-1))
        N = self.N
        self.act = set(self.actuators)
        tol = 1e-9
        # sensing status p_jsi and communication status q
        self.p_s = {s: (self.dist <= p.sensor(s)["range"] + tol).astype(int) for s in self.S}
        self.q_t = {t: (self.dist <= p.trx(t)["range"] + tol).astype(int) for t in self.T}
        self.q_k = {k: (self.dist <= p.std(k)["range"] + tol).astype(int) for k in "arg"}
        self.max_range = {"n": max(p.trx(t)["range"] for t in self.T),
                          "a": p.std("a")["range"], "r": p.std("r")["range"]}
        # device sets
        self.V_src: List[Device] = [(j, "n") for j in range(N)] + [(j, "a") for j in self.actuators] \
            + [(j, "r") for j in range(N)]
        self.V_rel: List[Device] = [(j, "n") for j in range(N)] + [(j, "r") for j in range(N)]
        self.V_gw: List[Device] = [(j, "g") for j in range(N)]
        # candidate links E: source -> relay or gateway within the largest range of the source
        E = []
        for v in self.V_src:
            j, k = v
            R = self.max_range[k] + tol
            for i in np.nonzero(self.dist[j] <= R)[0]:
                i = int(i)
                for l in ("n", "r", "g"):
                    w = (i, l)
                    if w != v:
                        E.append((v, w))
        self.E = E
        self.out: Dict[Device, List[Device]] = {v: [] for v in self.V_src}
        self.inn: Dict[Device, List[Device]] = {w: [] for w in self.V_rel + self.V_gw}
        for v, w in E:
            self.out[v].append(w)
            self.inn[w].append(v)
        # gateways that can serve point j (q_igj = 1)
        self.gw_cover = {j: [int(i) for i in np.nonzero(self.q_k["g"][:, j])[0]] for j in range(N)}

    def lam_of(self, v: Device) -> int:
        """Required number of disjoint routes of source v: lambda, capped by the number of
        vertex-disjoint routes that the geometry permits at all, i.e. with a sensor node with the
        longest-range transceiver, a router and a gateway at every candidate point (gateway
        capacity gamma).  The cap is independent of any design; it matters only for isolated
        points, e.g. an actuator with a single candidate point in its range."""
        if self.lam < 2:
            return 1
        if not hasattr(self, "_lamcap"):
            self._lamcap = {}
        if v not in self._lamcap:
            self._lamcap[v] = self._geometric_cap(v)
        return self._lamcap[v]

    def _geometric_cap(self, o: Device) -> int:
        import networkx as nx
        p = self.params
        rmax = {"n": max(p.trx(t)["range"] for t in self.T), "r": p.std("r")["range"], "a": p.std("a")["range"]}
        sink, src = ("SINK",), ("SRC",)
        if not hasattr(self, "_capbase"):
            H = nx.DiGraph()
            for i in range(self.N):
                for k in "nr":
                    H.add_edge(((i, k), "in"), ((i, k), "out"), capacity=1)
                    for w in range(self.N):
                        if self.dist[i, w] <= rmax[k] + 1e-9:
                            for kk in "nrg":
                                if (w, kk) != (i, k):
                                    H.add_edge(((i, k), "out"), ((w, kk), "in"), capacity=1)
                H.add_edge(((i, "g"), "in"), sink, capacity=self.gamma)
            self._capbase = H
        H = self._capbase
        if o[1] in "nr":
            H[(o, "in")][(o, "out")]["capacity"] = 0
        heads = [((w, kk), "in") for w in range(self.N) if self.dist[o[0], w] <= rmax[o[1]] + 1e-9
                 for kk in "nrg" if (w, kk) != o]
        for h in heads:
            H.add_edge(src, h, capacity=1)
        from networkx.algorithms.flow import edmonds_karp
        R = edmonds_karp(H, src, sink, cutoff=self.lam)
        H.remove_node(src)
        if o[1] in "nr":
            H[(o, "in")][(o, "out")]["capacity"] = 1
        return int(min(self.lam, R.graph["flow_value"]))

    # link availability for a standard source (1 by construction) or the
    # transceiver-dependent availability of a sensor node
    def link_trx(self, v: Device, w: Device) -> Dict[str, int]:
        j, i = v[0], w[0]
        return {t: int(self.q_t[t][j, i]) for t in self.T}

    def summary(self) -> str:
        return (f"{self.name}: |N|={self.N}, actuators={len(self.actuators)}, |V_src|={len(self.V_src)}, "
                f"|E|={len(self.E)}, delta={self.delta}, lambda={self.lam}, eps={self.eps}")


def generate(size: str, N: int, seed_id: int = 0, params: Params | None = None, **kw) -> Instance:
    """Random instance following the generator of the original repository:
    uniform points, f_is ~ Bernoulli(0.5) with at least one requirement per
    point, |N|/4 actuators at random points, f_ig = 1."""
    params = params or default_params()
    W, H = REGIONS[size]
    rs = np.random.RandomState(SEEDS[seed_id % len(SEEDS)] + 1000 * (seed_id // len(SEEDS)))
    rnd = random.Random(SEEDS[seed_id % len(SEEDS)] / 2 + seed_id // len(SEEDS))
    S = len(params.sensors)
    xy = np.column_stack([rs.uniform(0, W, N), rs.uniform(0, H, N)])
    f_s = np.zeros((N, S), dtype=int)
    for j in range(N):
        while f_s[j].sum() == 0:
            f_s[j] = rs.randint(0, 2, size=S)
    acts = sorted(rnd.sample(range(N), N // 4))
    name = f"{size}{N}-{seed_id}"
    return Instance(name, xy, f_s, np.ones(N, dtype=int), acts, params, **kw)
