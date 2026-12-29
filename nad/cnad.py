"""Revised CNAD model (Supplementary Sec. S-II) and its restricted versions used by
the DeNAD stages RD and CF (Sec. S-III).

One builder covers all cases:
  * CNAD:      everything free, memory and batteries modelled exactly.
  * RD:        sensor nodes, sensors, transceivers and gateways fixed; routers and
               routes free; airtime/memory/battery bounds (S92)-(S94) with slack.
  * CF:        all devices fixed; routes and clusters free; load balance.
  * RD+CF:     joint version used when CF is infeasible for the routers of RD.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Set

from .design import Design, Node
from .instance import Device, Instance
from .milp import INF, Model, add, const, lin


class NADModel:
    def __init__(self, inst: Instance, *, fixed: Optional[Design] = None, fix_routers: bool = False,
                 clusters: bool = True, redundancy: bool = True, objective: str = "cost",
                 slack: bool = False, free_gateways: bool = False, flow_sources=None):
        """fixed: a partial design whose nodes (sensors, transceiver) and gateways are fixed.
        fix_routers: also fix the routers of `fixed`.  slack: use (S92)-(S94) with sigma."""
        self.inst, self.fixed, self.fix_routers = inst, fixed, fix_routers
        self.clusters, self.objective, self.slack = clusters, objective, slack
        self.redundancy = redundancy and inst.lam >= 2
        self.free_gw = free_gateways
        self.flow_sources = flow_sources
        self.m = Model(f"NAD-{objective}")
        self._build()

    # ------------------------------------------------------------------
    def _bounds(self):
        inst, p = self.inst, self.inst.params
        H = p.H
        self.hbar = max(p.packetize(H), p.std("a")["h_tilde"], p.std("r")["h_tilde"])
        self.mubar = max(p.mu_n + p.P * max(p.sensor(s)["mu"] for s in inst.S), p.std("a")["mu"], p.std("r")["mu"])
        self.Wbar = self.hbar + self.mubar
        self.nbar = 2 * inst.N + len(inst.actuators)
        self.Zbar = self.nbar * self.hbar
        self.Obar = self.nbar * self.Wbar
        kmax = max(p.trx(t)["kappa"] for t in inst.T)
        self.GammaE = max(p.trx(t)["e_a"] for t in inst.T) + p.P * max(p.sensor(s)["e"] for s in inst.S) \
            + kmax * max(max(p.trx(t)["e_rx"], p.trx(t)["e_tx"]) for t in inst.T)
        self.Fmax = p.frames(H)

    def _build(self):
        inst, p, m = self.inst, self.inst.params, self.m
        self._bounds()
        N, fx = inst.N, self.fixed
        self.v = {}  # name -> index or dict

        # ---------------- placement and configuration -----------------
        def bvar(name):
            return m.var(vtype="B", name=name)

        self.xn, self.xr, self.xg, self.s, self.t, self.mm, self.bb, self.F = {}, {}, {}, {}, {}, {}, {}, {}
        for j in range(N):
            if fx is None:
                self.xn[j] = {bvar(f"xn{j}"): 1.0}
                self.xg[j] = {bvar(f"xg{j}"): 1.0}
                for s in inst.S:
                    self.s[j, s] = {bvar(f"s{j},{s}"): 1.0}
                for t in inst.T:
                    self.t[j, t] = {bvar(f"t{j},{t}"): 1.0}
                for mm in inst.M:
                    self.mm[j, mm] = m.var(0, p.C, "I", name=f"m{j},{mm}")
                for b in inst.B:
                    self.bb[j, b] = m.var(0, p.D, "I", name=f"b{j},{b}")
                self.F[j] = {m.var(0, self.Fmax, "I", name=f"F{j}"): 1.0}
            else:
                nd = fx.nodes.get(j)
                self.xn[j] = {None: 1.0} if nd else {}
                # free_gateways: the gateways of GD stay, additional gateways may be opened
                self.xg[j] = {None: 1.0} if j in fx.gateways else ({bvar(f"xg{j}"): 1.0} if self.free_gw else {})
                for s in inst.S:
                    self.s[j, s] = {None: 1.0} if nd and s in nd.sensors else {}
                for t in inst.T:
                    self.t[j, t] = {None: 1.0} if nd and nd.trx == t else {}
                self.F[j] = {None: float(p.frames(sum(p.sensor(s)["h"] for s in nd.sensors)))} if nd else {}
            if fx is not None and self.fix_routers:
                self.xr[j] = {None: 1.0} if j in fx.routers else {}
            else:
                self.xr[j] = {bvar(f"xr{j}"): 1.0}

        def X(v: Device) -> Dict:
            j, k = v
            if k == "n": return self.xn[j]
            if k == "r": return self.xr[j]
            if k == "g": return self.xg[j]
            return {None: 1.0} if j in inst.act else {}
        self.X = X

        def possible(v: Device) -> bool:
            return bool(X(v))

        # derived traffic expressions
        def h(j):
            e = {}
            for s in inst.S:
                add(e, self.s[j, s], p.sensor(s)["h"])
            return e

        def ht(v):
            j, k = v
            if k == "n":
                e = h(j)
                add(e, self.F[j], p.omega)
                return e
            e = {}
            add(e, X(v), p.std(k)["h_tilde"])
            return e

        def mu(v):
            j, k = v
            e = {}
            if k == "n":
                add(e, self.xn[j], p.mu_n)
                for s in inst.S:
                    add(e, self.s[j, s], p.sensor(s)["mu"])
            else:
                add(e, X(v), p.std(k)["mu"])
            return e
        self.ht, self.mu = ht, mu

        # ---------------- (F1) node composition -------------------------
        if fx is None:
            for j in range(N):
                for s in inst.S:
                    m.le(lin((1, self.s[j, s]), (-1, self.xn[j])), 0, "S4")
                e = lin(*((-1, self.s[j, s]) for s in inst.S)); add(e, self.xn[j]); m.le(e, 0, "S5")
                m.le(lin(*((1, self.s[j, s]) for s in inst.S)), p.P, "S6")
                e = lin(*((p.sensor(s)["volume"], self.s[j, s]) for s in inst.S)); add(e, self.xn[j], -p.V_bar)
                m.le(e, 0, "S7")
                e = lin(*((1, self.t[j, t]) for t in inst.T)); add(e, self.xn[j], -1); m.eq(e, 0, "S8")
                e = lin(*((-1, self.mm[j, q]) for q in inst.M)); add(e, self.xn[j]); m.le(e, 0, "S9")
                m.le(lin(*((1, self.mm[j, q]) for q in inst.M)), p.C, "S10")
                e = lin(*((-1, self.bb[j, b]) for b in inst.B)); add(e, self.xn[j]); m.le(e, 0, "S11")
                m.le(lin(*((1, self.bb[j, b]) for b in inst.B)), p.D, "S12")
                # (F2) coverage
            for i in range(N):
                for si, s in enumerate(inst.S):
                    if inst.f_s[i, si] > 0:
                        e = {}
                        for j in range(N):
                            if inst.p_s[s][j, i]:
                                add(e, self.s[j, s])
                        m.ge(e, inst.f_s[i, si], "S13")
                # frames
            for j in range(N):
                e = {}; add(e, self.F[j], p.P_pay); add(e, h(j), -1); m.ge(e, 0, "S28")
                e = {}; add(e, self.F[j]); add(e, self.xn[j], -1); m.ge(e, 0, "S29")
                # (S28) upper part: F_j = ceil(h_j / P_pay); without it the solver could add empty
                # frames (padding) and inflate gateway loads to satisfy the balance bounds
                e = {}; add(e, self.F[j], p.P_pay); add(e, h(j), -1); add(e, self.xn[j], -(p.P_pay - 1e-3))
                m.le(e, 0, "S28b")
        # (F3) gateway coverage of every possible source
        for v in inst.V_src:
            if not possible(v) or (fx is not None and v[1] != "r" and not self.free_gw):
                continue  # with fixed gateways, coverage of fixed devices was ensured by GD
            i = v[0]
            e = {}
            for j in range(N):
                if inst.q_k["g"][j, i]:
                    add(e, self.xg[j])
            add(e, X(v), -inst.f_g[i])
            if any(a for k, a in e.items() if k is not None):
                m.ge(e, 0, "S14")
            elif X(v).get(None, 0) > 0 and inst.f_g[i] > 0:
                m.ge(e, 0, "S14")

        # ---------------- (F4) routing -----------------------------------
        self.y, self.z, self.d = {}, {}, {}
        for v in inst.V_src:
            if possible(v):
                self.d[v] = m.var(0, inst.delta, "C", name=f"d{v}")
        for (v, w) in inst.E:
            if not (possible(v) and possible(w)):
                continue
            j, k = v
            i = w[0]
            # link availability
            if k == "n":
                ell = {}
                for t in inst.T:
                    if inst.q_t[t][j, i]:
                        add(ell, self.t[j, t])
                if not ell:
                    continue
            else:
                if inst.dist[j, i] > p.std(k)["range"] + 1e-9:
                    continue
                ell = None
            yv = m.var(vtype="B", name=f"y{v}{w}")
            self.y[v, w] = yv
            m.le(lin((1, yv), (-1, X(v))), 0, "S15")
            m.le(lin((1, yv), (-1, X(w))), 0, "S16")
            if ell is not None and not (len(ell) == 1 and None in ell):
                e = lin((1, yv)); add(e, ell, -1); m.le(e, 0, "S17")
            zv = m.var(0, self.Zbar, "C", name=f"z{v}{w}")
            self.z[v, w] = zv
            m.le(lin((1, zv), (-self.Zbar, yv)), 0, "S35")
            dv = self.d[v]
            if w[1] == "g":  # d_w = 0 at gateways (S19)
                m.ge(lin((1, dv), (-(inst.delta + 1), yv)), 1 - (inst.delta + 1), "S20")
            else:
                m.ge(lin((1, dv), (-1, self.d[w]), (-(inst.delta + 1), yv)), 1 - (inst.delta + 1), "S20")
        self.out = {v: [w for w in inst.out.get(v, []) if (v, w) in self.y] for v in inst.V_src}
        self.inn = {w: [] for w in inst.V_rel + inst.V_gw}
        for (v, w) in self.y:
            self.inn[w].append(v)
        for v in inst.V_src:
            if not possible(v):
                continue
            e = lin(*((1, self.y[v, w]) for w in self.out[v])); add(e, X(v), -1)
            m.eq(e, 0, f"S18{v}")
            e = lin((1, self.d[v])); add(e, X(v), -inst.delta); m.le(e, 0, "S21")

        # ---------------- (F6) traffic --------------------------------------
        def IN(v):
            return lin(*((1, self.z[u, v]) for u in self.inn.get(v, [])))
        self.IN = IN
        for v in inst.V_src:
            if not possible(v):
                continue
            e = lin(*((1, self.z[v, w]) for w in self.out[v]))
            add(e, IN(v), -1); add(e, ht(v), -1)
            m.eq(e, 0, "S34")

        def OUT(v):
            e = dict(ht(v)); add(e, IN(v)); return e
        self.OUT = OUT

        # ---------------- (F7) airtime, memory, lifetime ---------------------
        self.sigma = {}
        self.Ehat = {}
        for j in range(N):
            v = (j, "n")
            if not possible(v):
                continue
            air = OUT(v); add(air, IN(v)); add(air, mu(v))
            if fx is None:
                e = dict(air)
                for t in inst.T:
                    add(e, self.t[j, t], -p.trx(t)["kappa"])
                m.le(e, 0, "S38")
                # memory
                e = lin(*((p.memories[q][1], self.mm[j, q]) for q in inst.M))
                add(e, ht(v), -1); add(e, IN(v), -1); m.ge(e, 0, "S41")
                # energy
                Eh = m.var(0, INF, "C", name=f"Ehat{j}")
                self.Ehat[j] = Eh
                for t in inst.T:
                    tr = p.trx(t)
                    e = lin((1, Eh))
                    add(e, self.t[j, t], -tr["e_a"])
                    for s in inst.S:
                        add(e, self.s[j, s], -p.sensor(s)["e"])
                    add(e, IN(v), -tr["e_rx"]); add(e, mu(v), -tr["e_rx"]); add(e, OUT(v), -tr["e_tx"])
                    add(e, self.t[j, t], -self.GammaE); const(e, self.GammaE)
                    m.ge(e, 0, "S42")
                e = lin(*((p.batteries[b][1], self.bb[j, b]) for b in inst.B)); add(e, {Eh: 1.0}, -p.L)
                m.ge(e, 0, "S44")
            else:
                nd = fx.nodes[j]
                tr = p.trx(nd.trx)
                sg = m.var(0, INF, "C", name=f"sigma{j}") if self.slack else None
                self.sigma[j] = sg
                e = dict(air)
                if sg is not None: add(e, sg, -1)
                m.le(e, tr["kappa"], "S92")
                if True:  # (S93)-(S94): largest memory and battery that fit
                    Om = max(q[1] for q in p.memories.values())
                    Em = max(q[1] for q in p.batteries.values())
                    e = dict(ht(v)); add(e, IN(v))
                    if sg is not None: add(e, sg, -1)
                    m.le(e, p.C * Om, "S93")
                    e = {}
                    const(e, tr["e_a"] + sum(p.sensor(s)["e"] for s in nd.sensors))
                    add(e, IN(v), tr["e_rx"]); add(e, mu(v), tr["e_rx"]); add(e, OUT(v), tr["e_tx"])
                    if sg is not None: add(e, sg, -(tr["e_rx"] + tr["e_tx"]))
                    m.le(e, p.D * Em / p.L, "S94")
        for j in range(N):
            for k in ("a", "r"):
                v = (j, k)
                if not possible(v):
                    continue
                sd = p.std(k)
                air = OUT(v); add(air, IN(v)); add(air, mu(v)); add(air, X(v), -sd["kappa"])
                m.le(air, 0, "S39")
                if sd["E_std"] < INF:
                    e = {}
                    add(e, X(v), p.L * sd["e_a"]); add(e, IN(v), p.L * sd["e_rx"]); add(e, mu(v), p.L * sd["e_rx"])
                    add(e, OUT(v), p.L * sd["e_tx"])
                    m.le(e, sd["E_std"], "S45")

        # ---------------- (F5) clusters and (F8) balance ----------------------
        self.u, self.psi, self.O = {}, {}, {}
        if self.clusters:
            gpos = [i for i in range(N) if possible((i, "g"))]
            for v in inst.V_src:
                if not possible(v):
                    continue
                j = v[0]
                cov = [i for i in inst.gw_cover[j] if possible((i, "g"))]
                e = {}
                for i in cov:
                    uv = m.var(vtype="B", name=f"u{v},{i}")
                    self.u[v, i] = uv
                    add(e, uv)
                    m.le(lin((1, uv), (-1, self.xg[i])), 0, "S23")
                add(e, X(v), -1)
                m.eq(e, 0, "S22")
                for w in self.out[v]:
                    if w[1] == "g":
                        i = w[0]
                        if (v, i) in self.u:
                            m.ge(lin((1, self.u[v, i]), (-1, self.y[v, w])), 0, "S25")
                        else:
                            m.le(lin((1, self.y[v, w])), 0, "S25x")
            # propagation after all u exist
            for (v, w), yv in self.y.items():
                if w[1] == "g":
                    continue
                j, wj = v[0], w[0]
                for i in set(inst.gw_cover[wj]):
                    if (w, i) not in self.u:
                        continue
                    if (v, i) in self.u:
                        m.ge(lin((1, self.u[v, i]), (-1, self.u[w, i]), (-1, yv)), -1, "S26")
                    else:
                        m.le(lin((1, self.u[w, i]), (1, yv)), 1, "S26x")
            # loads
            for i in gpos:
                self.O[i] = m.var(0, self.Obar, "C", name=f"O{i}")
            for v in inst.V_src:
                if not possible(v):
                    continue
                for i in [i for i in inst.gw_cover[v[0]] if (v, i) in self.u]:
                    ps = m.var(0, self.mubar, "C", name=f"psi{v},{i}")
                    self.psi[v, i] = ps
                    m.le(lin((1, ps), (-self.mubar, self.u[v, i])), 0, "S56")
                    e = lin((1, ps)); add(e, mu(v), -1); m.le(e, 0, "S57")
                    e = lin((1, ps), (-self.mubar, self.u[v, i])); add(e, mu(v), -1); const(e, self.mubar)
                    m.ge(e, 0, "S58")
            for i in gpos:
                e = lin((1, self.O[i]))
                for v in self.inn.get((i, "g"), []):
                    add(e, self.z[v, (i, "g")], -1)
                for (v, ii), ps in self.psi.items():
                    if ii == i:
                        add(e, ps, -1)
                m.eq(e, 0, "S55")
            sumO = lin(*((1, self.O[i]) for i in gpos))
            self.theta = {}
            fixed_g = fx is not None and not self.free_gw
            for i in gpos:
                if fixed_g:
                    G = len(fx.gateways)
                    e = lin((G, self.O[i])); add(e, sumO, -(1 - inst.eps)); m.ge(e, 0, "S62")
                    e = lin((G, self.O[i])); add(e, sumO, -(1 + inst.eps)); m.le(e, 0, "S63")
                    continue
                tsum = {}
                for jj in gpos:
                    th = m.var(0, self.Obar, "C", name=f"theta{i},{jj}")
                    self.theta[i, jj] = th
                    add(tsum, th)
                    e = lin((1, th)); add(e, self.xg[jj], -self.Obar); m.le(e, 0, "S59")
                    m.le(lin((1, th), (-1, self.O[i])), 0, "S60")
                    e = lin((1, th), (-1, self.O[i])); add(e, self.xg[jj], -self.Obar); const(e, self.Obar)
                    m.ge(e, 0, "S61")
                e = dict(tsum); add(e, sumO, -(1 - inst.eps)); add(e, self.xg[i], -self.Obar); const(e, self.Obar)
                m.ge(e, 0, "S62")
                e = dict(tsum); add(e, sumO, -(1 + inst.eps)); m.le(e, 0, "S63")

        # ---------------- (F8) redundancy flows ---------------------------
        if self.redundancy:
            lam, gam = inst.lam, inst.gamma
            self.f = {}
            for o in inst.V_src:
                if not possible(o) or (self.flow_sources is not None and o not in self.flow_sources):
                    continue
                fo = {}
                for (v, w) in self.y:
                    if w == o:
                        continue
                    fv = m.var(0, 1.0, "C", name=f"f{o}{v}{w}")
                    fo[v, w] = fv
                    m.le(lin((1, fv), (-1, X(v))), 0, "S46")
                    m.le(lin((1, fv), (-1, X(w))), 0, "S47")
                    if v[1] == "n":
                        e = lin((1, fv))
                        for t in inst.T:
                            if inst.q_t[t][v[0], w[0]]:
                                add(e, self.t[v[0], t], -1)
                        if not (len(e) == 2 and None in e):
                            m.le(e, 0, "S48")
                e = lin(*((1, fo[o, w]) for w in self.out[o] if (o, w) in fo)); add(e, X(o), -inst.lam_of(o))
                m.eq(e, 0, "S49")
                for v in inst.V_rel:
                    if v == o or not possible(v):
                        continue
                    ein = lin(*((1, fo[u, v]) for u in self.inn.get(v, []) if (u, v) in fo))
                    eout = lin(*((1, fo[v, w]) for w in self.out.get(v, []) if (v, w) in fo))
                    e = dict(ein); add(e, eout, -1); m.eq(e, 0, "S51")
                    e = dict(ein); add(e, X(v), -1); m.le(e, 0, "S52")
                for i in range(N):
                    g = (i, "g")
                    if not possible(g):
                        continue
                    e = lin(*((1, fo[u, g]) for u in self.inn.get(g, []) if (u, g) in fo))
                    if e:
                        add(e, X(g), -gam); m.le(e, 0, "S53")
                self.f[o] = fo
            # degree valid inequality (S54) with chi linearization for sensor nodes
            for v in inst.V_src:
                if not possible(v):
                    continue
                e = {}
                for w in self.out[v]:
                    if v[1] == "n" and fx is None:
                        ch = m.var(0, 1, "C", name=f"chi{v}{w}")
                        qji = {}
                        for t in inst.T:
                            if inst.q_t[t][v[0], w[0]]:
                                add(qji, self.t[v[0], t])
                        m.le(add(lin((1, ch)), X(w), -1), 0, "S64")
                        e2 = lin((1, ch)); add(e2, qji, -1); m.le(e2, 0, "S65")
                        e3 = lin((1, ch)); add(e3, X(w), -1); add(e3, qji, -1); const(e3, 1); m.ge(e3, 0, "S66")
                        add(e, ch)
                    else:
                        add(e, X(w))
                add(e, X(v), -inst.lam_of(v))
                m.ge(e, 0, "S54")

        # ---------------- objective -----------------------------------------
        obj = {}
        if self.objective == "cost":
            for j in range(N):
                add(obj, self.xn[j], p.c_p)
                for s in inst.S:
                    add(obj, self.s[j, s], p.sensor(s)["cost"])
                for t in inst.T:
                    add(obj, self.t[j, t], p.trx(t)["cost"])
                for q in inst.M:
                    if (j, q) in self.mm:
                        add(obj, self.mm[j, q], p.memories[q][0])
                for b in inst.B:
                    if (j, b) in self.bb:
                        add(obj, self.bb[j, b], p.batteries[b][0])
                add(obj, self.xr[j], p.std("r")["cost"])
                add(obj, self.xg[j], p.std("g")["cost"])
        elif self.objective == "routers":
            for j in range(N):
                add(obj, self.xr[j], p.std("r")["cost"])
                if self.free_gw:
                    add(obj, self.xg[j], p.std("g")["cost"])
        elif self.objective == "hops":
            for v, dv in self.d.items():
                add(obj, dv)
        if self.slack:
            Pi = inst.N * p.std("r")["cost"]
            for j, sg in self.sigma.items():
                if sg is not None:
                    add(obj, sg, Pi)
        m.minimize(obj)

    # ------------------------------------------------------------------
    def extract(self, vals) -> Design:
        inst, p, fx = self.inst, self.inst.params, self.fixed
        val = lambda e: sum(a * (vals[k] if k is not None else 1.0) for k, a in e.items())
        nodes = {}
        for j in range(inst.N):
            if val(self.xn[j]) > 0.5:
                if fx is not None:
                    o = fx.nodes[j]
                    nodes[j] = Node(set(o.sensors), o.trx, dict(o.mem), dict(o.bat))
                else:
                    nd = Node({s for s in inst.S if val(self.s[j, s]) > 0.5})
                    nd.trx = next((t for t in inst.T if val(self.t[j, t]) > 0.5), None)
                    nd.mem = {q: int(round(vals[self.mm[j, q]])) for q in inst.M if round(vals[self.mm[j, q]]) > 0}
                    nd.bat = {b: int(round(vals[self.bb[j, b]])) for b in inst.B if round(vals[self.bb[j, b]]) > 0}
                    nodes[j] = nd
        routers = {j for j in range(inst.N) if val(self.xr[j]) > 0.5}
        gws = {j for j in range(inst.N) if val(self.xg[j]) > 0.5}
        parent = {v: w for (v, w), yv in self.y.items() if vals[yv] > 0.5}
        d = Design(nodes, routers, gws, parent)
        d.info["sigma"] = {j: vals[s] for j, s in self.sigma.items() if s is not None and vals[s] > 1e-6}
        return d

    # warm start from a complete design (CNAD-WS)
    def start_from(self, d: Design):
        inst, p = self.inst, self.inst.params
        st: Dict[int, float] = {}

        def setv(e, val):
            ks = [k for k in e if k is not None]
            if len(ks) == 1:
                st[ks[0]] = val
        for j in range(inst.N):
            nd = d.nodes.get(j)
            setv(self.xn[j], 1.0 if nd else 0.0)
            setv(self.xr[j], 1.0 if j in d.routers else 0.0)
            setv(self.xg[j], 1.0 if j in d.gateways else 0.0)
            for s in inst.S:
                setv(self.s[j, s], 1.0 if nd and s in nd.sensors else 0.0)
            for t in inst.T:
                setv(self.t[j, t], 1.0 if nd and nd.trx == t else 0.0)
            for q in inst.M:
                if (j, q) in self.mm:
                    st[self.mm[j, q]] = float(nd.mem.get(q, 0)) if nd else 0.0
            for b in inst.B:
                if (j, b) in self.bb:
                    st[self.bb[j, b]] = float(nd.bat.get(b, 0)) if nd else 0.0
            setv(self.F[j], float(p.frames(d.h(inst, j))) if nd else 0.0)
        I = d.relayed(inst)
        root, hops = d.root_and_hops()
        for (v, w), yv in self.y.items():
            on = d.parent.get(v) == w
            st[yv] = 1.0 if on else 0.0
            st[self.z[v, w]] = (d.h_tilde(inst, v) + I.get(v, 0.0)) if on else 0.0
        for v, dv in self.d.items():
            st[dv] = float(hops.get(v, 0))
        for (v, i), uv in self.u.items():
            st[uv] = 1.0 if root.get(v) == (i, "g") else 0.0
        for (v, i), ps in self.psi.items():
            st[ps] = d.mu(inst, v) if root.get(v) == (i, "g") else 0.0
        loads = {i: 0.0 for i in self.O}
        for v in d.deployed(inst):
            r = root.get(v)
            if r and r[0] in loads:
                loads[r[0]] += d.h_tilde(inst, v) + d.mu(inst, v)
        for i, Oi in self.O.items():
            st[Oi] = loads[i]
        for (i, jj), th in getattr(self, "theta", {}).items():
            st[th] = loads[i] if jj in d.gateways else 0.0
        for j, Eh in self.Ehat.items():
            if j in d.nodes:
                st[Eh] = d.charge_per_period(inst, (j, "n"), I.get((j, "n"), 0.0))
            else:
                st[Eh] = 0.0
        self.m.set_start(st)

    def solve(self, **kw):
        res = self.m.solve(**kw)
        design = self.extract(res.values) if res.has_solution else None
        return res, design


def solve_cnad(inst: Instance, solver="highs", time_limit=300.0, warm: Optional[Design] = None,
               threads: int = 1, verbose=False):
    model = NADModel(inst)
    if warm is not None:
        model.start_from(warm)
    res, d = model.solve(solver=solver, time_limit=time_limit, threads=threads, verbose=verbose)
    if d is not None:
        d.method = "CNAD-WS" if warm is not None else "CNAD"
        d.info.update(status=res.status, bound=res.bound, gap=res.gap, time=res.time,
                      nvars=model.m.nvars, nrows=len(model.m.rows))
    return res, d, model
