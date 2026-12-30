"""Generate every result table and figure of the article from the JSONL result files.

  python experiments/report.py --res results --out report

Output (each table file holds the tabular body rows, ready to paste between \\midrule and \\bottomrule
of the corresponding table in the LaTeX sources; figures are PDF + PNG):

  main article
    tab_V_compare.tex        Table V   (results for S, M, L instances)
    tab_VI_fault.tex         Table VI  (connectivity retention, DeNAD, lambda/gamma variants)
    Fig. 4                   run experiments/plot_designs.py
  supplementary material
    fig_S1_gaps.pdf          Fig. S1   (certified gaps by size)
    fig_S2_profile.pdf       Fig. S2   (DeNAD CPU time per stage)
    tab_SXI_failures.tex     Table S-XI   (all failure models, all instances, both methods)
    tab_SXII_stats.tex       Table S-XII  (design statistics per size and method)
    tab_SXIII_tradeoff.tex   Table S-XIII (sensitivity to lambda, gamma, delta, epsilon)
    tab_SXIV_highrate.tex    Table S-XIV  (high-rate scenario)
  summary.txt                the numbers quoted in the text (gap ranges, cost increases, ...)

Missing result files are skipped.  All averages are over the instances for which the method
returned a feasible design; the number of such instances is reported where it can differ.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from statistics import mean

L_PERIODS = 34560
ORDER = "DSML"


def load(path):
    """Read <name>.jsonl and every <name>_*.jsonl next to it (one file per parallel job)."""
    import glob
    stem = path[:-len(".jsonl")]
    files = sorted(fn for fn in set(glob.glob(path) + glob.glob(stem + "_*.jsonl")) if "pilot" not in os.path.basename(fn))
    rows = {}
    for line in (ln for fn in files for ln in open(fn)):
        if line.strip():
            r = json.loads(line)
            rows[r["key"]] = r          # last record per key wins
    return list(rows.values())


def f(x, d=1):
    return "--" if x is None else f"{x:.{d}f}"


def fi(x):
    return "--" if x is None else f"{x:,.0f}".replace(",", "{,}")


def size_of(name):
    return name.split("-")[0]


def size_key(s):
    return (ORDER.index(s[0]) if s[0] in ORDER else 9, int(s[1:] or 0))


def gap(c, lb):
    return None if c is None or lb is None or c <= 0 else 100.0 * (c - lb) / c


def m(vals):
    vals = [v for v in vals if v is not None]
    return mean(vals) if vals else None


def feasible(r):
    return bool(r and r.get("feasible") and r.get("cost") is not None)


def write(out, name, lines):
    open(os.path.join(out, name), "w").write("\n".join(lines) + "\n")


def plt_or_none():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


# ------------------------------------------------------------------ comparison (Table V, S-XII, Figs. S1-S2)
def by_instance(rows):
    by = defaultdict(dict)
    for r in rows:
        by[r["instance"]][r["method"]] = r
    return by


def lower_bound(mm):
    return max([x.get("bound") or 0 for k, x in mm.items() if k.startswith("CNAD")] or [0]) or None


def table_V(rows, out, summ):
    by = by_instance(rows)
    sizes = defaultdict(list)
    for inst, mm in by.items():
        sizes[size_of(inst)].append(mm)

    def st(L, meth):
        nf = nopt = 0
        gaps, times = [], []
        for mm in L:
            r = mm.get(meth)
            if not feasible(r):
                continue
            nf += 1
            nopt += r.get("status") == "optimal"
            gaps.append(gap(r["cost"], lower_bound(mm)))
            times.append(r.get("time"))
        return nf, nopt, m(gaps), m(times)
    lines, rng = [], defaultdict(list)
    prev = None
    for s in sorted(sizes, key=size_key):
        if prev and prev != s[0]:
            lines.append(r"\midrule")
        prev = s[0]
        L = sizes[s]
        c, w, dn, gr = (st(L, k) for k in ("CNAD", "CNAD-WS", "DeNAD", "Greedy"))
        for k, v in (("CNAD", c), ("CNAD-WS", w), ("DeNAD", dn), ("Greedy", gr)):
            if v[2] is not None:
                rng[k].append(v[2])
        lines.append(f"{s} & {c[0]} & {c[1]} & {f(c[2])} & {f(c[3],0)} & {w[1]} & {f(w[2])} & {f(w[3],0)} & "
                     f"{dn[0]} & {f(dn[2])} & {f(dn[3])} & {gr[0]} & {f(gr[2])} & {f(gr[3],2)}\\\\")
    write(out, "tab_V_compare.tex", lines)
    for k, v in rng.items():
        summ.append(f"Table V  {k:8s} mean gap per size: {min(v):.1f}--{max(v):.1f} %")
    tot = defaultdict(int)
    for mm in by.values():
        for k, r in mm.items():
            tot[k] += feasible(r)
    summ.append(f"Table V  instances: {len(by)}; feasible designs per method: {dict(tot)}")


def table_SXII(rows, out):
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if feasible(r):
            for k in ("n_nodes", "n_routers", "n_gateways", "avg_hops", "max_hops", "max_util", "min_life"):
                acc[(size_of(r["instance"]), r["method"])][k].append(r.get(k))
    lines = []
    meths = ["CNAD", "CNAD-WS", "DeNAD", "Greedy"]
    names = {"CNAD": r"\CNAD", "CNAD-WS": r"\CNAD-WS", "DeNAD": r"\DeNAD", "Greedy": "Greedy"}
    for s in sorted({k[0] for k in acc}, key=size_key):
        first = True
        for meth in meths:
            d = acc.get((s, meth))
            if not d:
                continue
            lab = s if first else ""
            first = False
            mx = max(x for x in d["max_hops"] if x is not None)
            life = min(x for x in d["min_life"] if x is not None) / L_PERIODS
            lines.append(f"{lab} & {names[meth]} & {f(m(d['n_nodes']))} & {f(m(d['n_routers']))} & "
                         f"{f(m(d['n_gateways']))} & {f(m(d['avg_hops']),2)} & {mx} & "
                         f"{f(100*max(d['max_util']),2)} & {f(life,2)}\\\\")
    write(out, "tab_SXII_stats.tex", lines)


def fig_S1(rows, out):
    plt = plt_or_none()
    if plt is None:
        return
    by = by_instance(rows)
    meths = ["CNAD", "CNAD-WS", "DeNAD", "Greedy"]
    data = defaultdict(lambda: defaultdict(list))
    for inst, mm in by.items():
        lb = lower_bound(mm)
        for k in meths:
            r = mm.get(k)
            if feasible(r) and lb:
                data[size_of(inst)][k].append(gap(r["cost"], lb))
    sizes = sorted(data, key=size_key)
    if not sizes:
        return
    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    w = 0.18
    cols = ["#2a6fdb", "#7fa7ef", "#d1495b", "#00a087"]
    for i, k in enumerate(meths):
        pos = [x + (i - 1.5) * w for x in range(len(sizes))]
        vals = [data[s][k] or [float("nan")] for s in sizes]
        bp = ax.boxplot(vals, positions=pos, widths=w * 0.9, patch_artist=True, showfliers=False)
        for b in bp["boxes"]:
            b.set(facecolor=cols[i], lw=0.5)
        ax.plot([], [], color=cols[i], lw=4, label=k)
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels(sizes, fontsize=7)
    ax.set_ylabel("certified gap (%)", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.set_ylim(bottom=-0.5, top=ax.get_ylim()[1] * 1.25)
    ax.legend(fontsize=6, ncol=4, frameon=False, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_S1_gaps.{ext}"), dpi=200)


def fig_S2(rows, out):
    plt = plt_or_none()
    if plt is None:
        return
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["method"] == "DeNAD" and r.get("profile"):
            for k, v in r["profile"].items():
                acc[size_of(r["instance"])][k].append(v)
    if not acc:
        return
    stages = ["GD", "SD", "NTD", "RD", "CF", "RD+CF", "RD+CF+GD", "NMD/NBD"]
    sizes = sorted(acc, key=size_key)
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    bottom = [0.0] * len(sizes)
    for st in stages:
        h = [m(acc[s][st]) or 0.0 for s in sizes]
        if any(h):
            ax.bar(sizes, h, bottom=bottom, label=st, width=0.6)
            bottom = [b + x for b, x in zip(bottom, h)]
    ax.set_ylabel("CPU s", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, ncol=2, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_S2_profile.{ext}"), dpi=200)


# ------------------------------------------------------------------ failures (Table VI, S-XI)
def lg(key):
    tail = key.split("|")[-1]                 # e.g. lam2g1
    lam, gam = tail[3:].split("g")
    return int(lam), int(gam)


def table_VI_SXI(rows, out, summ):
    cols = ["RND-5", "RND-10", "RND-20", "RTR-1", "GW-1", "AP-worst"]
    lines = []
    for inst in sorted({r["instance"] for r in rows}):
        first = True
        for meth in ("DeNAD", "Greedy"):
            for lam, gam in ((1, 1), (2, 2), (2, 1)):
                r = next((x for x in rows if x["instance"] == inst and x["method"] == meth
                          and lg(x["key"]) == (lam, gam)), None)
                if r is None:
                    continue
                lab = inst if first else ""
                first = False
                name = (r"\DeNAD" if meth == "DeNAD" else "Greedy") + \
                    (r", $\lambda=1$" if lam == 1 else (r", $\lambda=\gamma=2$" if gam == 2 else r", $\lambda=2,\gamma=1$"))
                fl = r.get("failures")
                if not feasible(r) or not fl:
                    lines.append(f"{lab} & {name} & \\multicolumn{{10}}{{l}}{{no design within the time budget}}\\\\")
                    continue
                cells = " & ".join(f"{100*fl[c]['conn']:.1f}/{100*fl[c]['cov']:.1f}" for c in cols[:3]) + " & " + \
                    " & ".join(f"{100*fl[c]['conn']:.1f}/{100*fl[c]['cov']:.0f}" for c in cols[3:])
                lines.append(f"{lab} & {name} & {fi(r['cost'])} & {r['n_routers']}/{r['n_gateways']} & {cells} & "
                             f"{fl['n_AP']} & {100*fl['ENG-10']['conn']:.1f}/{100*fl['ENG-10']['cov']:.1f}\\\\")
        lines.append(r"\midrule")
    if lines and lines[-1] == r"\midrule":
        lines.pop()
    write(out, "tab_SXI_failures.tex", lines)
    # Table VI of the main article: DeNAD, mean over instances
    lines6, base = [], {}
    labs = {(1, 1): r"$\lambda=1$", (2, 2): r"$\lambda=2$, $\gamma=\lambda$", (2, 1): r"$\lambda=2$, $\gamma=1$"}
    for lam, gam in ((1, 1), (2, 2), (2, 1)):
        R = [x for x in rows if x["method"] == "DeNAD" and lg(x["key"]) == (lam, gam) and feasible(x) and x.get("failures")]
        lab = labs[(lam, gam)]
        if not R:
            lines6.append(f"{lab} & \\multicolumn{{6}}{{l}}{{no design}}\\\\")
            continue
        v = {c: m([100 * x["failures"][c]["conn"] for x in R]) for c in ("RND-10", "RTR-1", "GW-1", "AP-worst", "ENG-10")}
        base[(lam, gam)] = {x["instance"]: x["cost"] for x in R}
        lines6.append(f"{lab} & {f(v['RND-10'])} & {f(v['RTR-1'])} & {f(v['GW-1'])} & {f(v['AP-worst'])} & "
                      f"{f(v['ENG-10'])} & {fi(m([x['cost'] for x in R]))}\\\\")
        casc = max(x["failures"]["RTR-1"]["cascade"] for x in R)
        gwc = max(x["failures"]["GW-1"]["cascade"] for x in R)
        nap = [x["failures"]["n_AP"] for x in R]
        r20 = [100 * x["failures"]["RND-20"]["conn"] for x in R]
        summ.append(f"Table VI {lab:28s} n={len(R)}: max RTR-1 cascade {casc}, max GW-1 cascade {gwc}, "
                    f"n_AP {min(nap)}-{max(nap)}, RND-20 conn {min(r20):.1f}-{max(r20):.1f} %")
    for key in ((2, 2), (2, 1)):
        if (1, 1) in base and key in base:
            inc = [100 * (base[key][i] / base[(1, 1)][i] - 1) for i in base[key] if i in base[(1, 1)]]
            if inc:
                summ.append(f"Table VI cost increase (lambda,gamma)={key} vs lambda=1: "
                            f"{min(inc):.1f}--{max(inc):.1f} % (mean {mean(inc):.1f})")
    write(out, "tab_VI_fault.tex", lines6)


# ------------------------------------------------------------------ trade-offs (S-XIII)
SETTINGS = [("lam1g1d5e1.0", "base"), ("lam2g2d5e1.0", r"$\lambda=\gamma=2$"), ("lam2g1d5e1.0", r"$\lambda=2,\gamma=1$"),
            ("lam3g3d5e1.0", r"$\lambda=\gamma=3$"), ("lam1g1d3e1.0", r"$\delta=3$"), ("lam1g1d4e1.0", r"$\delta=4$"),
            ("lam1g1d7e1.0", r"$\delta=7$"), ("lam1g1d5e0.5", r"$\varepsilon=0.5$"), ("lam1g1d5e0.25", r"$\varepsilon=0.25$")]


def table_SXIII(rows, out, summ):
    lines = []
    nseeds = len({r["instance"] for r in rows})
    basecost = {}
    for tag, lab in SETTINGS:
        cells = []
        for meth in ("DeNAD", "Greedy"):
            R = [x for x in rows if x["method"] == meth and x["key"].endswith("|" + tag) and feasible(x)]
            if not R:
                cells.append(r"\multicolumn{4}{l}{no feasible design found}")
                continue
            cost = m([x["cost"] for x in R])
            if tag == SETTINGS[0][0]:
                basecost[meth] = cost
            elif meth in basecost:
                summ.append(f"Table S-XIII {meth:6s} {tag:14s} cost {100*(cost/basecost[meth]-1):+.1f} % vs base "
                            f"({len(R)}/{nseeds} feasible)")
            nf = "" if len(R) == nseeds else f"$^{{{len(R)}}}$"
            cells.append(f"{fi(cost)}{nf} & {f(m([x['n_routers'] for x in R]),0)}/{f(m([x['n_gateways'] for x in R]),0)} & "
                         f"{f(m([x.get('mean_relayed') for x in R]),2)} & {f(100*m([x['max_util'] for x in R]),2)}")
        lines.append(f"{lab} & " + " & ".join(cells) + r"\\")
    lines.append(f"% superscript = number of feasible instances out of {nseeds}")
    write(out, "tab_SXIII_tradeoff.tex", lines)


# ------------------------------------------------------------------ high rate (S-XIV)
def table_SXIV(rows, out):
    lines = []
    scales = sorted({int(r["key"].split("|x")[-1]) for r in rows})
    for scale in scales:
        R = {meth: [x for x in rows if x["method"] == meth and x["key"].endswith(f"|x{scale}") and feasible(x)]
             for meth in ("DeNAD", "Greedy")}
        if not R["DeNAD"] and not R["Greedy"]:
            lines.append(f"$\\times{scale}$ & \\multicolumn{{5}}{{l}}{{infeasible (both methods)}}\\\\")
            continue

        nall = {meth: len([x for x in rows if x["method"] == meth and x["key"].endswith(f"|x{scale}")])
                for meth in ("DeNAD", "Greedy")}

        def g(meth, k, mult=1.0, d=1, integer=False):
            v = m([x.get(k) for x in R[meth]])
            if v is None:
                return "--"
            s = fi(v) if integer else f(v * mult, d)
            if integer and len(R[meth]) < nall[meth]:        # superscript: feasible instances
                s += f"$^{{{len(R[meth])}}}$"
            return s
        life = min([x.get("min_life") for x in R["DeNAD"] + R["Greedy"] if x.get("min_life")] or [None]) \
            if (R["DeNAD"] or R["Greedy"]) else None
        lines.append(f"$\\times{scale}$ & {g('DeNAD','cost',integer=True)} / {g('Greedy','cost',integer=True)} & "
                     f"{g('DeNAD','bat_units',d=0)} / {g('Greedy','bat_units',d=0)} & "
                     f"{g('DeNAD','mem_util',100)} / {g('Greedy','mem_util',100)} & "
                     f"{g('DeNAD','max_util',100)} / {g('Greedy','max_util',100)} & {fi(life)}\\\\")
    write(out, "tab_SXIV_highrate.tex", lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--out", default="report")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summ = []
    comp = load(os.path.join(a.res, "compare.jsonl"))
    if comp:
        table_V(comp, a.out, summ)
        table_SXII(comp, a.out)
        fig_S1(comp, a.out)
        fig_S2(comp, a.out)
    fail = load(os.path.join(a.res, "failures.jsonl"))
    if fail:
        table_VI_SXI(fail, a.out, summ)
    trade = load(os.path.join(a.res, "tradeoff.jsonl"))
    if trade:
        table_SXIII(trade, a.out, summ)
    high = load(os.path.join(a.res, "highrate.jsonl"))
    if high:
        table_SXIV(high, a.out)
    for r in sorted(load(os.path.join(a.res, "demo.jsonl")), key=lambda x: x["method"]):
        if r.get("cost") is not None:
            summ.append(f"Instance D {r['method']:7s} cost {r['cost']:.1f}  time {r['time']:.2f} s  "
                        f"routers {r['n_routers']}  gateways {r['n_gateways']}  status {r.get('status')}")
    write(a.out, "summary.txt", summ)
    print("\n".join(summ))
    print("tables and figures written to", a.out)


if __name__ == "__main__":
    main()
