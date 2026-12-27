"""Turn the JSONL result files into the LaTeX tables and figures of Sec. V and Sec. S-VI.

  python experiments/report.py --res results --out report

Writes report/tab_compare.tex, tab_tradeoff.tex, tab_failures.tex, tab_highrate.tex,
fig_gaps.pdf and fig_profile.pdf.  Missing result files are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from statistics import mean


def load(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def f(x, d=1):
    return "--" if x is None else f"{x:.{d}f}"


def size_of(name):
    return name.split("-")[0]


def gap(c, lb):
    return None if c is None or lb is None or c <= 0 else 100.0 * (c - lb) / c


def tab_compare(rows, out):
    """Rows of Table VI: Inst & CNAD #F #Opt Gap CPU & CNAD-WS #Opt Gap CPU & DeNAD #F Gap CPU & Greedy #F Gap CPU."""
    by = defaultdict(dict)
    for r in rows:
        by[r["instance"]][r["method"]] = r
    sizes = defaultdict(list)
    for inst, m in by.items():
        sizes[size_of(inst)].append(m)
    order = sorted(sizes, key=lambda s: ("DSML".index(s[0]) if s[0] in "DSML" else 9, int(s[1:] or 0)))

    def stats(L, meth):
        nf = nopt = 0
        gaps, times = [], []
        for m in L:
            r = m.get(meth)
            if not r or not r.get("feasible"):
                continue
            nf += 1
            nopt += r.get("status") == "optimal"
            lb = max([x.get("bound") or 0 for k, x in m.items() if k.startswith("CNAD")] or [0])
            gaps.append(gap(r["cost"], lb))
            times.append(r.get("time") or 0.0)
        g = [x for x in gaps if x is not None]
        return nf, nopt, (mean(g) if g else None), (mean(times) if times else None)
    lines = []
    for s in order:
        L = sizes[s]
        c, w, dn, gr = (stats(L, k) for k in ("CNAD", "CNAD-WS", "DeNAD", "Greedy"))
        lines.append(f"{s} & {c[0]} & {c[1]} & {f(c[2])} & {f(c[3],0)} & {w[1]} & {f(w[2])} & {f(w[3],0)} & "
                     f"{dn[0]} & {f(dn[2])} & {f(dn[3])} & {gr[0]} & {f(gr[2])} & {f(gr[3],2)}\\\\")
    open(os.path.join(out, "tab_compare_rows.tex"), "w").write("\n".join(lines) + "\n")


def tab_tradeoff(rows, out):
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Setting & Method & Cost & Routers & Gateways & $\bar I$ & max util. & CPU s\\", r"\midrule"]
    for r in rows:
        key = r["key"].split("|")[-1]
        lines.append(f"{key} & {r['method']} & {f(r.get('cost'),0)} & {r.get('n_routers','--')} & "
                     f"{r.get('n_gateways','--')} & {f(r.get('mean_relayed'),2)} & {f(r.get('max_util'),2)} & "
                     f"{f(r.get('time'),1)}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tab_tradeoff.tex"), "w").write("\n".join(lines) + "\n")


FAIL_COLS = ["RND-5", "RND-10", "RND-20", "RTR-1", "GW-1", "AP-avg", "AP-worst", "ENG-10"]


def tab_failures(rows, out):
    lines = [r"\begin{tabular}{ll" + "r" * (len(FAIL_COLS) + 2) + "}", r"\toprule",
             r"$(\lambda,\gamma)$ & Method & Cost & $n_{\mathrm{AP}}$ & " + " & ".join(FAIL_COLS) + r"\\",
             r"\midrule"]
    for r in rows:
        fl = r.get("failures") or {}
        lg = r["key"].split("|")[-1].replace("lam", "(").replace("g", ",") + ")"
        vals = " & ".join(f((fl.get(c) or {}).get("conn"), 3) for c in FAIL_COLS)
        lines.append(f"{lg} & {r['method']} & {f(r.get('cost'),0)} & {fl.get('n_AP','--')} & {vals}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tab_failures.tex"), "w").write("\n".join(lines) + "\n")


def tab_highrate(rows, out):
    lines = [r"\begin{tabular}{rlrrrrr}", r"\toprule",
             r"Payload & Method & Cost & Mem. units & Bat. units & max mem. util. & T1/T2/T3\\", r"\midrule"]
    for r in rows:
        mix = r.get("trx_mix") or {}
        lines.append(f"$\\times${r.get('scale')} & {r['method']} & {f(r.get('cost'),0)} & {r.get('mem_units','--')} & "
                     f"{r.get('bat_units','--')} & {f(r.get('mem_util'),2)} & "
                     f"{mix.get('T1',0)}/{mix.get('T2',0)}/{mix.get('T3',0)}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tab_highrate.tex"), "w").write("\n".join(lines) + "\n")


def fig_profile(rows, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["method"] == "DeNAD" and r.get("profile"):
            for k, v in r["profile"].items():
                acc[size_of(r["instance"])][k].append(v)
    if not acc:
        return
    stages = ["GD", "SD", "NTD", "RD", "CF", "RD+CF", "RD+CF+GD", "NMD/NBD"]
    sizes = sorted(acc, key=lambda s: ("DSML".index(s[0]), int(s[1:] or 0)))
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    bottom = [0.0] * len(sizes)
    for st in stages:
        h = [mean(acc[s][st]) if acc[s][st] else 0.0 for s in sizes]
        if any(h):
            ax.bar(sizes, h, bottom=bottom, label=st, width=0.6)
            bottom = [b + x for b, x in zip(bottom, h)]
    ax.set_ylabel("CPU s")
    ax.legend(fontsize=6, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_profile.pdf"))


def fig_gaps(rows, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    by = defaultdict(dict)
    for r in rows:
        by[r["instance"]][r["method"]] = r
    meths = ["CNAD", "CNAD-WS", "DeNAD", "Greedy"]
    data = defaultdict(lambda: defaultdict(list))
    for inst, m in by.items():
        lb = max([x.get("bound") or 0 for k, x in m.items() if k.startswith("CNAD")] or [0])
        for k in meths:
            r = m.get(k)
            if r and r.get("feasible") and lb > 0:
                data[size_of(inst)][k].append(gap(r["cost"], lb))
    sizes = sorted(data, key=lambda s: ("DSML".index(s[0]), int(s[1:] or 0)))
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
    fig.savefig(os.path.join(out, "fig_gaps.pdf"))
    fig.savefig(os.path.join(out, "fig_gaps.png"), dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--out", default="report")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    comp = load(os.path.join(a.res, "compare.jsonl"))
    if comp:
        tab_compare(comp, a.out)
        fig_gaps(comp, a.out)
        fig_profile(comp, a.out)
    for name, fn in (("tradeoff", tab_tradeoff), ("failures", tab_failures), ("highrate", tab_highrate)):
        rows = load(os.path.join(a.res, f"{name}.jsonl"))
        if rows:
            fn(rows, a.out)
    print("tables written to", a.out)


if __name__ == "__main__":
    main()
