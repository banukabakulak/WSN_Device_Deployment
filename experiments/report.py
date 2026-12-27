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
    by = defaultdict(dict)
    for r in rows:
        by[r["instance"]][r["method"]] = r
    sizes = defaultdict(list)
    for inst, m in by.items():
        sizes[size_of(inst)].append(m)
    order = sorted(sizes, key=lambda s: ("DSML".index(s[0]) if s[0] in "DSML" else 9, int(s[1:] or 0)))
    lines = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r"Size & \#inst & \multicolumn{2}{c}{CNAD} & \multicolumn{2}{c}{DeNAD} & \multicolumn{2}{c}{Greedy}"
             r" & \multicolumn{2}{c}{CNAD-WS}\\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
             r" & & gap\% & CPU s & gap\% & CPU s & gap\% & CPU s & gap\% & \#opt\\", r"\midrule"]
    for s in order:
        L = sizes[s]
        def col(meth, what):
            vals = []
            for m in L:
                r = m.get(meth)
                if not r or not r.get("feasible"):
                    continue
                lb = max([x.get("bound") or 0 for k, x in m.items() if k.startswith("CNAD")] or [0])
                if what == "gap":
                    vals.append(gap(r["cost"], lb))
                else:
                    vals.append(r.get("time"))
            vals = [v for v in vals if v is not None]
            return mean(vals) if vals else None
        nopt = sum(1 for m in L if m.get("CNAD-WS", {}).get("status") == "optimal")
        lines.append(f"{s} & {len(L)} & {f(col('CNAD','gap'))} & {f(col('CNAD','time'),0)} & "
                     f"{f(col('DeNAD','gap'))} & {f(col('DeNAD','time'))} & {f(col('Greedy','gap'))} & "
                     f"{f(col('Greedy','time'),2)} & {f(col('CNAD-WS','gap'))} & {nopt}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tab_compare.tex"), "w").write("\n".join(lines) + "\n")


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--out", default="report")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    comp = load(os.path.join(a.res, "compare.jsonl"))
    if comp:
        tab_compare(comp, a.out)
        fig_profile(comp, a.out)
    for name, fn in (("tradeoff", tab_tradeoff), ("failures", tab_failures), ("highrate", tab_highrate)):
        rows = load(os.path.join(a.res, f"{name}.jsonl"))
        if rows:
            fn(rows, a.out)
    print("tables written to", a.out)


if __name__ == "__main__":
    main()
