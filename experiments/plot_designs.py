"""Plot the CNAD, DeNAD and Greedy designs of the illustrative instance D (Fig. 4, Figs. S1-S3).

  python experiments/plot_designs.py --res results/demo.jsonl --out report/fig_demo.pdf
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.patches import Circle                 # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nad.instance import generate                     # noqa: E402

CL = ["#2a6fdb", "#d1495b", "#00a087", "#edae49", "#8e44ad", "#4d4d4d"]
SENS = {"S1": "#8c564b", "S2": "#1f77b4", "S3": "#e6b800"}


def draw(ax, inst, des, title):
    xy = inst.xy
    gws = des["gateways"]
    rg = inst.params.std("g")["range"]
    parent = {tuple(v): tuple(w) for v, w in des["parent"]}

    def root(v):
        seen = 0
        while v in parent and seen < 50:
            v = parent[v]
            seen += 1
        return v[0] if v[1] == "g" else None
    col = {g: CL[i % len(CL)] for i, g in enumerate(gws)}
    # devices of different types at the same candidate point are drawn slightly apart, so that a
    # link between co-located devices (length 0) remains visible as a short arrow
    OFF = {"n": (0.0, 0.0), "g": (0.24, 0.24), "r": (-0.24, 0.24), "a": (0.0, -0.27)}

    def pos(v):
        j, k = v
        dx, dy = OFF[k]
        return (xy[j][0] + dx, xy[j][1] + dy)
    for g in gws:
        ax.add_patch(Circle(xy[g], rg, color=col[g], alpha=0.07, lw=0))
    for v, w in parent.items():
        c = col.get(root(v), "k")
        ax.annotate("", xy=pos(w), xytext=pos(v), zorder=5,
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, mutation_scale=7,
                                    shrinkA=3, shrinkB=6 if w[1] == "g" else 4))
    for j, (sens, trx, mem, bat) in des["nodes"].items():
        j = int(j)
        x, y = pos((j, "n"))
        c = col.get(root((j, "n")), "k")
        w = 0.11 * len(sens)
        for k, s in enumerate(sorted(sens)):
            ax.add_patch(plt.Rectangle((x - w / 2 + 0.11 * k, y - 0.07), 0.11, 0.14, color=SENS[s], ec=c, lw=0.8))
        ax.text(x - w / 2, y - 0.09, trx, fontsize=4.5, ha="right", va="top")
    for j in des["routers"]:
        ax.plot(*pos((j, "r")), marker="D", ms=4.5, color="#555555", mec=col.get(root((j, "r")), "k"), mew=1.0, ls="")
    for j in inst.act:
        ax.plot(*pos((j, "a")), marker="^", ms=5, color="#2ca02c", mec=col.get(root((j, "a")), "k"), mew=1.0, ls="")
    for g in gws:
        ax.plot(*pos((g, "g")), marker="s", ms=6.5, color=col[g], mec="k", mew=0.7, ls="", zorder=4)
    ax.set_title(title, fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlim(xy[:, 0].min() - 0.5, xy[:, 0].max() + 0.5)
    ax.set_ylim(xy[:, 1].min() - 0.5, xy[:, 1].max() + 0.5)
    ax.tick_params(labelsize=6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/demo.jsonl")
    ap.add_argument("--out", default="report/fig_demo.pdf")
    ap.add_argument("--seed", type=int, default=2)
    a = ap.parse_args()
    inst = generate("demo", 15, a.seed)
    rows = {json.loads(l)["method"]: json.loads(l) for l in open(a.res)}
    order = [m for m in ("CNAD", "DeNAD", "Greedy") if m in rows]
    fig, axs = plt.subplots(1, len(order), figsize=(7.16, 1.95))
    for ax, m in zip(axs, order):
        r = rows[m]
        draw(ax, inst, r["design"], f"{m}: \\${r['cost']:.1f}, {r['n_routers']} router{'' if r['n_routers'] == 1 else 's'}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.subplots_adjust(left=0.035, right=0.995, bottom=0.11, top=0.9, wspace=0.12)
    fig.savefig(a.out)
    fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=200)
    print("saved", a.out)


if __name__ == "__main__":
    main()
