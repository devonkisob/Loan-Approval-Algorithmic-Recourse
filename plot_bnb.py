"""Figures for one model's branch-and-bound run.

    python plot_bnb.py                                         # latest run_* folder, ReLU net
    python plot_bnb.py --results path/to/recourse_relu_net.csv
    python plot_bnb.py --model logistic

Writes output/figures/bnb_<model>/bnb_*.png, plus the plotted numbers in data/ and a summary table.
    bnb_effort_ecdf       nodes explored, applicants with recourse vs proven no recourse
    bnb_cost_vs_nodes     recourse cost against nodes explored
    bnb_features          which features change, and how many per applicant
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import FuncFormatter, PercentFormatter

from plot_slsqp import INK, INK2, MODELS, SURFACE, legend_top, pts_to_data, save, style
from recourse.data import DESIGN_VARS

SERIES = ["#0e3d7e", "#338ced"]
LABELS = {"annual_income": "Annual income", "savings_assets": "Savings", "current_debt": "Current debt",
          "loan_amount": "Loan amount", "credit_score": "Credit score"}
log_fmt = FuncFormatter(lambda v, _: f"{v:g}")


def load(results, model):
    path = results if results.endswith(".csv") else os.path.join(results, f"recourse_{model}.csv")
    d = pd.read_csv(path)
    print(f"reading {path} ({len(d)} applicants)")
    return d


def changed(o):
    return pd.DataFrame({v: o[f"{v}_after"] != o[f"{v}_before"] for v in DESIGN_VARS})


def summary(d, out, model):
    o = d[d.status == "optimal"]
    lim = d[d.status == "limit"]
    w = o.dropna(subset=["warm_start_cost"])
    rows = [("applicants", len(d)),
            ("optimal", len(o)),
            ("no recourse (infeasible)", (d.status == "infeasible").sum()),
            ("time limit, incumbent found", np.isfinite(lim.cost).sum()),
            ("time limit, no incumbent", (~np.isfinite(lim.cost)).sum()),
            ("solver error", (d.status == "solver_error").sum()),
            ("nodes median (optimal)", o.nodes.median()),
            ("nodes p90 (optimal)", o.nodes.quantile(0.9)),
            ("nodes max (optimal)", o.nodes.max()),
            ("seconds median (optimal)", o.seconds.median()),
            ("seconds p90 (optimal)", o.seconds.quantile(0.9)),
            ("nodes median (infeasible)", d[d.status == "infeasible"].nodes.median()),
            ("root bound = 0 share (optimal)", (o.root_lp_bound <= 1e-9).mean()),
            ("cost median", o.cost.median()),
            ("cost mean", o.cost.mean()),
            ("cost > 5 share", (o.cost > 5).mean()),
            ("single-feature warm start found", len(w) / len(o)),
            ("warm start was optimal", np.isclose(w.warm_start_cost, w.cost, rtol=1e-6).mean()),
            ("warm start / optimum median", (w.warm_start_cost / w.cost).median()),
            ("features changed mean", changed(o).sum(axis=1).mean())]
    rows += [(f"changes {v}", s) for v, s in changed(o).mean().items()]
    t = pd.DataFrame(rows, columns=["metric", "value"])
    t.to_csv(os.path.join(out, f"bnb_summary_{model}.csv"), index=False)
    print(t.to_string(index=False))


def fig_effort_ecdf(d, out, model):
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    groups = [("optimal", "Recourse found"), ("infeasible", "Proven no recourse")]
    xs = np.logspace(0, np.log10(max(d.nodes.max(), 10) * 1.2), 400)
    rows = []
    for (status, name), color in zip(groups, SERIES):
        n = d.loc[d.status == status, "nodes"].to_numpy()
        share = np.searchsorted(np.sort(n), xs, side="right") / len(n)
        ax.step(xs, share, where="post", color=color, linewidth=2, solid_capstyle="round",
                label=f"{name} (n = {len(n)})")
        med = np.median(n)
        ax.plot([med], [0.5], "o", markersize=6, color=color, markeredgecolor=SURFACE,
                markeredgewidth=1.5, zorder=4)
        right = status == "optimal"
        ax.annotate(f"median {med:,.0f}", (med, 0.5), xytext=(6, -10) if right else (-6, 10),
                    textcoords="offset points", va="center", ha="left" if right else "right",
                    color=INK, fontsize=8)
        rows += [{"outcome": name, "nodes": x, "share": s} for x, s in zip(xs, share)]
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlim(1, xs[-1])
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Nodes explored (log scale)")
    ax.set_ylabel("Applicants (cumulative)")
    style(ax, ygrid=True, xgrid=True)
    h, l = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    legend_top(fig, h, l, ncol=1)
    save(fig, out, "bnb_effort_ecdf", pd.DataFrame(rows))


def fig_cost_vs_nodes(d, out, model):
    o = d[d.status == "optimal"].copy()
    o["single"] = o.warm_start_cost.notna()
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    groups = [(True, "A one-feature change exists"), (False, "Every recourse needs 2+ features")]
    for (flag, name), color in zip(groups, SERIES):
        g = o[o.single == flag]
        ax.scatter(g.nodes, g.cost, s=9, color=color, alpha=0.55, linewidths=0,
                   label=f"{name} (n = {len(g)})", rasterized=True)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_major_formatter(log_fmt)
    ax.set_xlabel("Nodes explored (log scale)")
    ax.set_ylabel("Optimal recourse cost (log scale)")
    r = np.corrcoef(np.log(o.nodes), np.log(o.cost))[0, 1]
    ax.text(0.02, 0.96, f"log-log correlation r = {r:.2f}", transform=ax.transAxes, va="top",
            color=INK2, fontsize=8)
    style(ax, ygrid=True, xgrid=True)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=6, color=c) for c in SERIES]
    labels = [f"{n} (n = {(o.single == f).sum()})" for f, n in groups]
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    legend_top(fig, handles, labels, ncol=1)
    save(fig, out, "bnb_cost_vs_nodes", o[["applicant", "nodes", "seconds", "cost", "single"]])


def rounded_hbar(ax, y, w, h, color, rx, ry):
    ax.add_patch(FancyBboxPatch((0, y - h / 2), w, h, mutation_aspect=ry / rx,
                                boxstyle=f"round,pad=0,rounding_size={min(rx, w / 2)}",
                                facecolor=color, edgecolor="none"))
    ax.add_patch(Rectangle((0, y - h / 2), min(w, rx * 2), h, facecolor=color, edgecolor="none"))


def fig_features(d, out, model):
    o = d[d.status == "optimal"]
    ch = changed(o)
    share = ch.mean().sort_values()
    counts = ch.sum(axis=1).value_counts(normalize=True).reindex(range(1, 6), fill_value=0)
    color = MODELS[model][1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"width_ratios": [1.3, 1]})
    for ax, s, labels, title in [
            (a1, share, [LABELS[v] for v in share.index], "Share of applicants changing each feature"),
            (a2, counts, [str(k) for k in counts.index], "Number of features changed")]:
        ax.set_xlim(0, max(s.max() * 1.18, 0.05))
        ax.set_ylim(-0.6, len(s) - 0.4)
        fig.tight_layout()
        rx, ry = pts_to_data(ax, 3)
        for i, v in enumerate(s.values):
            if v > 0:
                rounded_hbar(ax, i, v, 0.62, color, rx, ry)
            ax.annotate(f"{v:.0%}", (v, i), xytext=(4, 0), textcoords="offset points",
                        va="center", color=INK, fontsize=8)
        ax.set_yticks(range(len(s)), labels)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_title(title, loc="left")
        style(ax, ygrid=False, xgrid=True)
    a2.invert_yaxis()
    fig.tight_layout()
    data = pd.concat([pd.DataFrame({"panel": "feature", "item": share.index, "share": share.values}),
                      pd.DataFrame({"panel": "n_changed", "item": counts.index, "share": counts.values})])
    save(fig, out, "bnb_features", data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=None, help="run_* folder or recourse_<model>.csv (default: latest run_*)")
    p.add_argument("--model", default="relu_net", choices=list(MODELS))
    p.add_argument("--out", default=None, help="default output/figures/bnb_<model>")
    a = p.parse_args()
    results = a.results or sorted(f for f in glob.glob(os.path.join("output", "results", "run_*"))
                                  if os.path.exists(os.path.join(f, f"recourse_{a.model}.csv")))[-1]
    out = a.out or os.path.join("output", "figures", f"bnb_{a.model}")
    os.makedirs(out, exist_ok=True)
    d = load(results, a.model)
    summary(d, out, a.model)
    fig_effort_ecdf(d, out, a.model)
    fig_cost_vs_nodes(d, out, a.model)
    fig_features(d, out, a.model)


if __name__ == "__main__":
    main()
