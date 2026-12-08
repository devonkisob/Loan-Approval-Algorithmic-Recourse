"""Figures for the multistart SLSQP comparison.

    python plot_slsqp.py                                   # latest output/results/slsqp_* folder
    python plot_slsqp.py --results output/results/slsqp_20261207_2216

Writes output/figures/slsqp/slsqp_*.png, plus the plotted numbers in output/figures/slsqp/data/.
    slsqp_gap_ecdf        cost above the optimum, current-values start vs best of all starts
    slsqp_outcomes        where every start ends up (exact / within 1% / worse / not approved)
    slsqp_starts_curve    share of applicants solved as the number of starts grows
    slsqp_by_sparsity     exact-optimum rate by number of features changed
"""

from __future__ import annotations

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import FuncFormatter, PercentFormatter

from recourse.data import DESIGN_VARS

MODELS = {"logistic": ("Logistic regression", "#257de0"),
          "relu_net": ("ReLU net", "#f47230")}
OUTCOMES = [("Exact optimum", "#0e3d7e", "#ffffff"),
            ("Within 1%", "#1b64be", "#ffffff"),
            ("More than 1% above optimum", "#338ced", "#ffffff"),
            ("Not approved after rounding", "#84b9f3", "#0b0b0b")]
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
OPT_TOL = 1e-6

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 4,
    "ytick.major.pad": 4, "legend.frameon": False, "legend.fontsize": 8.5,
    "savefig.dpi": 220,
})


def style(ax, ygrid=True, xgrid=False):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)


def legend_top(fig, handles, labels, ncol, y=1.0):
    fig.legend(handles, labels, loc="upper left", ncol=ncol, bbox_to_anchor=(0.01, y),
               handlelength=1.4, columnspacing=1.6, labelcolor=INK)


def save(fig, out, name, data: pd.DataFrame):
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    fig.savefig(os.path.join(out, f"{name}.png"), bbox_inches="tight", facecolor=SURFACE)
    data.to_csv(os.path.join(out, "data", f"{name}.csv"), index=False)
    plt.close(fig)
    print(f"  {name}")


def pts_to_data(ax, pts):
    """Size of `pts` points in data units along x and y (call after limits are fixed)."""
    px = pts * ax.figure.dpi / 72
    inv = ax.transData.inverted()
    (x0, y0), (x1, y1) = inv.transform([(0, 0), (px, px)])
    return abs(x1 - x0), abs(y1 - y0)


def load(results):
    data = {}
    for m in MODELS:
        s = pd.read_csv(os.path.join(results, f"slsqp_starts_{m}.csv"))
        a = pd.read_csv(os.path.join(results, f"slsqp_applicants_{m}.csv"))
        s, a = s[np.isfinite(s.opt_cost)], a[np.isfinite(a.opt_cost)]
        data[m] = (s, a)
    return data


def fig_gap_ecdf(data, out):
    """ECDF of the cost above the optimum, one panel per starting strategy."""
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
    rows = []
    panels = [("current_start_ratio", "Current values as the only start"),
              ("best_ratio", "Best of all starts")]
    xs = np.concatenate([[0], np.logspace(-3, 2, 400)])
    for ax, (col, title) in zip(axes, panels):
        for m, (name, color) in MODELS.items():
            _, a = data[m]
            gap = np.clip((a[col] - 1) * 100, 0, None)          # NaN = not approved
            share = np.array([(gap <= x + 1e-9).sum() for x in xs]) / len(a)
            ax.step(xs, share, where="post", color=color, linewidth=2, solid_joinstyle="round",
                    solid_capstyle="round", label=name)
            exact = float((a[col] <= 1 + OPT_TOL).mean())
            ax.plot([0], [exact], "o", markersize=6, color=color, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, zorder=4, clip_on=False)
            ax.annotate(f"{exact:.0%} exact", (0, exact), xytext=(7, -12 if m == "logistic" else 12),
                        textcoords="offset points", va="center", color=INK, fontsize=8)
            rows += [{"panel": title, "model": name, "gap_pct": x, "share": s}
                     for x, s in zip(xs, share)]
        ax.set_xscale("symlog", linthresh=0.1, linscale=0.6)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 0.1, 1, 10, 100])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.set_ylim(0, 1.0)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_title(title, loc="left")
        ax.set_xlabel("Cost above the proven optimum")
        style(ax, ygrid=True, xgrid=True)
    axes[0].set_ylabel("Applicants (cumulative)")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    legend_top(fig, h, l, ncol=2)
    save(fig, out, "slsqp_gap_ecdf", pd.DataFrame(rows))


def fig_outcomes(data, out):
    """Tall segmented bar per model: where every start ends up."""
    shares, rows = {}, []
    for m, (name, _) in MODELS.items():
        s, _ = data[m]
        r = s.ratio
        v = [(r <= 1 + OPT_TOL).mean(), ((r > 1 + OPT_TOL) & (r <= 1.01)).mean(),
             (r > 1.01).mean(), (~s.rounded_approved).mean()]
        shares[m] = v
        rows += [{"model": name, "outcome": o[0], "share": x, "starts": len(s)}
                 for o, x in zip(OUTCOMES, v)]

    fig, ax = plt.subplots(figsize=(6.6, 1.75))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(MODELS) - 0.4)
    ax.invert_yaxis()
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    rx, ry = pts_to_data(ax, 3)            # 4px-equivalent corner
    gap, _ = pts_to_data(ax, 1.5)          # 2px-equivalent surface gap
    height = 0.5
    renderer = fig.canvas.get_renderer()
    for yi, m in enumerate(MODELS):
        left = 0.0
        for k, ((label, color, text), w) in enumerate(zip(OUTCOMES, shares[m])):
            if w <= 0:
                continue
            x0, x1 = left + (gap / 2 if left > 0 else 0), left + w - (gap / 2 if left + w < 1 - 1e-9 else 0)
            ax.add_patch(FancyBboxPatch((x0, yi - height / 2), max(x1 - x0, 1e-4), height,
                                        boxstyle=f"round,pad=0,rounding_size={min(rx, (x1 - x0) / 2)}",
                                        mutation_aspect=ry / rx, facecolor=color, edgecolor="none"))
            t = ax.text(x0 + rx * 2, yi, f"{w:.0%}" if w >= 0.01 else f"{w:.1%}",
                        va="center", ha="left", color=text, fontsize=8.5)
            bb = t.get_window_extent(renderer).transformed(ax.transData.inverted())
            if bb.x1 + rx * 2 > x1:              # does not fit inside the block
                if k == len(OUTCOMES) - 1 or left + w >= 1 - 1e-9:
                    t.set_position((1.01, yi))
                    t.set_color(INK)
                    t.set_clip_on(False)
                else:
                    t.remove()
            left += w
    ax.set_yticks(range(len(MODELS)), [n for n, _ in MODELS.values()])
    ax.tick_params(axis="y", colors=INK)
    ax.set_xticks([])
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, facecolor=c) for _, c, _ in OUTCOMES]
    legend_top(fig, handles, [o[0] for o in OUTCOMES], ncol=4)
    save(fig, out, "slsqp_outcomes", pd.DataFrame(rows))


def fig_starts_curve(data, out):
    """Share of applicants whose best result over the first k starts is (near-)optimal."""
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    rows = []
    for m, (name, color) in MODELS.items():
        s, _ = data[m]
        s = s.sort_values(["applicant", "start"])
        cost = np.where(s.rounded_approved, s.rounded_cost, np.inf)
        best = pd.Series(cost, index=s.index).groupby(s.applicant).cummin()
        ratio = best / s.opt_cost
        k = s.start + 1
        for ax, (tol, title) in zip(axes, [(OPT_TOL, "Exact optimum"), (0.01, "Within 1% of optimum")]):
            curve = (ratio <= 1 + tol).groupby(k).mean()
            ax.plot(curve.index, curve.values, color=color, linewidth=2, label=name,
                    solid_joinstyle="round", solid_capstyle="round")
            ax.plot(curve.index[-1], curve.values[-1], "o", markersize=6, color=color,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4, clip_on=False)
            ax.annotate(f"{curve.values[-1]:.0%}", (curve.index[-1], curve.values[-1]),
                        xytext=(6, 0), textcoords="offset points", va="center", color=INK,
                        fontsize=8, annotation_clip=False)
            ax.set_title(title, loc="left")
            rows += [{"panel": title, "model": name, "starts": int(i), "share": float(v)}
                     for i, v in curve.items()]
    for ax in axes:
        ax.set_xlim(1, int(data["logistic"][0].start.max()) + 1)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("Number of starts (start 1 = current values)")
        style(ax)
    axes[0].set_ylabel("Applicants solved")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 0.97, 0.9))
    legend_top(fig, h, l, ncol=2)
    save(fig, out, "slsqp_starts_curve", pd.DataFrame(rows))


def fig_by_sparsity(data, out):
    """Exact-optimum rate (best of all starts) by number of features the solution changes."""
    groups = ["1", "2", "3", "4+"]
    table = {}
    for m in MODELS:
        s, a = data[m]
        ok = s[s.rounded_approved]
        best = ok.loc[ok.groupby("applicant").rounded_cost.idxmin()].set_index("applicant")
        nchg = sum((best[f"{v}_rounded"] != best[f"{v}_before"]).astype(int) for v in DESIGN_VARS)
        a = a.set_index("applicant").join(nchg.rename("nchg"))
        a["group"] = np.where(a.nchg >= 4, "4+", a.nchg.astype("Int64").astype(str))
        a["hit"] = a.best_ratio <= 1 + OPT_TOL
        table[m] = a.groupby("group").hit.agg(["mean", "size"]).reindex(groups)

    fig, ax = plt.subplots(figsize=(4.6, 2.7))
    width = 0.34
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(0, 1)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    rx, ry = pts_to_data(ax, 3)
    gap, _ = pts_to_data(ax, 1.5)
    rows = []
    for j, (m, (name, color)) in enumerate(MODELS.items()):
        for i, g in enumerate(groups):
            h, n = table[m].loc[g, "mean"], table[m].loc[g, "size"]
            rows.append({"features_changed": g, "model": name, "share_exact": h, "applicants": n})
            if not np.isfinite(h) or h <= 0:
                continue
            x = i + (j - 0.5) * width + (gap / 2 if j else -gap / 2) - width / 2
            ax.add_patch(FancyBboxPatch((x, 0), width, h, mutation_aspect=ry / rx,
                                        boxstyle=f"round,pad=0,rounding_size={min(rx, width / 2)}",
                                        facecolor=color, edgecolor="none"))
            ax.add_patch(Rectangle((x, 0), width, min(h, ry * 2), facecolor=color, edgecolor="none"))
    labels = [f"{g}\n(n = {int(table['logistic'].loc[g, 'size'])} / {int(table['relu_net'].loc[g, 'size'])})"
              for g in groups]
    ax.set_xticks(range(len(groups)), labels)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Features changed by the best SLSQP solution (n = logistic / net)")
    ax.set_ylabel("Best start is the exact optimum")
    style(ax)
    handles = [Rectangle((0, 0), 1, 1, facecolor=c) for _, c in MODELS.values()]
    legend_top(fig, handles, [n for n, _ in MODELS.values()], ncol=2)
    save(fig, out, "slsqp_by_sparsity", pd.DataFrame(rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=None, help="slsqp_<date>_<time> folder (default: latest)")
    p.add_argument("--out", default=os.path.join("output", "figures", "slsqp"))
    a = p.parse_args()
    results = a.results or sorted(glob.glob(os.path.join("output", "results", "slsqp_*")))[-1]
    os.makedirs(a.out, exist_ok=True)
    print(f"reading {results}")
    data = load(results)
    fig_gap_ecdf(data, a.out)
    fig_outcomes(data, a.out)
    fig_starts_curve(data, a.out)
    fig_by_sparsity(data, a.out)


if __name__ == "__main__":
    main()
