"""Vector figures for the benchmark, using only the public aggregate metrics."""
from __future__ import annotations

from statistics import mean

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from transfer import FIVE, PAIR, ROOT, SITES, read

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                     "text.color": "#18283a", "xtick.color": "#354458", "ytick.color": "#354458",
                     "axes.edgecolor": "#9caaba", "axes.linewidth": 0.55, "axes.axisbelow": True})
INK, TEAL, ORANGE = "#18283a", "#00766d", "#ad491b"
META = {"CreationDate": None, "ModDate": None}
DATA = {(r["model"], int(r["seed"]), r["site"]): r for r in read("external") if r["view"] == "record"}


def score(name: str, seed: int, site: str, metric: str) -> float:
    if site == "macro4":
        return mean(score(name, seed, h, metric) for h in SITES)
    if site == "xiehe":
        return float(DATA[name, seed, "qilu"]["source_" + metric]) * 100
    return float(DATA[name, seed, site][metric]) * 100


def style(ax: plt.Axes, title: str) -> None:
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=2)
    ax.grid(axis="x", linewidth=.55, color="#d4dde6")
    ax.set_title(title, loc="left", fontsize=9, color=INK, fontweight="bold", pad=6)


def hospitals() -> None:
    models = [r["model"] for r in read("models")]
    fig, axes = plt.subplots(1, 2, figsize=(6.72, 2.53), sharey=True)
    fig.subplots_adjust(left=.106, right=.975, top=.87, bottom=.23, wspace=.13)
    for ax, metric, title in zip(axes, ["f1", "auroc"], ["Positive-class F1 (%)", "AUROC (%)"]):
        style(ax, title)
        ax.set_xlim((-2, 82) if metric == "f1" else (28, 102))
        ax.set_xticks(range(0, 81, 10) if metric == "f1" else range(30, 101, 10))
        for i, site in enumerate(["xiehe", *SITES]):
            ax.axhline(i, lw=.5, color="#d4dde6", zorder=0)
            # Deterministic offsets separate nearby configurations and carry no metric.
            for j, model in enumerate(models):
                x = mean(score(model, s, site, metric) for s in PAIR)
                if model == "fresh_both":
                    marker, color, size, dy = "D", TEAL, 5, -.16
                elif model == "baseline":
                    marker, color, size, dy = "s", ORANGE, 5, .16
                else:
                    marker, color, size, dy = "o", "#8293aa", 3.5, ((j * 17) % 41 - 20) / 78
                ax.plot(x, i + dy, marker=marker, ms=size, mfc=color, mec="white",
                        mew=.4, zorder=4 if j in [0, 2] else 2)
        ax.set_ylim(4.52, -.49)
        ax.set_yticks(range(5), ["Xiehe", "Xi’an", "Qilu", "Tiantan", "Chifeng"])
    keys = [Line2D([], [], marker=m, ls="", ms=5, color=c, label=t) for m, c, t in
            [("D", TEAL, "CAD-MOE"), ("s", ORANGE, "Six-expert baseline"),
             ("o", "#8293aa", "Other configurations")]]
    fig.legend(handles=keys, loc="lower center", ncol=3, frameon=False, handletextpad=.25)
    fig.savefig(ROOT/"paper/hospitals.pdf", metadata=META)
    plt.close(fig)


def adaptation() -> None:
    models = ["brainpro", "labram", "elm", "cbramod", "leaf_instruct", "leaf_pretrain"]
    labels = {r["model"]: r["label"] for r in read("models")}
    fig, axes = plt.subplots(1, 2, figsize=(6.72, 2.55), sharey=True)
    fig.subplots_adjust(left=.166, right=.979, top=.86, bottom=.23, wspace=.15)
    for ax, metric, title in zip(axes, ["f1", "auroc"], ["F1 gain (points)", "AUROC gain (points)"]):
        style(ax, title)
        ax.axvline(0, lw=.8, c="#697687")
        for i, m in enumerate(models):
            for site, delta, color, marker in [("xiehe", -.15, ORANGE, "s"), ("macro4", .15, TEAL, "D")]:
                vals = [score(m, s, site, metric) - score("probe_" + m, s, site, metric) for s in FIVE]
                y = i + delta
                ax.plot([min(vals), max(vals)], [y, y], color=color, linewidth=.85)
                ax.scatter(vals, [y] * len(vals), marker="|", color=color, s=17, linewidth=.7)
                ax.plot(mean(vals), y, marker=marker, color=color, ms=4.8, mec="white", mew=.5)
        ax.set_yticks(range(len(models)), [labels[m] for m in models])
        ax.set_ylim(len(models)-.5, -.5)
    keys = [Line2D([], [], marker=m, ms=4.5, lw=.8, color=c, label=t)
            for m, c, t in [("s", ORANGE, "Xiehe validation"), ("D", TEAL, "Four-site mean")]]
    fig.legend(handles=keys, loc="lower center", ncol=2, frameon=False)
    fig.savefig(ROOT/"paper/adaptation.pdf", metadata=META)
    plt.close(fig)


if __name__ == "__main__":
    hospitals()
    adaptation()
