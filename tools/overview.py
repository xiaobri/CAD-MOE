"""Build the first-page figure from the verified transfer release."""
from __future__ import annotations

from statistics import mean

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyBboxPatch, Polygon, Rectangle

from transfer import PAIR, ROOT, SITES, VIEWS, check, read, verify

PAPER = ROOT / "paper"
INK, TEXT, RULE = "#122D45", "#38536A", "#B3C5D2"
JADE, BLUE, RUST = "#008277", "#346DA9", "#BD501E"
WIDTH, HEIGHT = 486, 156  # PostScript points at ICML text width
LABELS = {"xian": "Xi’an", "qilu": "Qilu", "tiantan": "Tiantan", "chifeng": "Chifeng"}
MODEL = "fresh_both"


def label(ax: plt.Axes, x: float, y: float, text: str, size: float = 8.2,
          color: str = INK, bold: bool = False, align: str = "center") -> None:
    ax.text(x, y, text, ha=align, va="center", color=color, fontsize=size,
            fontweight="bold" if bold else "normal")


def rule(ax: plt.Axes, x: float, y: float, xx: float, yy: float,
         color: str = RULE, lw: float = .6, dashed: bool = False) -> None:
    ax.plot((x, xx), (y, yy), lw=lw, color=color, solid_capstyle="butt", zorder=.8,
            linestyle=(0, (3, 2.5)) if dashed else "-")


def block(ax: plt.Axes, x: float, y: float, width: float, height: float, color: str) -> None:
    ax.add_patch(Rectangle((x, y), width, height, fc=color, ec="none"))


def hospital(ax: plt.Axes, x: float, y: float, source: bool) -> None:
    """Draw the same hospital symbol beside each site, highlighting the source."""
    edge = BLUE if source else TEXT
    face = "#DDEDFC" if source else "#E4F5F2"
    for dx, dy, w, h in [(-6, -2, 12, 7), (-3.2, -6, 6.4, 11)]:
        ax.add_patch(Rectangle((x + dx, y + dy), w, h, fc=face, ec=edge, lw=.65))
    for dx in (-4.65, 4.65):
        for dy in (-.7, 1.4):
            block(ax, x + dx - .45, y + dy, .9, 1.15, edge)
    block(ax, x - 1.4, y + 1, 2.8, 4, edge)
    for dx, dy in ((1.9, .62), (.62, 1.9)):
        block(ax, x - dx, y - 2.7 - dy, dx * 2, dy * 2, BLUE if source else JADE)


def selection(ax: plt.Axes) -> None:
    label(ax, 1, 7, "(a)  Selection on Xiehe", 9.4, INK, True, "left")
    # The artwork only illustrates acquisition. No participant signals enter this figure.
    ax.imshow(plt.imread(PAPER / "eeg_cap.png"), extent=(2, 116, 75, 18),
              interpolation="antialiased", aspect="auto")
    label(ax, 59, 83, "19 channels × 4 s", 8.4, TEXT)
    rule(ax, 59, 90, 59, 98, TEXT, .85)
    ax.add_patch(Polygon([(56.5, 96), (61.5, 96), (59, 100)], fc=TEXT))
    label(ax, 59, 108, f"{len(read('models'))} configurations", 9.2, INK, True)
    ax.add_patch(FancyBboxPatch((1, 119), 115, 34, boxstyle="round,pad=0,rounding_size=4",
                                fc="#EDF4FC", ec="#94B5D6", lw=.65))
    ax.add_patch(Arc((15, 134), 8, 12, theta1=180, theta2=360, lw=1.6, ec=BLUE))
    ax.add_patch(FancyBboxPatch((8.5, 133), 13, 10, boxstyle="round,pad=0,rounding_size=1.5",
                                fc=BLUE, ec="none"))
    block(ax, 14.35, 136, 1.3, 4, "white")
    label(ax, 68.5, 130.5, "Fix checkpoint", 8.4, BLUE, True)
    label(ax, 68.5, 141, "and threshold", 8.4, BLUE, True)
    # Only the four external rows are destinations.
    ax.plot([116, 126, 126], [136, 136, 61], c=TEXT, lw=.85)
    for i in range(len(SITES)):
        y = 61 + 20 * i
        rule(ax, 126, y, 135, y, TEXT, .85)
        ax.add_patch(Polygon([(133, y - 2.3), (137, y), (133, y + 2.3)], fc=TEXT))


def transfer(ax: plt.Axes, paired: dict) -> None:
    label(ax, 140, 7, "(b)  CAD-MOE across hospitals", 9.4, INK, True, "left")
    label(ax, 140, 25, "Hospital", 8.1, TEXT, True, "left")
    label(ax, 237, 25, "F1 (%)", 8.2, JADE, True)
    label(ax, 314, 25, "AUROC (%)", 8.2, BLUE, True)
    block(ax, 138, 133, 215, 20, "#E1F4F0")
    rule(ax, 139, 51, 352, 51, RULE, .65, True)
    rows = [r for r in read("external") if r["view"] == "record" and r["model"] == MODEL
            and int(r["seed"]) in PAIR and r["site"] == SITES[0]]
    check(len(rows) == len(PAIR), "source scores for Figure 1")
    for site, y in zip(("xiehe", *SITES, "macro4"), (40, 61, 81, 101, 121, 143)):
        source, macro = site == "xiehe", site == "macro4"
        if macro:
            label(ax, 141, y, "4-site mean", 8.2, INK, True, "left")
        else:
            hospital(ax, 146, y, source)
            label(ax, 156, y, "Xiehe" if source else LABELS[site], 8.4,
                  BLUE if source else INK, source, "left")
        for x, metric, color in [(201, "f1", JADE), (278, "auroc", BLUE)]:
            value = (mean(float(r["source_" + metric]) for r in rows) if source
                     else float(paired["record", site][metric]))
            block(ax, x, y - 2.65, 42, 5.3, "#DBE6EA" if macro else "#EAF0F4")
            block(ax, x, y - 2.65, 42 * value, 5.3, color)
            label(ax, x + 71, y, f"{100 * value:.2f}", 8.3, color if macro else INK, macro, "right")


def audit(ax: plt.Axes, paired: dict) -> None:
    rule(ax, 359, 1, 359, 154, RULE, .8, True)
    label(ax, 367, 7, "(c)  Chifeng overlap", 9.4, INK, True, "left")
    label(ax, 367, 25, "F1 (%)", 8.2, JADE, True, "left")
    counts = {r["view"]: int(r["windows"]) for r in read("external")
              if r["site"] == "chifeng" and r["model"] == MODEL}
    values = [100 * float(paired[v, "chifeng"]["f1"]) for v in VIEWS]
    bottom, scale = 104, 1.31
    for tick in (0, 20, 40):
        y = bottom - tick * scale
        label(ax, 378, y, str(tick), 7.5, TEXT, align="right")
        rule(ax, 381, y, 485, y, RULE if tick == 0 else "#DCE5EC")
    for i, (view, score, color) in enumerate(zip(VIEWS, values, [RUST, "#7793AD", JADE])):
        cx = 398 + 35 * i
        top = bottom - scale * score
        block(ax, cx - 10, top, 20, bottom - top, color)
        label(ax, cx, top - 6.6, f"{score:.2f}", 8.1, INK, True)
        removed = counts["full"] - counts[view]
        label(ax, cx, bottom + 8, ("Original", "Exact", "Folder")[i], 8.0, TEXT)
        label(ax, cx, bottom + 18, f"(−{removed})" if removed else "(all)", 7.6, TEXT)
    block(ax, 366, 133, 120, 20, "#FCEDE4")
    label(ax, 426, 143, f"−{values[0] - values[-1]:.2f} F1 points", 8.7, RUST, True)


def main() -> None:
    verify()
    paired = {(r["view"], r["site"]): r for r in read("paired") if r["model"] == MODEL}
    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()
    selection(ax)
    transfer(ax, paired)
    audit(ax, paired)
    fig.savefig(PAPER / "overview.pdf", dpi=500, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(PAPER / "overview.png", dpi=288)
    plt.close(fig)


if __name__ == "__main__":
    main()
