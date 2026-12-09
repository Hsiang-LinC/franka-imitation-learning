"""Project page figure 1: the evaluation pipeline (D12). Run with the analysis kernel's Python:
    python site/figures/pipeline.py site/figures/pipeline.png   (also writes the .svg next to it)
"""
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

# Same stage colours as notebooks 05 and 06.
STAGE_COLOR = {"grasp": "#fdae6b", "transport": "#e6550d", "place": "#9e9ac8", "insert": "#54278f"}
BLUE, GRAY, DARK, RED = "#4C78A8", "#f3f3f3", "#222222", "#E45756"
W, GAP = 2.3, 0.4  # column width and gap
X = [0.2 + i * (W + GAP) for i in range(5)]

fig, ax = plt.subplots(figsize=(13.5, 5.8))
ax.set_xlim(0, X[-1] + W + 0.2)
ax.set_ylim(0, 6.0)
ax.axis("off")


def box(x, y, w, h, title, lines=(), sub=None, fc=GRAY, ec="#8C8C8C", lw=1.0, tc=DARK, size=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=lw))
    ax.text(x + 0.16, y + h - 0.2, title, fontsize=11, weight="bold", color=tc, va="top")
    off = 0.58
    if sub:
        ax.text(x + 0.16, y + h - 0.55, sub, fontsize=9, color="#555555", va="top", style="italic")
        off = 0.95
    for i, line in enumerate(lines):
        ax.text(x + 0.16, y + h - off - 0.32 * i, line, fontsize=size, color=DARK, va="top")


def arrow(x0, y0, x1, y1, color="#555555", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14,
                                 color=color, lw=1.5, ls=ls, shrinkA=0, shrinkB=0))


for x, name in zip(X, ["DATA", "TRAIN", "SELECT", "REPORT", "ANALYZE"]):
    ax.text(x + W / 2, 5.75, name, fontsize=11.5, weight="bold", color=BLUE, ha="center")

top, h = 3.0, 2.45
box(X[0], top, W, h, "Human demos", ["200 Square demos", "180 train", "20 validation"])
box(X[1], top, W, h, "Policies", ["BC-RNN (state)", "ACT", "Diffusion Policy", "pi0 + LoRA"])
box(X[2], top, W, h, "Selection", ["rollouts per checkpoint", "best success rate,", "not validation loss"],
    sub="50 initial states", ec=BLUE, lw=1.7)
box(X[3], top, W, h, "Report", ["chosen checkpoint", "runs once"], sub="50 held-out initial states", ec=BLUE, lw=1.7)
box(X[4], top, W, h, "Analysis", ["paired by initial state", "failure stage:"])

# Failure stages as chevrons, names underneath so they stay readable.
cw, ch, tip, y0 = 0.47, 0.32, 0.09, top + 0.75
for i, (stage, color) in enumerate(STAGE_COLOR.items()):
    x = X[4] + 0.16 + i * (cw + 0.04)
    pts = [(x, y0), (x + cw, y0), (x + cw + tip, y0 + ch / 2), (x + cw, y0 + ch), (x, y0 + ch)]
    if i:
        pts.append((x + tip, y0 + ch / 2))
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec="white", lw=0.8))
    ax.text(x + cw / 2 + 0.05, y0 - 0.1 - 0.26 * (i % 2), stage, fontsize=7.5, ha="center", va="top", color=DARK)

mid = top + h / 2
for i in range(4):
    arrow(X[i] + W, mid, X[i + 1], mid)

# Ablations: some retrain, some only re-evaluate. Both go through selection and report.
bh, by = 1.75, 0.55
box(X[1], by, 2 * W + GAP, bh, "Ablations, same path",
    ["• chunk size (retrain)", "• delta vs absolute actions (retrain)", "• DDIM / flow steps (evaluation only)"],
    fc="#e7f1fb", ec=BLUE, lw=1.2, tc=BLUE)
arrow(X[1] + W / 2, top, X[1] + W / 2, by + bh, color=BLUE, ls="--")
arrow(X[2] + W / 2, by + bh, X[2] + W / 2, top, color=BLUE)

# Rules fixed before each run.
box(X[3], by, 2 * W + GAP, bh, "Fixed before each run",
    ["• selection rule and tolerance (e.g. ≤ 3/50 loss)", "• report set used once per setting",
     "• exact McNemar, α = 0.05, Wilson 95% CI", "• a written prediction"],
    fc="#fbebeb", ec=RED, lw=1.3, tc=RED, size=9)
arrow(X[3] + W / 2, by + bh, X[3] + W / 2, top, color=RED)

ax.text((X[0] + X[-1] + W) / 2, 0.18,
        "Every method and setting runs one episode from each of the same 50 + 50 initial states, checked by a hash.",
        fontsize=9.5, ha="center", style="italic", color="#444444")

out = sys.argv[1] if len(sys.argv) > 1 else "pipeline.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
fig.savefig(out.rsplit(".", 1)[0] + ".svg", bbox_inches="tight")
print("wrote", out)
