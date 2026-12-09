"""Project page figure 2: pi0 + LoRA as trained here (D16). Layout after Black et al. 2024, Fig. 3.
Run with the analysis kernel's Python:  python site/figures/pi0_lora.py site/figures/pi0_lora.png  (also writes .svg)
Trainable parts from the adapter config: LoRA r = 32 on q, k, v, o, gate, up, down of both Gemma
stacks; vision tower, projector, state/action projections and action-time MLP trained in full.
"""
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

IMG, TXT, STATE, ACT = "#4C78A8", "#B279A2", "#54A24B", "#F58518"  # same roles as notebook 04
FULL, LORA_FC, DARK = "#9ecae1", "#f3f3f3", "#222222"

fig, ax = plt.subplots(figsize=(13, 5.4))
ax.set_xlim(0, 13)
ax.set_ylim(0, 5.4)
ax.axis("off")


def rbox(x, y, w, h, fc, ec="#555555", hatch=None, lw=1.2, r=0.12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, hatch=hatch))


def arrow(x0, y0, x1, y1, color="#555555", style="-|>", ls="-", rad=0.0, lw=1.4):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=13, color=color,
                                 lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def tokens(x, y, n, color, w=0.26, gap=0.06):
    for i in range(n):
        ax.add_patch(FancyBboxPatch((x + i * (w + gap), y), w, 0.16, boxstyle="round,pad=0.01,rounding_size=0.07",
                                    fc="white", ec=color, lw=1.2))


# --- Inputs: two cameras through the vision tower, and the task prompt.
for i, (name, cx) in enumerate([("front camera", 0.9), ("wrist camera", 2.6)]):
    ax.add_patch(Rectangle((cx - 0.55, 0.25), 1.1, 0.75, fc="#dfe9f3", ec=IMG, lw=1.2))
    ax.text(cx, 0.62, f"{name}\n84² → 224²", ha="center", va="center", fontsize=8, color=DARK)
    ax.add_patch(Polygon([(cx - 0.6, 1.2), (cx + 0.6, 1.2), (cx + 0.35, 1.8), (cx - 0.35, 1.8)],
                         closed=True, fc=FULL, ec=IMG, lw=1.2))
    ax.text(cx, 1.5, "SigLIP\n+ projector", ha="center", va="center", fontsize=8, color=DARK)
    arrow(cx, 1.0, cx, 1.2, color=IMG)
    arrow(cx, 1.8, cx, 2.25, color=IMG)
ax.text(4.55, 1.55, "“Pick up the square nut\nand place it onto\nthe square peg.”", ha="center", va="center",
        fontsize=8.5, color=TXT, style="italic")
arrow(4.55, 1.85, 4.55, 2.25, color=TXT)

# --- Pre-trained VLM (prefix): image and text tokens around the Gemma block.
rbox(0.2, 2.25, 5.3, 2.1, LORA_FC, hatch="////", ec="#555555")
for x0, n, c in [(0.35, 4, IMG), (2.05, 4, IMG), (3.75, 4, TXT)]:
    tokens(x0, 2.38, n, c)
    tokens(x0, 4.06, n, c)
rbox(0.6, 2.85, 4.5, 0.95, "white", ec="#555555", lw=1.0)
ax.text(2.85, 3.48, "pre-trained VLM", ha="center", fontsize=11, weight="bold", color=DARK)
ax.text(2.85, 3.08, "Gemma (2.6B) language model", ha="center", fontsize=9, color="#555555")
ax.text(2.85, 4.62, "PREFIX · computed once per chunk", ha="center", fontsize=9.5, weight="bold", color=IMG)

# --- KV cache to the action expert.
arrow(5.5, 3.3, 6.55, 3.3, color=DARK, lw=2.0)
ax.text(6.02, 3.45, "KV cache", ha="center", fontsize=8.5, color=DARK)

# --- Action expert (suffix): state token + 50 action tokens, repeated N times.
rbox(6.55, 2.25, 3.4, 2.1, LORA_FC, hatch="////", ec="#555555")
tokens(6.7, 2.38, 1, STATE)
tokens(7.2, 2.38, 7, ACT, w=0.24, gap=0.05)
tokens(7.2, 4.06, 7, ACT, w=0.24, gap=0.05)
rbox(6.9, 2.85, 2.7, 0.95, "white", ec="#555555", lw=1.0)
ax.text(8.25, 3.48, "action expert", ha="center", fontsize=11, weight="bold", color=DARK)
ax.text(8.25, 3.08, "Gemma (300M)", ha="center", fontsize=9, color="#555555")
ax.text(8.25, 4.62, "SUFFIX · N Euler steps", ha="center", fontsize=9.5, weight="bold", color=ACT)

# Inputs to the expert, through projections trained in full.
for x, label, color in [(6.85, "proprioception qₜ", STATE), (8.6, "noisy actions x, time τ", ACT)]:
    rbox(x - 0.55, 1.35, 1.1 if color == STATE else 1.5, 0.45, FULL, ec=color, r=0.08)
    ax.text(x if color == STATE else x + 0.2, 1.57, "state proj" if color == STATE else "action + time MLP",
            ha="center", va="center", fontsize=8, color=DARK)
    ax.text(x if color == STATE else x + 0.2, 1.05, label, ha="center", va="center", fontsize=8.5, color=color)
    arrow(x if color == STATE else x + 0.2, 1.8, x if color == STATE else x + 0.2, 2.25, color=color)

# Output projection and the Euler loop back to the noisy actions.
rbox(10.35, 3.05, 1.15, 0.5, FULL, ec=ACT, r=0.08)
ax.text(10.92, 3.3, "action out\nproj", ha="center", va="center", fontsize=8, color=DARK)
arrow(9.95, 3.3, 10.35, 3.3, color=ACT)
arrow(10.92, 3.05, 9.25, 1.32, color=ACT, ls="--", rad=-0.35)
ax.text(10.95, 1.55, "x ← x + v·Δτ\nrepeat N = 10\n(or 1, see F4)", fontsize=8.5,
        color=ACT, va="center")
arrow(10.92, 3.55, 10.92, 4.2, color=ACT)
ax.text(10.92, 4.42, "50 actions (10-D)\nexecute 8, then re-plan", ha="center", va="center", fontsize=9, color=DARK)

# --- Legend.
for i, (fc, hatch, label) in enumerate([(FULL, None, "trained in full"),
                                        (LORA_FC, "////", "frozen weights + LoRA (r = 32)")]):
    x = 0.3 + i * 2.6
    ax.add_patch(Rectangle((x, 5.05), 0.35, 0.22, fc=fc, ec="#555555", hatch=hatch))
    ax.text(x + 0.45, 5.16, label, fontsize=9, va="center", color=DARK)

out = sys.argv[1] if len(sys.argv) > 1 else "pi0_arch.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
fig.savefig(out.rsplit(".", 1)[0] + ".svg", bbox_inches="tight")
print("wrote", out)
