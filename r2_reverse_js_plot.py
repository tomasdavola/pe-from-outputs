"""Heatmap of r2_reverse_js.py's JS table (Retrain 2 reverse, seed 256788, lengths 21-40), red boxes around each PE class.

Run: uv run -q --with matplotlib --with numpy python r2_reverse_js_plot.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

data = np.load("r2_reverse_js.npz")
labels, M = list(data["labels"]), data["JS"]
CLASSES = [(0, 1), (1, 2), (2, len(labels))]  # NoPE | RoPE | ALiBi-shaped (ALiBi, T5, f_*), as index ranges

off = M[~np.eye(len(M), dtype=bool)]
for suffix, norm, note in (("", None, ""), ("_log", LogNorm(off.min(), off.max()), ", log colour scale")):
    shown = M if norm is None else np.where(np.eye(len(M), dtype=bool), np.nan, M)  # log can't show the 0 diagonal
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(shown, cmap="viridis_r", norm=norm)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    mid = np.sqrt(off.min() * off.max()) if norm else M.max() / 2  # text turns white past the colour scale's middle
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > mid else "black")
    for a, b in CLASSES:
        ax.add_patch(Rectangle((a - 0.5, a - 0.5), b - a, b - a, fill=False, edgecolor="red", linewidth=2.5))
    fig.colorbar(im, label="JS (bits)")
    ax.set_title("Retrain 2, reverse (seed 256788): mean per-token JS, teacher-forced,\n"
                 f"held-out lengths 21-40 (50 prompts per length){note}", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"figures/r2_reverse_js_heatmap{suffix}.png", dpi=130)
    print(f"saved figures/r2_reverse_js_heatmap{suffix}.png")
