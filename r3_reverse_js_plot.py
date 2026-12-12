"""Plots of r3_reverse_js.py's output (Retrain 3 reverse, trained on lengths 2-20, OOD lengths 21-40):
- r3_reverse_js_heatmap_models: JS between every individual model (PE x seed)
- r3_reverse_js_heatmap_by_pe(_log): JS averaged over model pairs per PE pair. The diagonal is same PE, different seed
  (blank until a PE has two seeds), the baseline the off-diagonal must beat for JS to identify the PE.
- r3_reverse_js_by_length: the PE-pair averages against length, dashed lines for same PE, different seed.
Each PE is its own class, so there are no class boxes.

Run: uv run -q --with matplotlib --with numpy python r3_reverse_js_plot.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

data = np.load("r3_reverse_js.npz")
models, M, by_length = list(data["labels"]), data["JS"], data["JS_by_length"]
pe_of = [m.rsplit(" ", 1)[0] for m in models]
pes = list(dict.fromkeys(pe_of))
seeds = len(set(m.rsplit(" ", 1)[1] for m in models))
TITLE = f"Retrain 3, reverse ({seeds} seed{'s' * (seeds > 1)}, trained on lengths 2-20): mean per-token JS,\nteacher-forced, OOD lengths 21-40 (50 prompts per length)"


def pe_average(J):  # [..., model, model] -> [..., pe, pe], mean over pairs of distinct models
    out = np.full(J.shape[:-2] + (len(pes), len(pes)), np.nan)
    for a, pa in enumerate(pes):
        for b, pb in enumerate(pes):
            pairs = [(i, j) for i in range(len(models)) for j in range(len(models)) if i != j and pe_of[i] == pa and pe_of[j] == pb]
            if pairs:
                out[..., a, b] = np.mean([J[..., i, j] for i, j in pairs], axis=0)
    return out


def heatmap(matrix, labels, name, norm=None, note="", size=6, fontsize=9):
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    shown = matrix if norm is None else np.where(np.eye(len(matrix), dtype=bool) & (matrix == 0), np.nan, matrix)
    im = ax.imshow(shown, cmap="viridis_r", norm=norm, **({} if norm else {"vmin": 0, "vmax": 1}))
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    finite = matrix[np.isfinite(matrix) & (matrix > 0)]
    mid = np.sqrt(finite.min() * finite.max()) if norm else 0.5  # text turns white past the colour scale's middle
    for i in range(len(labels)):
        for j in range(len(labels)):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", fontsize=fontsize, color="white" if matrix[i, j] > mid else "black")
    fig.colorbar(im, label="JS (bits)")
    ax.set_title(TITLE + note, fontsize=9)
    fig.tight_layout()
    fig.savefig(f"figures/{name}.png", dpi=130)
    print(f"saved figures/{name}.png")


P = pe_average(M)
heatmap(M, models, "r3_reverse_js_heatmap_models", size=max(6, 0.6 * len(models)), fontsize=7)
heatmap(P, pes, "r3_reverse_js_heatmap_by_pe", note="\naveraged over model pairs, diagonal = same PE, different seed")
finite = P[np.isfinite(P) & (P > 0)]
heatmap(P, pes, "r3_reverse_js_heatmap_by_pe_log", LogNorm(finite.min(), finite.max()), ", log colour scale\naveraged over model pairs, diagonal = same PE, different seed")

# each row minus its own diagonal: how much further a different PE is than the row PE's other seed (> 0 = separable)
D = P - np.diag(P)[:, None]
lim = np.abs(D).max()
fig, ax = plt.subplots(figsize=(6, 5.1))
im = ax.imshow(D, cmap="RdBu", vmin=-lim, vmax=lim)
ax.set_xticks(range(len(pes)), pes, rotation=45, ha="right")
ax.set_yticks(range(len(pes)), pes)
for i in range(len(pes)):
    for j in range(len(pes)):
        ax.text(j, i, f"{D[i, j]:+.2f}", ha="center", va="center", fontsize=9, color="white" if abs(D[i, j]) > lim / 2 else "black")
fig.colorbar(im, label="JS(row, column) − JS(row, row) (bits)")
fig.tight_layout()
fig.savefig("figures/r3_reverse_js_heatmap_delta.png", dpi=130)
print("saved figures/r3_reverse_js_heatmap_delta.png")

PL = pe_average(by_length)
fig, ax = plt.subplots(figsize=(8, 5))
for a in range(len(pes)):
    for b in range(a, len(pes)):
        if np.isfinite(PL[0, a, b]):
            same = a == b
            ax.plot(range(21, 41), PL[:, a, b], marker="o", markersize=3, linestyle="--" if same else "-",
                    label=f"{pes[a]}, different seeds" if same else f"{pes[a]} vs {pes[b]}")
ax.set(xlabel="length", ylabel="mean per-token JS (bits)", ylim=(0, 1), xticks=range(21, 41, 2),
       title=f"Retrain 3, reverse ({seeds} seed{'s' * (seeds > 1)}): JS between PEs by OOD length")
ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig("figures/r3_reverse_js_by_length.png", dpi=130)
print("saved figures/r3_reverse_js_by_length.png")
