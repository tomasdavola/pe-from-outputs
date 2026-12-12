"""T5's relative attention bias table (32 distance buckets x 12 heads, its only PE parameters) against NoPE's copy of
the same table, for the Retrain 3 reverse runs. NoPE never uses its table, so it stays at the initialisation both models
share for a given seed: T5 - NoPE is exactly what training changed. Data: r3_t5_bias.npz, extracted on winlap.

Run: uv run -q --with matplotlib --with numpy python r3_t5_bias_plot.py
"""
import matplotlib.pyplot as plt
import numpy as np

d = np.load("r3_t5_bias.npz")
SEEDS = [256788, 146317]
lim = max(np.abs(d[f"{pe}_{s}"]).max() for pe in ("pe_t5", "pe_none") for s in SEEDS)
fig, axes = plt.subplots(len(SEEDS), 3, figsize=(13, 4.2 * len(SEEDS)), sharey=True)
for row, seed in zip(axes, SEEDS):
    t5, nope = d[f"pe_t5_{seed}"], d[f"pe_none_{seed}"]
    for ax, table, title in zip(row, (nope, t5, t5 - nope), ("NoPE (unused = T5's initialisation)", "T5 after training", "T5 - NoPE (what training changed)")):
        im = ax.imshow(table, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_title(f"seed {seed}: {title}", fontsize=9)
        ax.set_xlabel("head")
    row[0].set_ylabel("relative-distance bucket")
    print(f"seed {seed}: per-head range (max - min over buckets) NoPE {np.ptp(nope, 0).mean():.3f}, T5 {np.ptp(t5, 0).mean():.3f}, "
          f"max {np.ptp(t5, 0).max():.3f}; max |T5 - NoPE| {np.abs(t5 - nope).max():.3f}")
fig.colorbar(im, ax=axes, label="bias added to attention logits", shrink=0.6)
fig.suptitle("Retrain 3, reverse: T5 relative attention bias vs NoPE's untouched copy (same seed = same initialisation)")
fig.savefig("figures/r3_t5_bias_diff.png", dpi=120, bbox_inches="tight")
print("saved figures/r3_t5_bias_diff.png")
