"""Exact-match accuracy against sequence length for the Retrain 3 reverse runs (trained on lengths 2-20), from
r3_accuracy.json: {"<pe>/<seed>": {length: accuracy}}, lengths 2-20 from the validation set and 21-40 from the test set.
One colour per PE, one line style per seed.

Run: uv run -q --with matplotlib python r3_accuracy_plot.py
"""
import json

import matplotlib.pyplot as plt

PES = {"pe_none": "NoPE", "pe_rotary": "RoPE", "pe_alibi": "ALiBi", "pe_abs_sin": "APE (sin)", "pe_t5": "RPE (T5)"}
STYLES = {"256788": "-", "146317": "--", "234054": ":"}
acc = json.load(open("r3_accuracy.json"))

fig, ax = plt.subplots(figsize=(9, 5))
for colour, pe in zip(plt.cm.tab10.colors, PES):
    for seed, style in STYLES.items():
        if f"{pe}/{seed}" in acc:
            curve = acc[f"{pe}/{seed}"]
            lengths = sorted(map(int, curve))
            ax.plot(lengths, [curve[str(n)] for n in lengths], style, color=colour, marker="o", markersize=2.5, label=f"{PES[pe]} {seed}")
ax.axvspan(20.5, 40.5, color="grey", alpha=0.12, label="OOD (test set)")
ax.set(xlabel="sequence length (tokens)", ylabel="exact-match accuracy", xlim=(1.5, 40.5), ylim=(-0.02, 1.02),
       xticks=range(2, 41, 2), title="Retrain 3, reverse: accuracy by length (trained on lengths 2-20)")
ax.legend(fontsize=7, ncol=2, loc="lower left")
fig.tight_layout()
fig.savefig("figures/r3_accuracy_by_length.png", dpi=130)
print("saved figures/r3_accuracy_by_length.png")
