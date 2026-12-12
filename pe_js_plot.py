"""JS(m_i, m_r) per copy length 21-40, from kaz_scores.py's scores.pt: one panel per m_i, one line per reference m_r."""
import matplotlib.pyplot as plt
import torch

data = torch.load("scores.pt")
names, JS, lengths = data["names"], data["JS"], data["lengths"]
# grouped by shape: NoPE, RoPE, L_*, ALiBi, T5, f_*
PES = ["none", "rotary", "learned_L_zero", "learned_L", "alibi", "t5", "learned_bias", "learned_bias_alibi", "learned_bias_bucketed", "learned_bias_shared"]
perm = sorted(range(len(names)), key=lambda m: (PES.index(names[m][0]), names[m][1]))
names, JS = [names[m] for m in perm], JS[:, perm][:, :, perm]
LABEL = {
    "none": "NoPE", "rotary": "RoPE", "alibi": "ALiBi", "learned_L_zero": "L_naked", "learned_L": "L_RoPE",
    "learned_bias": "f_naked", "learned_bias_alibi": "f_ALiBi", "learned_bias_bucketed": "f_bucketed",
    "learned_bias_shared": "f_shared", "t5": "T5",
}
LENGTHS = range(21, 41)
per_length = torch.stack([JS[lengths == l].mean(0) for l in LENGTHS])  # [length, i, r]: mean over the 5 prompts

fig, axes = plt.subplots(len(PES), 3, figsize=(13, 2.8 * len(PES)), sharex=True, sharey=True)
colors = plt.cm.tab10.colors
for i, (pe, seed) in enumerate(names):
    ax = axes[PES.index(pe), i % 3]
    for r, (pe_r, _) in enumerate(names):
        if r != i:
            same = pe_r == pe
            ax.plot(LENGTHS, per_length[:, i, r], color=colors[PES.index(pe_r)], lw=2.5 if same else 1, ls="-" if same else "--")
    ax.set_title(f"m_i = {LABEL[pe]} {seed}", fontsize=10)
for ax in axes[-1]:
    ax.set_xlabel("copy length")
for ax in axes[:, 0]:
    ax.set_ylabel("JS (bits)")
fig.legend(handles=[plt.Line2D([], [], color=colors[k], lw=2) for k in range(len(PES))], labels=[LABEL[pe] for pe in PES],
           loc="lower center", ncol=len(PES), title="reference m_r's PE (thick solid = same PE as m_i)")
fig.suptitle("Mean per-token JS(m_i, m_r) per length, teacher-forced, 5 prompts per length")
fig.tight_layout(rect=(0, 0.025, 1, 1))
fig.savefig("figures/js_per_length.png", dpi=110)
print("saved figures/js_per_length.png")

# heatmap: JS(m_i, m_j) averaged over lengths 21-40
M = per_length.mean(0)
fig, ax = plt.subplots(figsize=(14, 12.5))
im = ax.imshow(M, cmap="viridis_r")
ticks = [f"{LABEL[pe]} {seed}" for pe, seed in names]
ax.set_xticks(range(len(names)), ticks, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(names)), ticks, fontsize=8)
for i in range(len(names)):
    for j in range(len(names)):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="white" if M[i, j] > M.max() / 2 else "black")
fig.colorbar(im, label="JS (bits)")
ax.set_title("JS(m_i, m_j): mean per-token JS, averaged over copy lengths 21-40 (teacher-forced)")
fig.tight_layout()
fig.savefig("figures/js_heatmap.png", dpi=130)
print("saved figures/js_heatmap.png")

# same, averaged over seeds: cell (A, B) = mean JS over all pairs (i in A, j in B), skipping i = j
pe_of = torch.tensor([PES.index(pe) for pe, _ in names])
seed_of = torch.tensor([seed for _, seed in names])
masks = {  # which (i, j) pairs each version averages
    "js_heatmap_by_pe": ("all pairs (diagonal: the 6 pairs of different seeds)", ~torch.eye(len(names), dtype=torch.bool)),
    "js_heatmap_by_pe_diffseed": ("only pairs of different seeds (6 per cell)", seed_of[:, None] != seed_of[None]),
}
for file, (desc, mask) in masks.items():
    C = torch.tensor([[M[(pe_of[:, None] == a) & (pe_of[None] == b) & mask].mean() for b in range(len(PES))] for a in range(len(PES))])
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(C, cmap="viridis_r")
    ax.set_xticks(range(len(PES)), [LABEL[pe] for pe in PES], rotation=45, ha="right")
    ax.set_yticks(range(len(PES)), [LABEL[pe] for pe in PES])
    for a in range(len(PES)):
        for b in range(len(PES)):
            ax.text(b, a, f"{C[a, b]:.2f}", ha="center", va="center", fontsize=8, color="white" if C[a, b] > C.max() / 2 else "black")
    fig.colorbar(im, label="JS (bits)")
    ax.set_title(f"JS between PEs, averaged over seed pairs and lengths 21-40\n{desc}", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"figures/{file}.png", dpi=130)
    print(f"saved figures/{file}.png")
