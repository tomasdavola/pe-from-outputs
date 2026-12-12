"""JS by output token position for the Retrain 3 reverse runs, from r3_reverse_js.npz's JS_by_position
[length 21..40, model, model, position]. A 5x5 grid of panels, one per PE pair (averaged over pairs of distinct models,
diagonal panels = same PE, different seed). In each panel x is the sequence length, y the output position (position k
is the k-th reversed word, the last one EOS), colour is mean JS in bits. Lines show how far each model gets: the median
over prompts of the first position whose argmax is wrong (row PE red, column PE blue; on the diagonal, seed 1 red, seed 2 blue). At lengths where most prompts
are fully correct the line runs along the top edge (the EOS position).

Run: uv run -q --with matplotlib --with numpy python r3_reverse_js_position_plot.py
"""
import matplotlib.pyplot as plt
import numpy as np

data = np.load("r3_reverse_js.npz")
models = list(data["labels"])
J = np.moveaxis(data["JS_by_position"], -1, 1)  # [length, position, model, model]
pe_of = [m.rsplit(" ", 1)[0] for m in models]
pes = list(dict.fromkeys(pe_of))
lengths = np.arange(21, 41)
first_error = data["first_error"]  # [model, prompt], 0-based, = target length when there is no error
J = np.where((np.arange(J.shape[1])[None, :] <= lengths[:, None])[:, :, None, None], J, np.nan)  # a length-n target has n + 1 tokens (EOS last)


def fail_line(ax, idx, **style):  # median 1-based first-error position per length over the given models
    rows = first_error[idx].reshape(-1, 20, 50).transpose(1, 0, 2).reshape(20, -1)
    ax.plot(lengths, np.minimum(np.median(rows, axis=1) + 1, lengths + 1), **style)  # no error: drawn on the top (EOS) edge


def panel(ax, pa, pb, fontsize=9):  # JS heatmap for a PE pair plus both failure lines; returns the image
    pairs = [(i, j) for i in range(len(models)) for j in range(len(models)) if i != j and pe_of[i] == pa and pe_of[j] == pb]
    im = ax.imshow(np.mean([J[:, :, i, j] for i, j in pairs], axis=0).T, cmap="viridis_r", vmin=0, vmax=1, aspect="auto",
                   origin="lower", extent=(20.5, 40.5, 0.5, J.shape[1] + 0.5))
    row_idx = [i for i, p in enumerate(pe_of) if p == pa]
    col_idx = [i for i, p in enumerate(pe_of) if p == pb]
    if pa == pb:  # same PE: red = first seed, blue = second seed
        row_idx, col_idx = row_idx[:1], row_idx[1:2]
    fail_line(ax, row_idx, color="red", linewidth=2.6, label="row PE (diagonal: seed 1): first wrong token")
    fail_line(ax, col_idx, color="deepskyblue", linewidth=1.6, label="column PE (diagonal: seed 2): first wrong token")
    ax.set_title(f"{pa}, different seeds" if pa == pb else f"{pa} vs {pb}", fontsize=fontsize, fontweight="bold" if pa == pb else None)
    return im


fig, axes = plt.subplots(len(pes), len(pes), figsize=(3 * len(pes), 2.4 * len(pes)), sharex=True, sharey=True)
for a, pa in enumerate(pes):
    for b, pb in enumerate(pes):
        if b < a:  # mirror of the (b, a) panel, JS is symmetric
            axes[a, b].set_axis_off()
        else:
            im = panel(axes[a, b], pa, pb)
for ax in axes.diagonal():
    ax.tick_params(labelbottom=True, labelleft=True)
axes[-1, -1].set_xlabel("sequence length")
axes[0, 0].set_ylabel("output token position")
handles, labels = axes[0, 1].get_legend_handles_labels()
handles.append(plt.Line2D([], [], color="none"))
labels.append("line on the top edge = no failure")
fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.13, 0.12), fontsize=10)
fig.colorbar(im, ax=axes, label="mean JS (bits)", shrink=0.6)
seeds = len(set(m.rsplit(" ", 1)[1] for m in models))
fig.suptitle(f"Retrain 3, reverse ({seeds} seeds, trained on lengths 2-20): teacher-forced JS by output token position, "
             "OOD lengths 21-40", fontsize=12)
fig.savefig("figures/r3_reverse_js_by_position.png", dpi=110, bbox_inches="tight")
print("saved figures/r3_reverse_js_by_position.png")

# Slide 29: pairs that both fail at length 25, where JS rises late or never
examples = [("NoPE", "ALiBi"), ("ALiBi", "RPE (T5)"), ("ALiBi", "ALiBi"), ("NoPE", "RPE (T5)"), ("NoPE", "NoPE"), ("RPE (T5)", "RPE (T5)")]
fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), sharex=True, sharey=True)
for ax, (pa, pb) in zip(axes.flat, examples):
    im = panel(ax, pa, pb, fontsize=14)
for ax in axes[-1]:
    ax.set_xlabel("sequence length", fontsize=12)
for ax in axes[:, 0]:
    ax.set_ylabel("output token position", fontsize=12)
fig.colorbar(im, ax=axes, label="mean JS (bits)", shrink=0.8)
fig.savefig("figures/r3_reverse_js_same_failure.png", dpi=140, bbox_inches="tight")
print("saved figures/r3_reverse_js_same_failure.png")
