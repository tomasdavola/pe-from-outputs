"""Which PE is an unknown copy model? Pyro enumerates the unknown PE assignments exactly, using kaz_scores.py's scores.

Each PE class is a mixture over its reference seeds. The unknown's own seed is never a reference: for an
unknown with seed s, every class's references are its two seeds other than s (A and B).
"""
import math
import random

import matplotlib.pyplot as plt
import pyro
import pyro.distributions as dist
import torch
from pyro import poutine
from pyro.infer import config_enumerate

data = torch.load("scores.pt")
names, S = data["names"], data["S"]
PES = list(dict.fromkeys(pe for pe, _ in names))
LABEL = {
    "none": "NoPE", "rotary": "RoPE", "alibi": "ALiBi", "learned_L_zero": "L_naked", "learned_L": "L_RoPE",
    "learned_bias": "f_naked", "learned_bias_alibi": "f_ALiBi", "learned_bias_bucketed": "f_bucketed",
    "learned_bias_shared": "f_shared", "t5": "T5",
}
TEST = [j for j, length in enumerate(data["lengths"]) if length > 20]


def class_loglik(u: int, prompts: list[int], exclude_seeds: set[int]) -> torch.Tensor:
    """[K]: log P(u's observations on prompts | PE = c), averaging over c's reference seeds."""
    out = []
    for pe in PES:
        refs = [r for r, (p, s) in enumerate(names) if p == pe and s not in exclude_seeds]
        out.append(S[prompts][:, u, refs].sum(0).logsumexp(0) - math.log(len(refs)))
    return torch.stack(out)


@config_enumerate
def model(loglik: torch.Tensor):
    """loglik [n_models, K]. Each model's PE is uniform over the K classes, and its observations score loglik[i, pe]."""
    for i in range(len(loglik)):
        pe = pyro.sample(f"pe_{i}", dist.Categorical(logits=torch.zeros(len(PES))))
        pyro.factor(f"obs_{i}", loglik[i][pe])


def joint_posterior(loglik: torch.Tensor) -> torch.Tensor:
    """Exact posterior over every PE assignment by Pyro's enumeration: shape [K] * n, model 0 on the last dim."""
    trace = poutine.trace(poutine.enum(model, first_available_dim=-1)).get_trace(loglik)
    trace.compute_log_prob()
    log_joint = sum(site["log_prob"] for site in trace.nodes.values() if site["type"] == "sample")
    return (log_joint - log_joint.logsumexp(tuple(range(log_joint.dim())))).exp()


# check: with uniform priors, one model's posterior is the softmax of its class log-likelihoods
ll = class_loglik(0, TEST[:3], {names[0][1]})
assert torch.allclose(joint_posterior(ll[None]), ll.softmax(0), atol=1e-6)

# 1. posterior vs number of observed prompts, for each of the 9 unknowns
order = random.Random(0).sample(TEST, len(TEST))
fig, axes = plt.subplots(len(PES), 3, figsize=(12, 3 * len(PES)), sharex=True, sharey=True)
for u, (pe, seed) in enumerate(names):
    ax = axes[PES.index(pe), u % 3]
    curves = torch.stack([joint_posterior(class_loglik(u, order[:n], {seed})[None]) for n in range(len(order) + 1)])
    for k, c in enumerate(PES):
        ax.plot(curves[:, k], label=f"P({LABEL[c]})", lw=2)
    ax.set_title(f"unknown: {LABEL[pe]} seed {seed}", fontsize=10)
    ax.set_ylim(-0.03, 1.03)
for ax in axes[-1]:
    ax.set_xlabel("# test-length prompts observed (lengths 21-40)")
for ax in axes[:, 0]:
    ax.set_ylabel("posterior")
axes[0, 0].legend(loc="center right")
fig.suptitle("Which PE is the unknown? References A, B = the other two seeds of each PE; uniform prior")
fig.tight_layout()
fig.savefig("posterior_vs_samples.png", dpi=130)

# 2. pairwise P(same PE) for every pair of unknowns, using all test-length prompts
P = torch.full((len(names), len(names)), float("nan"))
for i, (_, si) in enumerate(names):
    for k, (_, sk) in enumerate(names):
        if i != k:
            post = joint_posterior(torch.stack([class_loglik(m, TEST, {si, sk}) for m in (i, k)]))
            P[i, k] = post.diagonal().sum()
fig, ax = plt.subplots(figsize=(10, 9))
im = ax.imshow(P, vmin=0, vmax=1, cmap="viridis")
ticks = [f"{LABEL[pe]} {seed}" for pe, seed in names]
ax.set_xticks(range(len(names)), ticks, rotation=45, ha="right")
ax.set_yticks(range(len(names)), ticks)
for i in range(len(names) if len(names) <= 15 else 0):  # numbers stop being readable past 15 models
    for k in range(len(names)):
        if i != k:
            ax.text(k, i, f"{P[i, k]:.2f}", ha="center", va="center", color="white" if P[i, k] < 0.5 else "black", fontsize=8)
fig.colorbar(im, label="P(same PE | both models' outputs)")
ax.set_title(f"P(H0: same PE) for each pair, {len(TEST)} test prompts\n(references: seeds not used by either model; prior P(same) = 1/{len(PES)})")
fig.tight_layout()
fig.savefig("pairwise_same_pe.png", dpi=130)
print(f"saved posterior_vs_samples.png, pairwise_same_pe.png ({len(TEST)} test prompts)")
