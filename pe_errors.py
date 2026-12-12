"""Which decisions in pe_posterior.py are wrong: misclassified unknowns and pairs on the wrong side of P(same) = 0.5."""
import sys

import torch

sys.argv = sys.argv[:1]
exec(open("pe_posterior.py").read().split("# check:")[0])  # the model and helpers, without the plots

wrong = [(f"{LABEL[pe]} {seed}", LABEL[PES[joint_posterior(class_loglik(u, TEST, {seed})[None]).argmax()]]) for u, (pe, seed) in enumerate(names)]
wrong = [w for w, (pe, _) in zip(wrong, names) if w[1] != LABEL[pe]]
print(f"unknowns misclassified: {len(wrong)} of {len(names)}", wrong)
bad = []
for i, (pi, si) in enumerate(names):
    for k, (pk, sk) in enumerate(names):
        if i < k:
            p = joint_posterior(torch.stack([class_loglik(m, TEST, {si, sk}) for m in (i, k)])).diagonal().sum().item()
            if (p > 0.5) != (pi == pk):
                bad.append((f"{LABEL[pi]} {si}", f"{LABEL[pk]} {sk}", round(p, 3)))
print(f"pairs wrong: {len(bad)} of {len(names) * (len(names) - 1) // 2}", bad)
