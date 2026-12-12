from divergence import restricted_kl
from gpt2 import GPT2
from pythia70m import Pythia70M

PROMPT = "Hi my name is"
SHOWN = 20

models = {M.__name__: M() for M in (GPT2, Pythia70M)}
results = {name: sorted(m.branch(PROMPT, 5, None, 100), key=lambda path: -path[1]) for name, m in models.items()}

print(f"{PROMPT!r}, k=5, top_n=100\n")
print(f"{'':>5}" + "".join(f"{name:<46}" for name in results))
for rank in range(SHOWN):
    row = "".join(f"{text!r:<36}{p:<10.2e}" for text, p in (paths[rank] for paths in results.values()))
    print(f"{rank + 1:>4} " + row)
print(f"\n{'mass':<5}" + "".join(f"{sum(p for _, p in paths):<46.3f}" for paths in results.values()))

texts = sorted({text for paths in results.values() for text, _ in paths})
kl_gp, kl_pg = restricted_kl((models["GPT2"], PROMPT), (models["Pythia70M"], PROMPT), texts)
print(f"\nKL over the {len(texts)} continuations from either model (renormalized):")
print(f"  KL(GPT2 || Pythia70M) = {kl_gp:.3f} nats")
print(f"  KL(Pythia70M || GPT2) = {kl_pg:.3f} nats")
