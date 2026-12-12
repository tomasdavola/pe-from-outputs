from divergence import restricted_kl
from gpt2 import GPT2

PROMPTS = ("what is my name", "What is my name")
SHOWN = 5

model = GPT2()
results = {prompt: sorted(model.branch(prompt, 5, None, 100), key=lambda path: -path[1]) for prompt in PROMPTS}

for prompt, paths in results.items():
    print(f"GPT2 on {prompt!r}, k=5, top_n=100 (mass {sum(p for _, p in paths):.3f}):")
    for text, p in paths[:SHOWN]:
        print(f"  {text!r:<36}{p:.2e}")
    print()

texts = sorted({text for paths in results.values() for text, _ in paths})
lower, upper = ((model, prompt) for prompt in PROMPTS)
kl_lu, kl_ul = restricted_kl(lower, upper, texts)
print(f"KL over the {len(texts)} continuations from either prompt (renormalized):")
print(f"  KL(lower || upper) = {kl_lu:.3f} nats")
print(f"  KL(upper || lower) = {kl_ul:.3f} nats")
print(f"  KL(lower || lower) = {restricted_kl(lower, lower, texts)[0]:.3f} nats  (same prompt, must be 0)")
