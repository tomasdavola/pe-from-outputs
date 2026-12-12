import torch

from gpt2 import GPT2

model = GPT2()
d = model.get_probabilistic_output_token("The capital of France is")

assert d.probs.shape == (model.tokenizer.vocab_size,)
assert torch.isclose(d.probs.sum(), torch.tensor(1.0), atol=1e-4)

top = d.probs.topk(5)
for p, i in zip(top.values, top.indices):
    print(f"{model.tokenizer.decode(i)!r:>12}  {p:.3f}")

# k=1 must be exactly the tokens with p >= 0.05 from the single-step distribution
one = model.branch("The capital of France is", 1, 0.05, None)
expected = {model.tokenizer.decode(i): d.probs[i].item() for i in (d.probs >= 0.05).nonzero().flatten()}
assert dict(one) == expected

paths = model.branch("The capital of France is", 3, 0.02, None)
assert all(0 < p <= 1 for _, p in paths) and sum(p for _, p in paths) <= 1
print(f"\nk=3: {len(paths)} paths, total mass {sum(p for _, p in paths):.3f}")
for text, p in sorted(paths, key=lambda x: -x[1]):
    print(f"{text!r:>28}  {p:.4f}")

# one token: matches the single-step distribution
the_id = model._encode(" the")[0]
assert abs(model.get_prob_out_given_in("The capital of France is", " the") - d.probs[the_id].log().item()) < 1e-4

# many tokens: every branch path scores back to its path probability
for text, p in paths:
    assert abs(model.get_prob_out_given_in("The capital of France is", text) - torch.tensor(p).log().item()) < 1e-3

# requiring end-of-text afterwards can only lower the likelihood
assert model.get_prob_out_given_in("The capital of France is", " Paris", must_end=True) < model.get_prob_out_given_in("The capital of France is", " Paris")

print()
for out in [" Paris", "Paris", " London", "lwbvi v"]:
    print(f"log P({out!r:>9} | 'The capital of France is') = {model.get_prob_out_given_in('The capital of France is', out):.3f}")

# top_n keeps exactly the n most likely paths: brute-force k=2 over every second token
n = 5
first = d.probs.topk(n).indices  # a top-n path's first token must itself be top-n
brute = []
for tok in first:
    second = model._next_token_logits(torch.cat([model._encode("The capital of France is"), tok.view(1)])).softmax(-1)
    brute += [(d.probs[tok].item() * q, (tok.item(), j)) for j, q in enumerate(second.tolist())]
expected = sorted(p for p, _ in sorted(brute, reverse=True)[:n])
got = sorted(p for _, p in model.branch("The capital of France is", 2, None, n))
assert all(abs(a - b) < 1e-6 for a, b in zip(got, expected)) and len(got) == n
