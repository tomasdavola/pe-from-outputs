from __future__ import annotations  # `float | None` hints on Python 3.9 (the Kazemnejad env)

import heapq

import pyro.distributions as dist
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class PyroModel:
    """A language model whose next-token prediction is a Pyro distribution.

    Subclasses set `hf_name` for any HuggingFace causal LM, or override
    __init__ / _next_token_logits for custom checkpoints.
    """

    hf_name: str

    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.hf_name)
        # float32 so every model's probabilities have the same precision (Pythia ships float16 weights)
        self.model = AutoModelForCausalLM.from_pretrained(self.hf_name, dtype=torch.float32).eval()

    @torch.no_grad()
    def _next_token_logits(self, ids: torch.Tensor) -> torch.Tensor:
        return self.model(ids.unsqueeze(0)).logits[0, -1]

    def _encode(self, text: str) -> torch.Tensor:
        return self.tokenizer(text, return_tensors="pt").input_ids[0]

    def get_probabilistic_output_token(self, input_text: str) -> dist.Categorical:
        return dist.Categorical(logits=self._next_token_logits(self._encode(input_text)))

    def branch(self, input_text: str, k: int, min_p: float | None, top_n: int | None) -> list[tuple[str, float]]:
        """k-token continuations with their path probabilities.

        min_p: keep a token only if its own step probability is >= min_p.
        top_n: after each step keep only the top_n most likely paths.
        Pass None to skip one; if both are given, both apply.
        """
        if min_p is None and top_n is None:
            raise ValueError("give min_p, top_n, or both")
        prompt = self._encode(input_text)
        paths = [(prompt, 1.0)]
        for _ in range(k):
            next_paths = []
            for ids, p in paths:
                probs = self._next_token_logits(ids).softmax(-1)
                # a path in the overall top_n can only extend its parent by one of the parent's top_n tokens
                candidates = probs.topk(top_n).indices if top_n is not None else torch.arange(len(probs))
                if min_p is not None:
                    candidates = candidates[probs[candidates] >= min_p]
                for tok in candidates:
                    next_paths.append((torch.cat([ids, tok.view(1)]), p * probs[tok].item()))
            if top_n is not None:
                next_paths = heapq.nlargest(top_n, next_paths, key=lambda path: path[1])
            paths = next_paths
        return [(self.tokenizer.decode(ids[len(prompt):]), p) for ids, p in paths]

    @torch.no_grad()
    def get_prob_out_given_in(self, input_text: str, output_text: str, must_end: bool = False) -> float:
        """log P(model continues input_text with output_text), optionally followed by end-of-text."""
        prompt, out = self._encode(input_text), self._encode(output_text)
        if len(prompt) == 0:
            raise ValueError("input_text must contain at least one token")
        if must_end:
            out = torch.cat([out, torch.tensor([self.tokenizer.eos_token_id])])
        log_probs = self.model(torch.cat([prompt, out]).unsqueeze(0)).logits[0].log_softmax(-1)
        # the logits at position i predict token i + 1
        return log_probs[len(prompt) - 1 : -1].gather(1, out.unsqueeze(1)).sum().item()

