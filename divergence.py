import math

import torch

from pyro_models import PyroModel


def restricted_kl(a: tuple[PyroModel, str], b: tuple[PyroModel, str], texts: list[str]) -> tuple[float, float]:
    """KL(a || b) and KL(b || a) in nats between two (model, prompt) pairs.

    Each side scores every text and is renormalized over that shared set, so neither has a zero.
    """
    log_a, log_b = (torch.tensor([m.get_prob_out_given_in(prompt, t) for t in texts]).log_softmax(0) for m, prompt in (a, b))
    kl = lambda p, q: (p.exp() * (p - q)).sum().item()
    return kl(log_a, log_b), kl(log_b, log_a)


@torch.no_grad()
def teacher_forced_js(a: PyroModel, b: PyroModel, input_text: str, output_text: str) -> float:
    """Mean per-token JS divergence in bits between a's and b's next-token distributions over output_text + EOS.

    Both models are fed the correct output at every step (teacher forcing), so they must share a tokenizer.
    """
    prompt, out = a._encode(input_text), a._encode(output_text)
    assert torch.equal(prompt, b._encode(input_text)) and torch.equal(out, b._encode(output_text)), "models tokenize differently"
    ids = torch.cat([prompt, out, torch.tensor([a.tokenizer.eos_token_id])]).unsqueeze(0)
    # the logits at position i predict token i + 1, so these rows are the predictions for each output token and EOS
    log_a, log_b = (m.model(ids).logits[0, len(prompt) - 1 : -1].log_softmax(-1) for m in (a, b))
    log_m = torch.logaddexp(log_a, log_b) - math.log(2)
    kl_to_m = lambda log_p: (log_p.exp() * (log_p - log_m)).sum(-1)
    return ((kl_to_m(log_a) + kl_to_m(log_b)) / 2 / math.log(2)).mean().item()
