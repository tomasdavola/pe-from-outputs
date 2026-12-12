"""Copy and reverse tasks, ported from Kazemnejad et al. 2023 (make_copy_dataset.py / make_reverse_dataset.py)."""

import random
import string

from pyro_models import PyroModel

SEED = 9842497
TRAIN_LENGTHS = range(2, 21)
TEST_LENGTHS = range(21, 41)


def single_token_words(model: PyroModel, n: int = 100) -> list[str]:
    """First n words that are exactly one token each, even repeated, under the model's tokenizer.

    Same candidate order as the paper: ASCII characters, then vocab entries in id order.
    """
    tok = model.tokenizer
    candidates = list(string.digits + string.ascii_letters + "!$%&()*+,-./:;<=>")
    candidates += [tok.decode(i).strip() for i in range(len(tok))]
    words = []
    for w in dict.fromkeys(candidates):
        if w and w not in tok.all_special_tokens and len(tok(" ".join([w] * 10), add_special_tokens=False).input_ids) == 10:
            words.append(w)
            if len(words) == n:
                return words
    raise ValueError(f"only {len(words)} single-token words")


def make_examples(task: str, words: list[str], lengths: range, n_per_length: int) -> list[dict]:
    """task is "copy" or "reverse". Prompt format matches the paper: "Copy: a b c [SEP] " -> "a b c"."""
    rng = random.Random(SEED)
    examples = []
    for length in lengths:
        for _ in range(n_per_length):
            src = rng.choices(words, k=length)
            tgt = src if task == "copy" else src[::-1]
            examples.append({"prompt": f"{task.capitalize()}: {' '.join(src)} [SEP] ", "target": " ".join(tgt), "length": length})
    return examples


def exact_match(model: PyroModel, example: dict) -> bool:
    """Greedy-decode the target's length plus EOS; correct iff that is exactly the target followed by EOS."""
    k = len(model._encode(example["target"])) + 1
    [(continuation, _)] = model.branch(example["prompt"], k, None, 1)  # top_n=1 is greedy decoding
    print(continuation.strip())
    return continuation.strip() == example["target"] + model.tokenizer.eos_token
