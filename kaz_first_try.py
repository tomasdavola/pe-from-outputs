import json
import sys

import torch

from kaz_model import KazModel
from tasks import TEST_LENGTHS, TRAIN_LENGTHS, exact_match, make_examples

CKPT = sys.argv[1]  # a copy checkpoints/ folder
TRAIN_DATA = "/workspace/repo/data/s2s_copy/cmc_tr20_ts40/train.jsonl"
N_PER_LENGTH = 2

model = KazModel(CKPT)
# the checkpoint only knows the 100 words it was trained on, so draw from those
words = sorted({w for line in open(TRAIN_DATA) for w in json.loads(line)["src_seq"].split()})
# drop <extra_id_57>: decoding a special token loses the space before it, which breaks exact_match's text comparison
words = [w for w in words if w not in model.tokenizer.all_special_tokens]
assert len(words) == 99
print(f"{len(words)} training words, e.g. {words[:12]} ... {words[-5:]}")

for split, lengths in (("train lengths 2-20", TRAIN_LENGTHS), ("test lengths 21-40", TEST_LENGTHS)):
    examples = make_examples("copy", words, lengths, N_PER_LENGTH)
    for ex in examples:  # scoring prompt and target separately must give the tokens training saw for the joined text
        joined = model._encode(ex["prompt"] + ex["target"] + model.tokenizer.eos_token)
        assert torch.equal(joined, torch.cat([model._encode(ex["prompt"]), model._encode(ex["target"]), torch.tensor([model.tokenizer.eos_token_id])])), ex
    print(f"{model.model.config.position_encoding_type} copy, {split}\n  length  exact match  mean log P(target + </s> | prompt)")
    for length in lengths:
        group = [ex for ex in examples if ex["length"] == length]
        acc = sum(exact_match(model, ex) for ex in group) / len(group)
        log_p = sum(model.get_prob_out_given_in(ex["prompt"], ex["target"], must_end=True) for ex in group) / len(group)
        print(f"  {length:>6}  {acc:>11.0%}  {log_p:10.3f}")
