import json

from divergence import teacher_forced_js
from kaz_model import KazModel
from tasks import TEST_LENGTHS, TRAIN_LENGTHS, make_examples

NOPE = "/workspace/run/experiments/s2s_copy__cmc_tr20_ts40__pe_none/seed_256788/checkpoints"
ROPE = "/mnt/c/Users/third/probproj/ckpt_rotary_256788"
TRAIN_DATA = "/workspace/repo/data/s2s_copy/cmc_tr20_ts40/train.jsonl"
N_PER_LENGTH = 2
LENGTHS = range(TRAIN_LENGTHS.start, TEST_LENGTHS.stop)

nope, rope = KazModel(NOPE), KazModel(ROPE)
# same 99 training words as kaz_first_try.py (<extra_id_57> dropped)
words = sorted({w for line in open(TRAIN_DATA) for w in json.loads(line)["src_seq"].split()} - set(nope.tokenizer.all_special_tokens))
examples = make_examples("copy", words, LENGTHS, N_PER_LENGTH)
assert teacher_forced_js(nope, nope, examples[0]["prompt"], examples[0]["target"]) < 1e-6  # a model against itself

print("copy, teacher-forced JS(NoPE, RoPE), mean bits per target token\n  length      JS")
for length in LENGTHS:
    group = [ex for ex in examples if ex["length"] == length]
    js = sum(teacher_forced_js(nope, rope, ex["prompt"], ex["target"]) for ex in group) / len(group)
    print(f"  {length:>6}  {js:6.4f}" + ("   <- first test length" if length == TEST_LENGTHS.start else ""))
