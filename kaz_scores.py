"""Teacher-forced cross scores between copy checkpoints (each PE in PES x 3 seeds), for pe_posterior.py.

S[j, u, r] = sum over target tokens t of sum_v q_u,t(v) log p_r,t(v): how well reference r predicts unknown u's
full output distribution on prompt j (the expected log-likelihood of u's output under r, i.e. soft evidence).
gold[j, m] = log P_m(target + </s> | prompt), as a check that every checkpoint loaded correctly.

30 models don't fit in memory together, so each is loaded alone and its full log-probs (every target position,
every vocab token) are cached on disk as float16; S is then computed a chunk of prompts at a time.
Adding a PE only runs the new models.

The checkpoints need two versions of the repo's code, which can't be imported together, so run once per version:
    python kaz_scores.py nov; python kaz_scores.py epl
Each run computes only its version's models; S is written once every model is cached.
"""
import gc
import json
import math
import os
import sys

SRC = {"nov": "/mnt/c/Users/third/probproj/kaz_src_nov/src", "epl": "/mnt/c/Users/third/probproj/kaz_src_epl/src"}
os.environ["KAZ_SRC"] = SRC[sys.argv[1]]  # read by kaz_model at import

import numpy as np
import torch
from transformers import AutoTokenizer

from kaz_model import KazModel
from tasks import make_examples

# PE -> (checkpoint path, code version it was trained with)
PES = {
    "none": ("/workspace/run/experiments/s2s_copy__cmc_tr20_ts40__pe_none/seed_{}/checkpoints", "nov"),
    "rotary": ("/mnt/c/Users/third/probproj/ckpt_rotary_{}", "nov"),
    "alibi": ("/mnt/c/Users/third/probproj/ckpt_alibi_{}", "nov"),
    "learned_L_zero": ("/mnt/c/Users/third/probproj/ckpt_learned_L_zero_{}", "nov"),  # paper2's L_naked
    "learned_bias": ("/mnt/c/Users/third/probproj/ckpt_learned_bias_{}", "epl"),  # paper2's f_naked
    "learned_bias_alibi": ("/mnt/c/Users/third/probproj/ckpt_learned_bias_alibi_{}", "epl"),  # paper2's f_ALiBi
    "learned_bias_bucketed": ("/mnt/c/Users/third/probproj/ckpt_learned_bias_bucketed_{}", "epl"),  # paper2's f_bucketed
    "learned_bias_shared": ("/mnt/c/Users/third/probproj/ckpt_learned_bias_shared_{}", "epl"),  # paper2's f_shared
    "t5": ("/mnt/c/Users/third/probproj/ckpt_t5_{}", "epl"),
    "learned_L": ("/mnt/c/Users/third/probproj/ckpt_learned_L_{}", "nov"),  # paper2's L_RoPE
}
SEEDS = (146317, 234054, 256788)
TRAIN_DATA = "/workspace/repo/data/s2s_copy/cmc_tr20_ts40/train.jsonl"
N_PER_LENGTH = 5
CACHE = "/root/pe_cache"  # WSL's own disk, much faster than /mnt/c
OUT = "/mnt/c/Users/third/probproj/scores.pt"
CHUNK = 10  # prompts per chunk when combining

names = [(pe, seed) for pe in PES for seed in SEEDS]
tok = AutoTokenizer.from_pretrained(PES["none"][0].format(SEEDS[0]))  # all checkpoints share the repo's T5 tokenizer
encode = lambda text: tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]  # as KazModel._encode
# same 99 training words as kaz_first_try.py (<extra_id_57> dropped)
words = sorted({w for line in open(TRAIN_DATA) for w in json.loads(line)["src_seq"].split()} - set(tok.all_special_tokens))
examples = make_examples("copy", words, range(2, 41), N_PER_LENGTH)
encoded = [(encode(ex["prompt"]), torch.cat([encode(ex["target"]), torch.tensor([tok.eos_token_id])])) for ex in examples]
lengths = torch.tensor([ex["length"] for ex in examples])
offsets = np.cumsum([0] + [len(target) for _, target in encoded])  # prompt j's positions are rows offsets[j]:offsets[j+1]
VOCAB = len(tok)  # 32100, the models' vocab_size

os.makedirs(CACHE, exist_ok=True)
for pe, seed in names:
    path = f"{CACHE}/{pe}_{seed}"
    checkpoint, version = PES[pe]
    if os.path.exists(f"{path}_gold.pt") or version != sys.argv[1]:
        continue
    model = KazModel(checkpoint.format(seed)).model.cuda()
    rows = np.lib.format.open_memmap(f"{path}.npy", mode="w+", dtype=np.float16, shape=(offsets[-1], VOCAB))
    gold = []
    with torch.no_grad():
        for j, (prompt, target) in enumerate(encoded):
            ids = torch.cat([prompt, target]).unsqueeze(0).cuda()
            # the logits at position i predict token i + 1
            log_p = model(ids).logits[0, len(prompt) - 1 : -1].log_softmax(-1)
            rows[offsets[j] : offsets[j + 1]] = log_p.cpu().half().numpy()
            gold.append(log_p[torch.arange(len(target)), target.cuda()].sum().item())
    rows.flush()
    gold = torch.tensor(gold)
    print(f"{pe:<15}{seed}  mean log P(gold): train lengths {gold[lengths <= 20].mean():8.3f}   test lengths {gold[lengths > 20].mean():9.3f}")
    # every checkpoint copies its training lengths almost perfectly; a large loss here means it loaded wrong
    assert gold[lengths <= 20].mean() > -1, f"{pe} {seed} fails on training lengths: did it load correctly?"
    torch.save(gold, f"{path}_gold.pt")  # written last: marks this model's cache as complete
    del model, rows
    gc.collect()
    torch.cuda.empty_cache()

missing = [f"{pe}_{seed} ({PES[pe][1]})" for pe, seed in names if not os.path.exists(f"{CACHE}/{pe}_{seed}_gold.pt")]
if missing:
    sys.exit(f"not writing {OUT} yet; still to compute: {', '.join(missing)}")
caches = [np.load(f"{CACHE}/{pe}_{seed}.npy", mmap_mode="r") for pe, seed in names]
S = torch.empty(len(examples), len(names), len(names))
JS = torch.empty(len(examples), len(names), len(names))  # JS[j, u, r]: mean per-token JS in bits on prompt j, as divergence.teacher_forced_js
for a in range(0, len(examples), CHUNK):
    b = min(a + CHUNK, len(examples))
    L = torch.stack([torch.from_numpy(np.asarray(c[offsets[a] : offsets[b]])) for c in caches]).cuda().float()  # [model, rows, vocab]
    for j in range(a, b):
        Lj = L[:, offsets[j] - offsets[a] : offsets[j + 1] - offsets[a]]
        Pj = Lj.exp()
        S[j] = torch.einsum("utv,rtv->ur", Pj, Lj).cpu()
        for u in range(len(names)):  # one u at a time: all pairs at once doesn't fit in 8 GB
            log_m = torch.logaddexp(Lj[u], Lj) - math.log(2)  # [r, t, v]
            js = (Pj[u] * (Lj[u] - log_m)).sum(-1) + (Pj * (Lj - log_m)).sum(-1)  # [r, t]
            JS[j, u] = (js / 2 / math.log(2)).mean(-1).cpu()
gold = torch.stack([torch.load(f"{CACHE}/{pe}_{seed}_gold.pt") for pe, seed in names], 1)
torch.save({"names": names, "lengths": lengths, "S": S, "JS": JS, "gold": gold}, OUT)
print(f"saved {OUT}: {len(names)} models, {len(examples)} prompts")
