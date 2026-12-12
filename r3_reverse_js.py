"""Teacher-forced JS between the Retrain 3 reverse checkpoints (seed 256788, trained on lengths 2-20) on the OOD test
lengths 21-40.

Prompts are the first 50 test examples per length (1000 prompts), formatted by the repo's instance
processor exactly as in training. JS[u, r] = mean over prompts of the mean per-token JS in bits between u's and r's full
next-token distributions, as in kaz_scores.py. Each model's log-probs are cached on disk as float16.
Only finished (DONE) runs are included, so rerunning as Retrain 3 progresses adds the new models.

Run on winlap (Ubuntu distro), from /mnt/c/Users/third/probproj:
    PYTHONPATH=/workspace/pyro_extra /workspace/env/bin/python r3_reverse_js.py
"""
import gc
import json
import math
import os
import sys

KAZ_SRC = "/workspace/epl/src"  # the code Retrain 2 trained with
os.environ["KAZ_SRC"] = KAZ_SRC
sys.path.insert(0, KAZ_SRC)

import numpy as np
import torch
from transformers import AutoTokenizer

import data  # noqa: F401  the repo needs this imported first to avoid a circular import
from common import Params
from data.data_instance_processor import DataInstanceProcessor
from kaz_model import KazModel

RUNS = "/workspace/run/experiments/s2s_reverse__mc_tr20_ts40__{}__r3/seed_{}"
PES = {"NoPE": "pe_none", "RoPE": "pe_rotary", "ALiBi": "pe_alibi", "APE (sin)": "pe_abs_sin", "RPE (T5)": "pe_t5"}  # label -> run
SEEDS = [256788, 146317]  # 234054 dropped: only NoPE finished before winlap's disk filled
MODELS = {f"{label} {seed}": RUNS.format(run, seed) for seed in SEEDS for label, run in PES.items()
          if os.path.exists(f"{RUNS.format(run, seed)}/DONE")}  # "<PE> <seed>" -> run dir
CACHE = "/root/pe_cache_r3_reverse"
OUT = "/mnt/c/Users/third/probproj/r3_reverse_js.npz"

config = json.load(open(f"{RUNS.format('pe_none', 256788)}/config.json"))["dataset"]
processor = DataInstanceProcessor.from_params(
    Params(config["instance_processor"]), source_seq_key=config["source_seq_key"],
    target_seq_key=config["target_seq_key"], dataset_name=config["name"], split_name=config["split"],
    input_output_sep_token=config["decoder_only_input_output_sep_token"])
sep = config["decoder_only_input_output_sep_token"]
test = [json.loads(line) for line in open(f"/workspace/run/{config['data_root']}/{config['name']}/{config['split']}/{config['test_filename']}")]
examples = [processor(raw) for length in range(21, 41) for raw in [r for r in test if r["cat"] == length][:50]]

tok = AutoTokenizer.from_pretrained(f"{RUNS.format('pe_none', 256788)}/checkpoints")
encode = lambda text: tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]  # as KazModel._encode
encoded = [(encode(ex["source"] + sep), torch.cat([encode(ex["target"]), torch.tensor([tok.eos_token_id])])) for ex in examples]
offsets = np.cumsum([0] + [len(target) for _, target in encoded])  # prompt j's positions are rows offsets[j]:offsets[j+1]
VOCAB = len(tok)

os.makedirs(CACHE, exist_ok=True)
for label, run in MODELS.items():
    path = f"{CACHE}/{label.replace(' ', '_')}"
    if os.path.exists(f"{path}_gold.npy"):
        continue
    model = KazModel(f"{run}/checkpoints").model.cuda()
    rows = np.lib.format.open_memmap(f"{path}.npy", mode="w+", dtype=np.float16, shape=(offsets[-1], VOCAB))
    gold = []
    with torch.no_grad():
        for j, (prompt, target) in enumerate(encoded):
            ids = torch.cat([prompt, target]).unsqueeze(0).cuda()
            log_p = model(ids).logits[0, len(prompt) - 1 : -1].log_softmax(-1)  # logits at position i predict token i + 1
            rows[offsets[j] : offsets[j + 1]] = log_p.cpu().half().numpy()
            gold.append(log_p[torch.arange(len(target)), target.cuda()].sum().item())
    rows.flush()
    # a wrongly loaded model or prompt format shows up as a large loss on the correct answer
    print(f"{label:<22} mean log P(correct answer): {np.mean(gold):8.3f}")
    np.save(f"{path}_gold.npy", np.array(gold))  # written last: marks this model's cache as complete
    del model, rows
    gc.collect()
    torch.cuda.empty_cache()

caches = [np.load(f"{CACHE}/{label.replace(' ', '_')}.npy", mmap_mode="r") for label in MODELS]
JS = torch.zeros(20, len(MODELS), len(MODELS))  # [length 21..40, u, r], prompts come in blocks of 50 per length
T = max(len(target) for _, target in encoded)
JS_pos = torch.zeros(20, len(MODELS), len(MODELS), T)  # summed JS at each output token position, per length
counts = torch.zeros(20, T)  # prompts reaching each position (targets of one length vary in token count)
first_error = np.zeros((len(MODELS), len(examples)), dtype=int)  # 0-based position of each model's first wrong argmax, len(target) if none
for j in range(len(examples)):
    L = torch.stack([torch.from_numpy(np.asarray(c[offsets[j] : offsets[j + 1]])) for c in caches]).cuda().float()  # [model, t, vocab]
    P = L.exp()
    wrong = (L.argmax(-1) != encoded[j][1].cuda()).cpu().numpy()  # [model, t]; before the first error teacher forcing = generation
    first_error[:, j] = np.where(wrong.any(1), wrong.argmax(1), wrong.shape[1])
    for u in range(len(MODELS)):
        log_m = torch.logaddexp(L[u], L) - math.log(2)
        js = (P[u] * (L[u] - log_m)).sum(-1) + (P * (L - log_m)).sum(-1)  # [r, t]
        js = (js / 2 / math.log(2)).cpu()
        JS[j // 50, u] += js.mean(-1)
        JS_pos[j // 50, u, :, : js.shape[1]] += js
    counts[j // 50, : L.shape[1]] += 1
JS /= 50
gold = np.stack([np.load(f"{CACHE}/{label.replace(' ', '_')}_gold.npy") for label in MODELS])
np.savez(OUT, labels=list(MODELS), JS=JS.mean(0).numpy(), JS_by_length=JS.numpy(),
         JS_by_position=(JS_pos / counts[:, None, None].clamp(min=1)).numpy(), position_counts=counts.numpy(), first_error=first_error, gold=gold)
print(f"saved {OUT}: {len(MODELS)} models, {len(examples)} prompts")
