"""Teacher-forced JS between the Retrain 2 reverse checkpoints (seed 256788) on the held-out lengths 21-40.

Prompts are Retrain 2's own held-out reverse examples (50 per length, 1000 prompts), formatted by the repo's instance
processor exactly as in training. JS[u, r] = mean over prompts of the mean per-token JS in bits between u's and r's full
next-token distributions, as in kaz_scores.py. Each model's log-probs are cached on disk as float16.

Run on winlap (Ubuntu distro), from /mnt/c/Users/third/probproj:
    PYTHONPATH=/workspace/pyro_extra /workspace/env/bin/python r2_reverse_js.py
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

RUNS = "/workspace/run/experiments/s2s_reverse__r2_tr20_ts40__{}/seed_256788"
MODELS = {  # label -> run name
    "NoPE": "pe_none",
    "RoPE": "pe_rotary",
    "ALiBi": "pe_alibi",
    "T5": "pe_t5",
    "f_naked": "pe_learned_bias",
    "f_ALiBi": "pe_learned_bias_alibi",
    "f_bucketed": "pe_learned_bias_bucketed",
    "f_shared": "pe_learned_bias_shared",
    "f_naked (PE lr 100x)": "pe_learned_bias__pelr100",
    "f_ALiBi (PE lr 100x)": "pe_learned_bias_alibi__pelr100",
}
CACHE = "/root/pe_cache_r2_reverse"
OUT = "/mnt/c/Users/third/probproj/r2_reverse_js.npz"

config = json.load(open(f"{RUNS.format('pe_none')}/config.json"))["dataset"]
processor = DataInstanceProcessor.from_params(
    Params(config["instance_processor"]), source_seq_key=config["source_seq_key"],
    target_seq_key=config["target_seq_key"], dataset_name=config["name"], split_name=config["split"],
    input_output_sep_token=config["decoder_only_input_output_sep_token"])
sep = config["decoder_only_input_output_sep_token"]
heldout = f"/workspace/run/{config['data_root']}/{config['name']}/{config['split']}/{config['validation_filename']}"
examples = [processor(raw) for raw in map(json.loads, open(heldout)) if raw["cat"] > 20]

tok = AutoTokenizer.from_pretrained(f"{RUNS.format('pe_none')}/checkpoints")
encode = lambda text: tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]  # as KazModel._encode
encoded = [(encode(ex["source"] + sep), torch.cat([encode(ex["target"]), torch.tensor([tok.eos_token_id])])) for ex in examples]
offsets = np.cumsum([0] + [len(target) for _, target in encoded])  # prompt j's positions are rows offsets[j]:offsets[j+1]
VOCAB = len(tok)

os.makedirs(CACHE, exist_ok=True)
for label, run in MODELS.items():
    path = f"{CACHE}/{run}"
    if os.path.exists(f"{path}_gold.npy"):
        continue
    model = KazModel(f"{RUNS.format(run)}/checkpoints").model.cuda()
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

caches = [np.load(f"{CACHE}/{run}.npy", mmap_mode="r") for run in MODELS.values()]
JS = torch.zeros(len(MODELS), len(MODELS))
for j in range(len(examples)):
    L = torch.stack([torch.from_numpy(np.asarray(c[offsets[j] : offsets[j + 1]])) for c in caches]).cuda().float()  # [model, t, vocab]
    P = L.exp()
    for u in range(len(MODELS)):
        log_m = torch.logaddexp(L[u], L) - math.log(2)
        js = (P[u] * (L[u] - log_m)).sum(-1) + (P * (L - log_m)).sum(-1)  # [r, t]
        JS[u] += (js / 2 / math.log(2)).mean(-1).cpu()
JS /= len(examples)
gold = np.stack([np.load(f"{CACHE}/{run}_gold.npy") for run in MODELS.values()])
np.savez(OUT, labels=list(MODELS), JS=JS.numpy(), gold=gold)
print(f"saved {OUT}: {len(MODELS)} models, {len(examples)} prompts")
