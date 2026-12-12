"""How close is T5's learned relative attention bias to NoPE (no bias at all)? Zero the bias table of each Retrain 3 T5
checkpoint, which makes it a NoPE model with T5's other weights, and measure how much its teacher-forced outputs change
on r3_reverse_js.py's 1000 OOD prompts: mean per-token JS (bits) against the unablated model's cached log-probs, and
greedy exact match before and after. Also reports the bias's spread over the buckets the prompts reach (a constant
bias is NoPE, since softmax ignores shifts).

Run on winlap (Ubuntu distro), from /mnt/c/Users/third/probproj, after r3_reverse_js.py:
    PYTHONPATH=/workspace/pyro_extra /workspace/env/bin/python r3_t5_zero_bias.py
"""
import json
import math
import sys

sys.path.insert(0, "/workspace/epl/src")
import numpy as np
import torch
from transformers import AutoTokenizer

import data  # noqa: F401  the repo needs this imported first to avoid a circular import
from common import Params
from data.data_instance_processor import DataInstanceProcessor
from kaz_model import KazModel

RUNS = "/workspace/run/experiments/s2s_reverse__mc_tr20_ts40__{}__r3/seed_{}"
CACHE = "/root/pe_cache_r3_reverse"
KEY = "decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"

config = json.load(open(f"{RUNS.format('pe_none', 256788)}/config.json"))["dataset"]
processor = DataInstanceProcessor.from_params(
    Params(config["instance_processor"]), source_seq_key=config["source_seq_key"],
    target_seq_key=config["target_seq_key"], dataset_name=config["name"], split_name=config["split"],
    input_output_sep_token=config["decoder_only_input_output_sep_token"])
sep = config["decoder_only_input_output_sep_token"]
test = [json.loads(line) for line in open(f"/workspace/run/{config['data_root']}/{config['name']}/{config['split']}/{config['test_filename']}")]
examples = [processor(raw) for length in range(21, 41) for raw in [r for r in test if r["cat"] == length][:50]]  # as r3_reverse_js.py
tok = AutoTokenizer.from_pretrained(f"{RUNS.format('pe_none', 256788)}/checkpoints")
encode = lambda text: tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
encoded = [(encode(ex["source"] + sep), torch.cat([encode(ex["target"]), torch.tensor([tok.eos_token_id])])) for ex in examples]
offsets = np.cumsum([0] + [len(target) for _, target in encoded])

for seed in (256788, 146317):
    model = KazModel(f"{RUNS.format('pe_t5', seed)}/checkpoints").model.cuda().eval()
    attention = model.decoder.block[0].layer[0].SelfAttention
    longest = max(len(p) + len(t) for p, t in encoded)
    reached = attention._relative_position_bucket(-torch.arange(longest), bidirectional=False,
                                                  num_buckets=attention.relative_attention_num_buckets).unique()
    table = attention.relative_attention_bias.weight.detach()[reached]  # [bucket reached, head]
    spread = (table - table.mean(0)).abs().max().item()
    with torch.no_grad():
        attention.relative_attention_bias.weight.zero_()
    cached = np.load(f"{CACHE}/RPE_(T5)_{seed}.npy", mmap_mode="r")
    js_by_length, exact_before, exact_after = np.zeros(20), [], []
    with torch.no_grad():
        for j, (prompt, target) in enumerate(encoded):
            L = model(torch.cat([prompt, target]).unsqueeze(0).cuda()).logits[0, len(prompt) - 1 : -1].log_softmax(-1).float()
            Lu = torch.from_numpy(np.asarray(cached[offsets[j] : offsets[j + 1]])).cuda().float()
            log_m = torch.logaddexp(Lu, L) - math.log(2)
            js = ((Lu.exp() * (Lu - log_m)).sum(-1) + (L.exp() * (L - log_m)).sum(-1)) / 2 / math.log(2)
            js_by_length[j // 50] += js.mean().item() / 50
            exact_before.append(bool((Lu.argmax(-1).cpu() == target).all()))
            exact_after.append(bool((L.argmax(-1).cpu() == target).all()))
    print(f"T5 seed {seed}: buckets reached {reached.tolist()}, max |bias - head mean| {spread:.3f}")
    print(f"  JS(T5, T5 with zero bias) = {js_by_length.mean():.4f} bits; by length: {np.round(js_by_length, 3).tolist()}")
    print(f"  exact match by length, before -> after: " + " ".join(
        f"{21 + k}:{np.mean(exact_before[50 * k:50 * k + 50]):.2f}->{np.mean(exact_after[50 * k:50 * k + 50]):.2f}" for k in range(8)))
