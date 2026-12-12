"""Worst rank of the correct token over each prompt's output positions, teacher-forced, for the Retrain 3 reverse
models (rank 1 everywhere = exact match). Saved as {"<pe>/<seed>": {length: [worst rank per prompt]}}. All prompts per length,
lengths 2-20 from validation, 21-40 from test.
Run on winlap: PYTHONPATH=/workspace/pyro_extra /workspace/env/bin/python r3_topk.py"""
import json, os, sys
KAZ_SRC = "/workspace/epl/src"
os.environ["KAZ_SRC"] = KAZ_SRC
sys.path.insert(0, KAZ_SRC)
sys.path.insert(0, "/mnt/c/Users/third/probproj")
import torch
from transformers import AutoTokenizer
import data  # noqa: F401
from common import Params
from data.data_instance_processor import DataInstanceProcessor
from kaz_model import KazModel

RUNS = "/workspace/run/experiments/s2s_reverse__mc_tr20_ts40__{}__r3/seed_{}"
PES = ["pe_none", "pe_rotary", "pe_alibi", "pe_abs_sin", "pe_t5"]
MODELS = {f"{pe}/{s}": RUNS.format(pe, s) for s in [256788, 146317] for pe in PES if os.path.exists(f"{RUNS.format(pe, s)}/DONE")}
config = json.load(open(f"{RUNS.format('pe_none', 256788)}/config.json"))["dataset"]
processor = DataInstanceProcessor.from_params(
    Params(config["instance_processor"]), source_seq_key=config["source_seq_key"], target_seq_key=config["target_seq_key"],
    dataset_name=config["name"], split_name=config["split"], input_output_sep_token=config["decoder_only_input_output_sep_token"])
sep = config["decoder_only_input_output_sep_token"]
root = f"/workspace/run/{config['data_root']}/{config['name']}/{config['split']}"
rows = [json.loads(l) for f in ["validation.jsonl", "test.jsonl"] for l in open(f"{root}/{f}")]
tok = AutoTokenizer.from_pretrained(f"{RUNS.format('pe_none', 256788)}/checkpoints")
enc = lambda t: tok(t, add_special_tokens=False, return_tensors="pt").input_ids[0]
prompts = {n: [processor(r) for r in rows if r["cat"] == n] for n in range(2, 41)}
prompts = {n: [(enc(e["source"] + sep), torch.cat([enc(e["target"]), torch.tensor([tok.eos_token_id])])) for e in ex] for n, ex in prompts.items()}
out = {}
for label, run in MODELS.items():
    model = KazModel(f"{run}/checkpoints").model.cuda().eval()
    out[label] = {}
    with torch.no_grad():
        for n, ex in prompts.items():
            worst = []
            for p, t in ex:
                logits = model(torch.cat([p, t]).unsqueeze(0).cuda()).logits[0, len(p) - 1 : -1]
                gold = logits[torch.arange(len(t)), t.cuda()]
                worst.append(((logits > gold[:, None]).sum(-1) + 1).max().item())  # worst rank of the correct token
            out[label][n] = worst
    print(label, {n: sorted(out[label][n])[25] for n in (20, 25, 30)}, flush=True)
    del model; torch.cuda.empty_cache()
json.dump(out, open("/mnt/c/Users/third/probproj/r3_rank.json", "w"))
