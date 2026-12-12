#!/bin/bash
# Retrain 3 on winlap: reverse, original split mc_tr20_ts40 (trained on lengths 2-20 only), seed 256788, one PE at a
# time: NoPE, RoPE, ALiBi, APE (sinusoidal), RPE (T5). Runs go to experiments/s2s_reverse__mc_tr20_ts40__<pe>__r3.
# Started by the scheduled task kazr3, whose wsl.exe keeps WSL up. Rerunning skips DONE runs.
cd /workspace
while pgrep -f src/main.py >/dev/null; do sleep 60; done  # a run left by another runner finishes first
export CONFIGS=configs/t5_dec_base.jsonnet,configs/models/PE.jsonnet,configs/data/s2s_reverse.jsonnet,configs/sweep.jsonnet,configs/hp_base.jsonnet,configs/final.jsonnet,configs/r3.jsonnet
for pe in pe_none pe_rotary pe_alibi pe_abs_sin pe_t5; do
  [ -f run/experiments/s2s_reverse__mc_tr20_ts40__${pe}__r3/seed_256788/DONE ] ||
    TAG=__r3 DS=s2s_reverse SPLIT=mc_tr20_ts40 RUNS=$pe:256788 bash pod_run.sh train
done
