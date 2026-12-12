#!/bin/bash
# Retrain 3, remaining seeds: the same five PEs as r3.sh on seeds 146317 and 234054 (the seeds of the original copy
# models), one whole PE set per seed. Waits for r3.sh (seed 256788) to exit first. Started by the scheduled task
# kazr3s, whose wsl.exe keeps WSL up. Rerunning skips DONE runs.
cd /workspace
while pgrep -f r3.sh >/dev/null || pgrep -f src/main.py >/dev/null; do sleep 60; done
export CONFIGS=configs/t5_dec_base.jsonnet,configs/models/PE.jsonnet,configs/data/s2s_reverse.jsonnet,configs/sweep.jsonnet,configs/hp_base.jsonnet,configs/final.jsonnet,configs/r3.jsonnet
for seed in 146317 234054; do
  for pe in pe_none pe_rotary pe_alibi pe_abs_sin pe_t5; do
    [ -f run/experiments/s2s_reverse__mc_tr20_ts40__${pe}__r3/seed_${seed}/DONE ] ||
      TAG=__r3 DS=s2s_reverse SPLIT=mc_tr20_ts40 RUNS=$pe:$seed bash pod_run.sh train
  done
done
