# Identifying Positional Encodings from Output Distributions

CS 4973 (Programming with Probabilities, Fall 2026) final project. Can you tell which positional encoding (PE) a
transformer uses from its next-token probability distributions alone? Ten small transformers that differ only in
their PE (NoPE, RoPE, ALiBi, sinusoidal APE, T5 relative bias; 2 seeds each) are trained on the reverse task with the
code of [Kazemnejad et al. 2023](https://github.com/McGill-NLP/length-generalization), then compared by teacher-forced
Jensen–Shannon divergence on inputs longer than any seen in training. The full write-up is the project report
(Section 4 describes this code in detail).

## Main files

| File | What it does |
|---|---|
| `pyro_models.py` | `PyroModel`: a language model whose next token is a `pyro.distributions.Categorical`, with `branch` and `get_prob_out_given_in` |
| `kaz_model.py` | `KazModel`: loads a Kazemnejad et al. checkpoint as a `PyroModel` (fails loudly on mismatched weights) |
| `divergence.py` | `teacher_forced_js` between two `PyroModel`s |
| `r3_reverse_js.py` | The main experiment: caches every model's distributions on 1,000 test prompts (lengths 21–40) and writes the JS between every pair of models to `r3_reverse_js.npz` |
| `winlap/r3.jsonnet` | The one training config added to the Kazemnejad et al. code (10k steps, batch 32 × 2) |

Every other file is from an earlier stage of the project or is a one-off/plotting script. They are listed in the
report's "Prior, one-off and deprecated files" table.

## Reproducing the test results

1. **Train the models** following the instructions in the
   [Kazemnejad et al. repository](https://github.com/McGill-NLP/length-generalization), on the reverse split
   `mc_tr20_ts40`, with `winlap/r3.jsonnet` added to its configs. PEs `pe_none`, `pe_rotary`, `pe_alibi`,
   `pe_abs_sin`, `pe_t5`; seeds 256788 and 146317.
2. **Install** the packages in `requirements.txt` into the Kazemnejad et al. environment. Needs an NVIDIA GPU and
   about 25 GB of free disk for the caches.
3. **Set the paths** at the top of `r3_reverse_js.py` to your machine (`KAZ_SRC`, `RUNS`, `CACHE`, `OUT`).
4. **Run** from this folder (about 20 minutes on an RTX 4070):

   ```
   PYTHONPATH=/path/to/extra/packages /path/to/env/bin/python r3_reverse_js.py
   ```

   This writes `r3_reverse_js.npz` (`JS`, `JS_by_length`, `JS_by_position`, `first_error`, `gold`).

### Comparing your own two models

Replace line 34 of `r3_reverse_js.py` with your two training run folders (each must contain the `checkpoints/` folder
the Kazemnejad et al. code writes):

```python
MODELS = {"model 1": "/path/to/run1", "model 2": "/path/to/run2"}
```

and point lines 39 and 48 (the data config and tokenizer) at one of the two runs.

## Checking the report's claims

| Claim | Run |
|---|---|
| Models train properly and fail at different lengths | `r3_accuracy_plot.py` (Figure 1, from `r3_accuracy.json`) |
| JS table, 0.5-bit test and pairwise test | `r3_reverse_js.py`, then `r3_reverse_js_plot.py` (Figures 2 and 3) |
| JS reflects how models fail, not only when | `r3_reverse_js_position_plot.py` (Figures 4 and 5) |
| T5 is effectively NoPE | `r3_t5_zero_bias.py`, after `r3_reverse_js.py` |

The plot scripts run anywhere: `uv run --with matplotlib --with numpy python <script>`. Figures go to `figures/`.
