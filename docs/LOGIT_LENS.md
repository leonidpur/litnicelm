# Logit lens (offline, Python)

Step 2 of the interpretability track ([HOOKS.md](HOOKS.md) is step 1). The lens applies the model's own
output head (final LayerNorm `ln_f`, then `lm_head`) to the residual stream
captured after every block, showing what the model "would predict" at each
depth. The engine records; Python computes. Nothing in training or in the
C++ inference path changes.

## 1. Run it

```
# 1. capture (fp32 for exact results; HOOKS.md section 4)
litnicelm infer_batch --config C --prompts_file P --out gen.txt --max_new 1 \
    --hooks build/liblitnice_hooks_interp.so --hooks_config lens.yaml
#    lens.yaml:  out: /path/run   layers: "all"   positions: "all"   (or "-1")

# 2. export the same checkpoint (config.json records its sha256)
litnicelm export --config C --out /path/export

# 3. the lens (.venv: numpy, safetensors)
cd tools && ../.venv/bin/python3 -m interp.logit_lens \
    --run /path/run --export /path/export [--top_k 5] [--out lens.json] [--max_columns 12]
```

## 2. What it checks, in order

1. **Same checkpoint.** The export's `config.json` `litnicelm_source.checkpoint_sha256`
   (written by `litnicelm export`) must equal the hook run's
   `provenance.checkpoint.sha256`. An export without it, or of another
   checkpoint, is refused; `--allow_mismatch` goes on and prints
   `MISMATCH ALLOWED: ...`.
2. **Shapes.** `d_model`, `vocab_size`, `n_layers` agree.
3. **Self-check.** At point `n_layers`, each prompt's last position, the
   lens logits match the engine's `top_k` logits from `hook_run.json`:
   max |diff| ≤ 1e-4 × max|logit| for fp32 captures, 2e-2 for bf16_mixed, and
   the same top-1 (or a tie within that tolerance). It fails loudly when the
   capture lacks point `n_layers` or the last position.
4. **bf16_mixed captures** are accepted with the looser check and the line
   `bf16 capture: lens exact only to ~1e-3, recapture in fp32 for exact results`.

## 3. Output

The table (stdout): for each prompt, rows are points, columns are positions
(`position:input token`, the last `--max_columns`), cells are the top-1 token
and its probability.

`lens.json` (`--out`), format `litnicelm-logit-lens-v1`: `run`, `export`,
`checkpoint_sha256`, `precision`, `points`, `notes`, `self_check`
(`prompts`, `point`, `max_rel_logit_diff`, `tolerance_rel`, `top1_agree`),
and `prompts[i].positions[j]`: `position`, `input_token`, `final_top1`, and
per point: `top` (`[{id, token, prob}]`), `final_top1_rank` and
`final_top1_prob` (the final point's top-1 token at this depth) and
`kl_final` (KL(final ‖ this point), nats).

## 4. The head

`logits = ((x − mean) / sqrt(var + eps) · ln_f.weight + ln_f.bias) · lm_headᵀ`,
with the biased variance, `eps = layer_norm_epsilon` (1e-5), no `lm_head`
bias and untied weights, as the engine computes it; in float64.

## 5. Files and tests

| File | What |
|---|---|
| `tools/interp/hook_run.py` | reader for `litnicelm-hook-run-v2` (memory-mapped rows); reusable by steps 3 and 4 |
| `tools/interp/head.py` | `OutputHead.from_export`, the head in float64 |
| `tools/interp/logit_lens.py` | the CLI: checks, lens, table, `lens.json` |
| `tools/interp/tests/` | unit tests on hand-made runs and exports |
| `tests/logit_lens_e2e.sh` | end to end |

- **`logit_lens_py_unit`**: the reader (ragged rows, v1 and bad formats,
  truncated data, bad row offsets), the head against an independent formula
  and a hand-computed LayerNorm, the lens (ragged `all`, KL 0 and rank 0 at
  the final point, sha mismatch and missing source refused,
  `--allow_mismatch`, a wrong head failing the self-check, a missing last
  point, the bf16 line).
- **`logit_lens_e2e_cpu`, `logit_lens_e2e_cublas_plugin`** (fp32): two tiny
  models trained and exported; capture `positions: all` over prompts of 1, 3
  and 9 tokens; self-check passes; `lens.json` has 1, 3, 9 rows × 3 points;
  the other model's export is refused; with `--allow_mismatch` it is reported
  and fails the self-check; a capture of position 0 only fails the self-check.
- Registered when `.venv/bin/python3` imports numpy and safetensors at
  configure time; otherwise a single `logit_lens` test reports SKIPPED.
