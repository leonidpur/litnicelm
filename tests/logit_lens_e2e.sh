#!/bin/bash
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

# The offline logit lens end to end (docs/LOGIT_LENS.md), FP32: trains a tiny
# 2-layer character model, exports it, captures every position of ragged
# prompts (1, 3 and 9 tokens) with the interp hooks plugin, and runs
# tools/interp/logit_lens.py on it:
#   the self-check passes (the export's head gives the engine's logits);
#   lens.json has one entry per prompt token and per point;
#   an export of another checkpoint is refused (sha256), and accepted with
#   --allow_mismatch;
#   a capture without the last position fails the self-check loudly.
# Skipped (exit 77) when <python> cannot import numpy and safetensors.
#
# Usage: logit_lens_e2e.sh <litnicelm> <backend plugin .so> <interp .so>
#                          <python> <tools dir> <tmp dir>
set -u
BIN=$1
PLUGIN=$2
INTERP=$3
PY=$4
TOOLS=$5
TMP=$6
if ! "$PY" -c "import numpy, safetensors.numpy" 2> /dev/null; then
  echo "SKIPPED: $PY cannot import numpy and safetensors"
  exit 77
fi
rm -rf "$TMP"
mkdir -p "$TMP"
failures=0
pass() { echo "[PASS] $1"; }
fail() {
  echo "[FAIL] $1"
  shift
  for f in "$@"; do echo "       see $f"; done
  failures=$((failures + 1))
}
lens() { (cd "$TOOLS" && "$PY" -m interp.logit_lens "$@"); }

for i in $(seq 1 60); do
  echo "the quick brown fox $((i % 7)) jumps over the lazy dog $((i % 5))."
done > "$TMP/corpus.txt"
printf 'q\nthe\nthe quick\n' > "$TMP/prompts.txt"

# config <name> <checkpoint stem>
config() {
  cat > "$TMP/$1.yaml" <<YAML
conf:
  version: "1"
transformer_layers: 0
parameter_bytes: 0
optimizer_bytes: 0
arena_alignment: 64
max_steps: 1
precision: fp32
backend:
  library: "$PLUGIN"
tokenizer:
  type: "only_seen_chars"
  target_vocab_size: 128
  training_corpus: "$TMP/corpus.txt"
  inter_file_boundary: ""
  artifacts_dir: "$TMP/tokenizer"
  bpe_vocab_file: ""
  bpe_merges_file: ""
  bpe_validation_num_threads: 1
  bpe_validation_sample_rate: 1
  run_validation: true
tokenization:
  input_corpus: "$TMP/corpus.txt"
  output_binary: "$TMP/corpus.bin"
  chunk_size_mb: 1
memory:
  alignment_bytes: 64
model:
  n_layers: 2
  n_heads: 2
  d_model: 16
  d_ff: 32
  max_seq_len: 16
model_algo:
  attention: "unfused"
  position_encoding: "rope"
training:
  learning_rate: 0.01
  beta1: 0.9
  beta2: 0.999
  eps: 0.00000001
  weight_decay: 0.0
  num_epochs_train: $3
  num_epochs_dry_run: 1
  save_interval_epochs: 1
  grad_clip: 1.0
  train_seq_len: 16
  window_stride: 16
  batch_size: 4
  target_loss: 0.0
  min_delta: 0.0
  patience_epochs: 0
  min_epochs: 0
  stop_on_nonfinite_loss: true
paths:
  journal_file: "$TMP/$1_journal.txt"
checkpoint:
  latest: "$TMP/$2_latest.ckpt"
  best: "$TMP/$2_best.ckpt"
inference:
  prompt: "the "
  max_new: 1
  temp: 0.0
  top_k: 0
  top_p: 1.0
  seed: 1
logging:
  show_bpe: false
  show_train: true
  show_inference: true
  report_every_n_steps: 100000
  epoch_report_every: 1
reporting:
  verbose_epoch_index: [0, 0]
  verbose_init: false
YAML
}

# Two models: "a" (captured) and "b" (one more epoch: another checkpoint).
config a a 2
config b b 3
if ! "$BIN" tokenizer_training --config "$TMP/a.yaml" > "$TMP/tok.out" 2>&1 ||
   ! "$BIN" encode --config "$TMP/a.yaml" > "$TMP/encode.out" 2>&1; then
  fail "tokenizer training and encoding" "$TMP/tok.out" "$TMP/encode.out"
  exit 1
fi
for m in a b; do
  if ! "$BIN" train fresh_new --config "$TMP/$m.yaml" > "$TMP/train_$m.out" 2>&1 ||
     ! "$BIN" export --config "$TMP/$m.yaml" --out "$TMP/export_$m" > "$TMP/export_$m.out" 2>&1; then
    fail "model $m: train and export" "$TMP/train_$m.out" "$TMP/export_$m.out"
    exit 1
  fi
done
pass "trained and exported two models"

# capture <name> <positions>
capture() {
  printf 'out: "%s"\nlayers: "all"\npositions: "%s"\nlogits_top_k: 5\n' \
    "$TMP/$1" "$2" > "$TMP/$1.hooks.yaml"
  "$BIN" infer_batch --config "$TMP/a.yaml" --prompts_file "$TMP/prompts.txt" \
    --out "$TMP/$1.gen" --max_new 1 --hooks "$INTERP" \
    --hooks_config "$TMP/$1.hooks.yaml" > "$TMP/$1.out" 2>&1
}

if ! capture run all; then
  fail "capture positions all" "$TMP/run.out"
  exit 1
fi
if lens --run "$TMP/run" --export "$TMP/export_a" --out "$TMP/lens.json" > "$TMP/lens.out" 2>&1 &&
   grep -q "^self-check ok: 3 prompts" "$TMP/lens.out"; then
  pass "lens self-check: $(grep '^self-check' "$TMP/lens.out")"
else
  fail "lens on the captured checkpoint" "$TMP/lens.out"
fi
if "$PY" - "$TMP/lens.json" > "$TMP/lens.check" 2>&1 <<'PYEOF'
import json, sys
lens = json.load(open(sys.argv[1]))
got = [(p["n_tokens"], len(p["positions"]), [len(c["points"]) for c in p["positions"]])
       for p in lens["prompts"]]
want = [(1, 1, [3]), (3, 3, [3] * 3), (9, 9, [3] * 9)]
if got != want:
    sys.exit(f"rows {got}, expected {want}")
for p in lens["prompts"]:
    for c in p["positions"]:
        last = c["points"][-1]
        if last["final_top1_rank"] != 0 or abs(last["kl_final"]) > 1e-9:
            sys.exit(f"prompt {p['index']} pos {c['position']}: final point not its own top-1")
print("ok")
PYEOF
then
  pass "lens.json: rows per prompt 1, 3, 9 tokens x 3 points"
else
  fail "lens.json layout" "$TMP/lens.check"
fi

if lens --run "$TMP/run" --export "$TMP/export_b" > "$TMP/mismatch.out" 2>&1; then
  fail "export of another checkpoint refused (exit 0)" "$TMP/mismatch.out"
elif grep -q "!= captured checkpoint sha256" "$TMP/mismatch.out"; then
  pass "export of another checkpoint refused"
else
  fail "export of another checkpoint refused (message)" "$TMP/mismatch.out"
fi
# With --allow_mismatch the sha check is skipped and reported; the other
# model's head then fails the self-check, as it should.
lens --run "$TMP/run" --export "$TMP/export_b" --allow_mismatch > "$TMP/allowed.out" 2>&1
if grep -q "^MISMATCH ALLOWED" "$TMP/allowed.out" &&
   grep -q "does not reproduce the engine's head" "$TMP/allowed.out"; then
  pass "--allow_mismatch reported; the other model's head fails the self-check"
else
  fail "--allow_mismatch" "$TMP/allowed.out"
fi

if ! capture first 0; then
  fail "capture positions 0" "$TMP/first.out"
elif lens --run "$TMP/first" --export "$TMP/export_a" > "$TMP/first.lens" 2>&1; then
  fail "self-check without the last position (exit 0)" "$TMP/first.lens"
elif grep -q "did not capture its last position" "$TMP/first.lens"; then
  pass "self-check refuses a capture without the last position"
else
  fail "self-check without the last position (message)" "$TMP/first.lens"
fi

if [ "$failures" -ne 0 ]; then
  echo "logit_lens_e2e: $failures failure(s)"
  exit 1
fi
echo "logit_lens_e2e: all checks passed"
