#!/bin/bash
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

# infer_batch end to end: one model load, many prompts.
#
# A tiny character model memorizes a fixed text that contains newlines and a
# backslash, and in which every 8-character window is unique (checked), so
# each next character is determined by the 8 before it (as in
# train_infer_e2e.sh). Then:
#   - infer_batch over prompts cut from the text (some contain newlines and
#     the backslash, written escaped) gives, for each, exactly the text's
#     MAX_NEW-character continuation;
#   - the same command twice gives byte-identical output;
#   - the first continuation equals what `infer` generates for that prompt;
#   - with --stop "\n" each continuation is the expected one cut just
#     before its first newline (and the log counts the stopped prompts);
#   - missing --out, or a --prompt, is refused.
#
# Usage: infer_batch_e2e.sh <litnicelm> <backend plugin .so> <tmp dir>
# (the CUDA plugin when built, else the CPU one).
set -u
BIN=$1
PLUGIN=$2
TMP=$3
EPOCHS=10
MAX_NEW=40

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

# The text, prompts and expected continuations (escaped, one per line).
python3 - "$TMP" "$MAX_NEW" <<'EOF' || exit 1
import sys
tmp, max_new = sys.argv[1], int(sys.argv[2])
text = ("a quick brown fox jumps over seven lazy dogs\nwhile twelve wizards box "
        "nimbly near the old mill. pale moonlight drifts\nacross frozen valleys "
        "and quiet harbors wake slowly beneath grey skies. hungry gulls \\ circle "
        "fishing boats returning\nat dawn with silver catch. ")
w = 8
cyc = text + text
seen = {}
for i in range(len(text)):
    g = cyc[i:i + w]
    if g in seen:
        sys.exit(f"repeated {w}-character window {g!r} at {seen[g]} and {i}")
    seen[g] = i
esc = lambda s: s.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")
open(f"{tmp}/corpus.txt", "w").write(text * 64)
prompts, expected, stopped = [], [], []
for start in ("quiet harbor", "drifts\nacross", "gulls \\ cir", "lazy dogs\nwh", "returning\nat"):
    at = text.index(start) + len(start)
    prompts.append(start)
    cont = cyc[at:at + max_new]
    expected.append(cont)
    stopped.append(cont.split("\n")[0])
for name, rows in (("prompts", prompts), ("expected", expected), ("expected_stop", stopped)):
    open(f"{tmp}/{name}.txt", "w").write("".join(esc(r) + "\n" for r in rows))
open(f"{tmp}/n_stopped.txt", "w").write(str(sum("\n" in e for e in expected)))
EOF
pass "every 8-character window of the text is unique (cyclically)"

# config <name> <warmup>
config() {
  cat > "$TMP/$1.yaml" <<EOF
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
  n_layers: 1
  n_heads: 2
  d_model: 32
  d_ff: 64
  max_seq_len: 16
model_algo:
  attention: "unfused"
  position_encoding: "rope"
training:
  learning_rate: 0.005
  lr_schedule: "cosine"
  min_lr_ratio: 0.02
  warmup_steps: $2
  beta1: 0.9
  beta2: 0.999
  eps: 0.00000001
  weight_decay: 0.0
  incremental: false
  dry_run: false
  num_epochs_train: $EPOCHS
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
  validation_fraction: 0.1
  validation_chunk_tokens: 256
  validation_every_epochs: 1
paths:
  model_file_latest: "$TMP/$1_latest.ckpt"
  model_file_best: "$TMP/$1_best.ckpt"
  journal_file: "$TMP/$1_journal.txt"
inference:
  prompt: "quiet harbor"
  max_new: $MAX_NEW
  temp: 0.0
  top_k: 0
  top_p: 1.0
  seed: 12345
logging:
  show_bpe: false
  show_train: true
  show_inference: true
  report_every_n_steps: 100000
  epoch_report_every: 1
reporting:
  verbose_epoch_index: [0, 0]
  verbose_init: false
EOF
}

config probe 0
if ! "$BIN" tokenizer_training --config "$TMP/probe.yaml" > "$TMP/tok.out" 2>&1 ||
   ! "$BIN" encode --config "$TMP/probe.yaml" > "$TMP/encode.out" 2>&1; then
  fail "tokenizer training and encoding" "$TMP/tok.out" "$TMP/encode.out"
  exit 1
fi
"$BIN" train --config "$TMP/probe.yaml" --incremental=false --epochs 1 > "$TMP/probe.out" 2>&1
STEPS=$(sed -nE 's/.*Saved latest: .*\(epoch [0-9]+, step ([0-9]+),.*/\1/p' "$TMP/probe.out" | tail -1)
if [ -z "$STEPS" ]; then
  fail "steps per epoch not found" "$TMP/probe.out"
  exit 1
fi
# One epoch of warmup, then the cosine decay.
config model "$STEPS"
if ! "$BIN" train --config "$TMP/model.yaml" --incremental=false > "$TMP/train.out" 2>&1; then
  fail "training" "$TMP/train.out"
  exit 1
fi
pass "trained ($EPOCHS epochs, $STEPS steps each)"

run_batch() {  # <out file> <log> [extra flags...]
  local out=$1 log=$2
  shift 2
  "$BIN" infer_batch --config "$TMP/model.yaml" --prompts_file "$TMP/prompts.txt" \
    --out "$out" "$@" > "$log" 2>&1
}

if ! run_batch "$TMP/batch_a.txt" "$TMP/batch_a.out" ||
   ! run_batch "$TMP/batch_b.txt" "$TMP/batch_b.out"; then
  fail "infer_batch exits 0" "$TMP/batch_a.out" "$TMP/batch_b.out"
elif ! cmp -s "$TMP/batch_a.txt" "$TMP/expected.txt"; then
  fail "infer_batch continuations equal the text's (diff $TMP/batch_a.txt $TMP/expected.txt)" "$TMP/batch_a.txt"
else
  pass "infer_batch: $(wc -l < "$TMP/prompts.txt") continuations of $MAX_NEW characters equal the text's"
fi
if cmp -s "$TMP/batch_a.txt" "$TMP/batch_b.txt"; then
  pass "infer_batch twice: byte-identical"
else
  fail "infer_batch twice differs" "$TMP/batch_a.txt" "$TMP/batch_b.txt"
fi

# `infer` on the first prompt (the config's) generates the same text.
"$BIN" infer --config "$TMP/model.yaml" > "$TMP/infer.out" 2>&1
single=$(sed -n '/^\[Inference\]\[End\]/,$p' "$TMP/infer.out" | tail -n +2; echo x)
single=${single%x}
single=${single%$'\n'}
single=${single#"quiet harbor"}
first=$(head -1 "$TMP/batch_a.txt")
if [ "$single" == "$first" ]; then
  pass "infer and infer_batch agree on the first prompt"
else
  fail "infer \"$single\" != infer_batch \"$first\"" "$TMP/infer.out"
fi

want_stopped=$(cat "$TMP/n_stopped.txt")
if ! run_batch "$TMP/batch_stop.txt" "$TMP/batch_stop.out" --stop '\n'; then
  fail "infer_batch --stop exits 0" "$TMP/batch_stop.out"
elif ! cmp -s "$TMP/batch_stop.txt" "$TMP/expected_stop.txt"; then
  fail "--stop: continuations not cut before the first newline" "$TMP/batch_stop.txt"
elif ! grep -q "Batch inference complete: prompts=5 stopped=$want_stopped " "$TMP/batch_stop.out"; then
  fail "--stop: log does not report $want_stopped stopped prompts" "$TMP/batch_stop.out"
else
  pass "--stop '\\n': cut before the first newline ($want_stopped of 5 stopped)"
fi

if "$BIN" infer_batch --config "$TMP/model.yaml" --prompts_file "$TMP/prompts.txt" \
     > "$TMP/no_out.out" 2>&1; then
  fail "infer_batch without --out accepted" "$TMP/no_out.out"
elif "$BIN" infer_batch --config "$TMP/model.yaml" --prompts_file "$TMP/prompts.txt" \
     --out "$TMP/x.txt" --prompt hi > "$TMP/with_prompt.out" 2>&1; then
  fail "infer_batch with --prompt accepted" "$TMP/with_prompt.out"
else
  pass "missing --out and a --prompt are refused"
fi

if [ $failures -ne 0 ]; then
  echo "$failures check(s) failed"
  exit 1
fi
echo "all infer_batch checks passed"
