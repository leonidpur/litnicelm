#!/bin/bash
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

# `litnicelm capture` end to end (docs/HOOKS.md). Trains a tiny 2-layer
# character model (learned positions, then rope) in FP32, exports it, and
# with the given backend and precision checks (capture_check.py):
#   (b) last-layer capture -> ln_f + lm_head (Python, FP32 safetensors) gives
#       the engine's final logits;
#   (e) layer 0 capture = the embedding rows (+ learned position rows);
#   (c) overriding with the captured values is byte-identical;
#   (d) patching prompt A at layer 1 with prompt B's vector changes A's
#       output; at the last layer A's logits become B's exactly;
# and the refusals: position out of range, prompt over the context,
# non-empty --out, a bad override line, a missing --layers.
#
# Usage: capture_e2e.sh <litnicelm> <backend plugin .so> <tmp dir> <fp32|bf16_mixed>
set -u
BIN=$1
PLUGIN=$2
TMP=$3
PRECISION=$4
CHECK="python3 $(dirname "$0")/capture_check.py"
EPOCHS=4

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

python3 - "$TMP" <<'EOF' || exit 1
import sys
tmp = sys.argv[1]
text = ("a quick brown fox jumps over seven lazy dogs\nwhile twelve wizards box "
        "nimbly near the old mill. pale moonlight drifts\nacross frozen valleys. ")
open(f"{tmp}/corpus.txt", "w").write(text * 48)
esc = lambda s: s.replace("\\", "\\\\").replace("\n", "\\n")
# Prompts 0 and 1 have the same length (patch test). Prompt 4 is the
# full context (16).
prompts = ["quick brow", "lazy dogs\n", "pale", "twelve wiz", "nimbly near the "]
open(f"{tmp}/prompts.txt", "w").write("".join(esc(p) + "\n" for p in prompts))
open(f"{tmp}/long.txt", "w").write("a quick brown fox jumps\n")
EOF

# config <name> <position_encoding> <precision>
config() {
  cat > "$TMP/$1.yaml" <<EOF
conf:
  version: "1"
transformer_layers: 0
parameter_bytes: 0
optimizer_bytes: 0
arena_alignment: 64
max_steps: 1
precision: $3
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
  d_model: 32
  d_ff: 64
  max_seq_len: 16
model_algo:
  attention: "unfused"
  position_encoding: "$2"
training:
  learning_rate: 0.005
  lr_schedule: "cosine"
  min_lr_ratio: 0.02
  warmup_steps: 10
  beta1: 0.9
  beta2: 0.999
  eps: 0.00000001
  weight_decay: 0.0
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
  journal_file: "$TMP/$1_journal.txt"
checkpoint:
  latest: "$TMP/$2_latest.ckpt"
  best: "$TMP/$2_best.ckpt"
inference:
  prompt: "quick"
  max_new: 8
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

config tok learned fp32
if ! "$BIN" tokenizer_training --config "$TMP/tok.yaml" > "$TMP/tok.out" 2>&1 ||
   ! "$BIN" encode --config "$TMP/tok.yaml" > "$TMP/encode.out" 2>&1; then
  fail "tokenizer training and encoding" "$TMP/tok.out" "$TMP/encode.out"
  exit 1
fi

capture() {  # <config> <out dir> <log> [extra flags...]
  local c=$1 out=$2 log=$3
  shift 3
  "$BIN" capture --config "$TMP/$c.yaml" --prompts_file "$TMP/prompts.txt" \
    --layers all --positions 0,3,-1 --logits_top_k 1000 --out "$out" "$@" > "$log" 2>&1
}

for pos in learned rope; do
  # Weights are trained in FP32; the capture runs in $PRECISION.
  config "train_$pos" "$pos" fp32
  config "cap_$pos" "$pos" "$PRECISION"
  if ! "$BIN" train fresh_new --config "$TMP/train_$pos.yaml" > "$TMP/train_$pos.out" 2>&1; then
    fail "$pos: training" "$TMP/train_$pos.out"
    continue
  fi
  if ! "$BIN" export --config "$TMP/train_$pos.yaml" --out "$TMP/export_$pos" \
      > "$TMP/export_$pos.out" 2>&1; then
    fail "$pos: export" "$TMP/export_$pos.out"
    continue
  fi
  pass "$pos: trained $EPOCHS epochs and exported"

  B=$TMP/base_$pos
  if ! capture "cap_$pos" "$B" "$B.out"; then
    fail "$pos: capture exits 0" "$B.out"
    continue
  fi
  if $CHECK base "$B" "$TMP/export_$pos" "$PRECISION" > "$B.check" 2>&1; then
    pass "$pos $PRECISION: $(tr '\n' ' ' < "$B.check")"
  else
    fail "$pos: (b)/(e)" "$B.check"
  fi

  # (c) identity
  $CHECK write-identity "$B" "$TMP/identity_$pos.txt"
  if capture "cap_$pos" "$TMP/ident_$pos" "$TMP/ident_$pos.out" \
       --override_file "$TMP/identity_$pos.txt" &&
     $CHECK same "$B" "$TMP/ident_$pos" > "$TMP/ident_$pos.check" 2>&1; then
    pass "$pos $PRECISION: $(cat "$TMP/ident_$pos.check")"
  else
    fail "$pos: (c) override identity" "$TMP/ident_$pos.out" "$TMP/ident_$pos.check"
  fi

  # (d) effect: prompt 0 <- prompt 1 at layer 1, then at layer 2 (last)
  for layer in 1 2; do
    D=$TMP/patch_${pos}_$layer
    $CHECK write-patch "$B" "$D.txt" 0 1 "$layer"
    if capture "cap_$pos" "$D" "$D.out" --override_file "$D.txt" &&
       $CHECK patched "$B" "$D" 0 1 "$layer" > "$D.check" 2>&1; then
      pass "$pos $PRECISION: $(cat "$D.check")"
    else
      fail "$pos: (d) override effect at layer $layer" "$D.out" "$D.check"
    fi
  done

  # Capture twice: byte-identical.
  if capture "cap_$pos" "$TMP/again_$pos" "$TMP/again_$pos.out" &&
     cmp -s "$B/capture.f32" "$TMP/again_$pos/capture.f32"; then
    pass "$pos: capture twice is byte-identical"
  else
    fail "$pos: capture twice differs" "$TMP/again_$pos.out"
  fi
done

# Refusals (learned model). refuse <name> <expected log text> <command...>
refuse() {
  local name=$1 text=$2
  shift 2
  if "$@" > "$TMP/refuse.out" 2>&1; then
    fail "refused: $name (exit 0)" "$TMP/refuse.out"
  elif ! grep -qF -- "$text" "$TMP/refuse.out"; then
    fail "refused: $name (message lacks \"$text\")" "$TMP/refuse.out"
  else
    pass "refused: $name"
  fi
}
C="$BIN capture --config $TMP/cap_learned.yaml"
refuse "position out of range" "outside a prompt of 4 tokens" \
  $C --prompts_file "$TMP/prompts.txt" --layers 0 --positions 5 --out "$TMP/r1"
refuse "prompt over the context" "over the trained context of 16" \
  $C --prompts_file "$TMP/long.txt" --layers 0 --positions -1 --out "$TMP/r2"
refuse "non-empty --out" "is not an empty directory" \
  $C --prompts_file "$TMP/prompts.txt" --layers 0 --positions -1 --out "$TMP/base_learned"
printf '# litnicelm-override-v1\n0 1 -1 1.0 2.0\n' > "$TMP/bad_override.txt"
refuse "override with a wrong float count" "expected d_model = 32" \
  $C --prompts_file "$TMP/prompts.txt" --layers 0 --positions -1 --out "$TMP/r3" \
  --override_file "$TMP/bad_override.txt"
refuse "missing --layers" "capture requires --prompts_file, --layers" \
  $C --prompts_file "$TMP/prompts.txt" --positions -1 --out "$TMP/r4"
refuse "layer past n_layers" "outside 0..2" \
  $C --prompts_file "$TMP/prompts.txt" --layers 0-3 --positions -1 --out "$TMP/r5"

if [ "$failures" -ne 0 ]; then
  echo "capture_e2e: $failures failure(s)"
  exit 1
fi
echo "capture_e2e: all checks passed"
