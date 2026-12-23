#!/bin/bash
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

# model_algo.attention: flash_f32 (LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32,
# include/backend_plugin_api.h), run by tests/plugin_sdk_test.sh with the
# installed host and tests/plugin_sdk/flash_f32_ref_overlay.c (built from the
# SDK alone) over the installed CPU backend, fp32:
#   - infer_batch, with and without the KV cache: flash_f32 logits within TOL
#     (max abs diff, default 1e-4) of unfused, the same argmax at every pass,
#     identical text; the overlay's entries are called;
#   - training (2 epochs from scratch): every epoch's train and val loss
#     within LOSS_TOL (default 1e-3; printed to 4 decimals) of unfused, the
#     best val loss (6 decimals) within BEST_TOL (default 1e-5), and the two
#     trained models' logits within TRAINED_TOL (default 1e-3) of each other;
#   - refusals: flash_f32 with no library that sets the bit, and flash_f32
#     under bf16_mixed (with the overlay loaded; a config error, refused by
#     train before any backend is loaded), each with its message;
#   - the overlay loaded with model_algo.attention: unfused is never called
#     and leaves the logits bit-identical;
#   - inspect shows what the overlay adds.
#
# Usage: flash_f32_e2e.sh <litnicelm> <CPU backend .so> <reference overlay .so>
#        <fake hooks .so> <tmp dir>
set -u
BIN=$1
CPU=$2
REF=$3
FAKE=$4
TMP=$5
TOL=${TOL:-1e-4}
LOSS_TOL=${LOSS_TOL:-1e-3}
BEST_TOL=${BEST_TOL:-1e-5}
TRAINED_TOL=${TRAINED_TOL:-1e-3}
OV="[\"$REF\"]"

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

python3 -I - "$TMP" <<'PYEOF' || exit 1
import sys
tmp = sys.argv[1]
text = ("a quick brown fox jumps over seven lazy dogs\nwhile twelve wizards box "
        "nimbly near the old mill. pale moonlight drifts\nacross frozen valleys. ")
open(f"{tmp}/corpus.txt", "w").write(text * 48)
prompts = ["quick brow", "lazy dogs\\n", "pale", "twelve wiz", "nimbly near the "]
open(f"{tmp}/prompts.txt", "w").write("".join(p + "\n" for p in prompts))
PYEOF

# config <name> <attention> <overlays, a YAML flow list> <precision> <kv_cache> [epochs]
config() {
  cat > "$TMP/$1.yaml" <<EOF
conf:
  version: "1"
transformer_layers: 0
parameter_bytes: 0
optimizer_bytes: 0
arena_alignment: 64
max_steps: 1
precision: $4
backend:
  library: "$CPU"
  overlays: $3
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
  activation: "relu"
model_algo:
  attention: "$2"
  position_encoding: "rope"
training:
  learning_rate: 0.005
  lr_schedule: "cosine"
  min_lr_ratio: 0.02
  warmup_steps: 10
  beta1: 0.9
  beta2: 0.999
  eps: 0.00000001
  weight_decay: 0.0
  num_epochs_train: ${6:-3}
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
  latest: "$TMP/${CKPT:-model}_latest.ckpt"
  best: "$TMP/${CKPT:-model}_best.ckpt"
inference:
  prompt: "quick"
  max_new: 6
  temp: 0.0
  top_k: 0
  top_p: 1.0
  seed: 12345
  kv_cache: $5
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

# compare <dump a> <dump b> <tol>: max abs logit diff and argmax flips.
compare() {
  python3 -I - "$1" "$2" "$3" <<'PYEOF'
import json, struct, sys
def load(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if "logits" in r:
            b = bytes.fromhex(r["logits"])
            rows[(r["prompt"], r["pass"])] = struct.unpack("<%df" % (len(b) // 4), b)
    return rows
a, b, tol = load(sys.argv[1]), load(sys.argv[2]), float(sys.argv[3])
if not a or set(a) != set(b):
    print("passes differ: %d vs %d" % (len(a), len(b))); sys.exit(1)
worst, flips = 0.0, 0
for k in a:
    worst = max(worst, max(abs(x - y) for x, y in zip(a[k], b[k])))
    flips += max(range(len(a[k])), key=a[k].__getitem__) != max(range(len(b[k])), key=b[k].__getitem__)
print("passes %d max_abs_diff %.3g argmax_differ %d" % (len(a), worst, flips))
sys.exit(0 if worst <= tol and flips == 0 else 1)
PYEOF
}

# batch <name>: infer_batch of config <name> with logits dumped; the
# overlay's call count in <name>.count.
batch() {
  printf 'dump: "%s"\n' "$TMP/$1.dump.jsonl" > "$TMP/$1.hooks.yaml"
  LITNICE_TEST_FLASH_F32_COUNT="$TMP/$1.count" \
    "$BIN" infer_batch --config "$TMP/$1.yaml" --prompts_file "$TMP/prompts.txt" \
    --out "$TMP/$1.gen" --max_new 6 --hooks "$FAKE" --hooks_config "$TMP/$1.hooks.yaml" \
    > "$TMP/$1.out" 2>&1
}
calls() { sed -nE 's/^flash_f32 calls ([0-9]+)$/\1/p' "$TMP/$1.count" 2>/dev/null; }

config tok unfused "[]" fp32 true
if ! "$BIN" tokenizer_training --config "$TMP/tok.yaml" > "$TMP/tok.out" 2>&1 ||
   ! "$BIN" encode --config "$TMP/tok.yaml" > "$TMP/encode.out" 2>&1 ||
   ! "$BIN" train fresh_new --config "$TMP/tok.yaml" > "$TMP/train.out" 2>&1; then
  fail "tokenizer, encoding and training on the CPU backend" "$TMP/tok.out" "$TMP/train.out"
  exit 1
fi

for kv in true false; do
  config unfused_kv$kv unfused "[]" fp32 $kv
  config flash_kv$kv flash_f32 "$OV" fp32 $kv
  if ! batch unfused_kv$kv || ! batch flash_kv$kv; then
    fail "infer_batch unfused and flash_f32, kv_cache $kv" "$TMP/unfused_kv$kv.out" "$TMP/flash_kv$kv.out"
    continue
  fi
  if result=$(compare "$TMP/unfused_kv$kv.dump.jsonl" "$TMP/flash_kv$kv.dump.jsonl" "$TOL") &&
     cmp -s "$TMP/unfused_kv$kv.gen" "$TMP/flash_kv$kv.gen" && [ "$(calls flash_kv$kv)" -gt 0 ]; then
    pass "flash_f32 = unfused, kv_cache $kv: $result (tol $TOL), text identical, $(calls flash_kv$kv) overlay calls"
  else
    fail "flash_f32 = unfused, kv_cache $kv: ${result:-}" "$TMP/flash_kv$kv.out"
  fi
done

config loaded_unused unfused "$OV" fp32 true
if batch loaded_unused && cmp -s "$TMP/unfused_kvtrue.dump.jsonl" "$TMP/loaded_unused.dump.jsonl" &&
   [ "$(calls loaded_unused)" = 0 ]; then
  pass "overlay loaded, model_algo.attention unfused: never called (0), logits bit-identical"
else
  fail "overlay loaded but unselected" "$TMP/loaded_unused.out" "$TMP/loaded_unused.count"
fi

config inspect_flash flash_f32 "$OV" fp32 true
if "$BIN" inspect --config "$TMP/inspect_flash.yaml" > "$TMP/inspect_flash.out" 2>&1 &&
   grep -qF "overlay 1 $REF: adds LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32 (causal_attention_f32_forward, causal_attention_f32_backward)" "$TMP/inspect_flash.out"; then
  pass "inspect shows the overlay adding LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32"
else
  fail "inspect shows what the overlay adds" "$TMP/inspect_flash.out"
fi

# Training from scratch, 2 epochs: unfused vs flash_f32.
epoch_losses() { grep -oE "Validation epoch [0-9]+: val [0-9.]+ \(ppl [0-9.]+\) \| train [0-9.]+" "$1" |
                 sed -E 's/.*epoch ([0-9]+): val ([0-9.]+).*train ([0-9.]+)/\1 \2 \3/'; }
best_loss() { sed -nE 's/^Best loss: ([0-9.]+)$/\1/p' "$1"; }
CKPT=train_unfused config train_unfused unfused "[]" fp32 true 2
CKPT=train_flash config train_flash flash_f32 "$OV" fp32 true 2
if "$BIN" train fresh_new --config "$TMP/train_unfused.yaml" > "$TMP/train_unfused.out" 2>&1 &&
   LITNICE_TEST_FLASH_F32_COUNT="$TMP/train_flash.count" \
     "$BIN" train fresh_new --config "$TMP/train_flash.yaml" > "$TMP/train_flash.out" 2>&1; then
  if result=$(python3 -I - "$LOSS_TOL" "$BEST_TOL" "$(epoch_losses "$TMP/train_unfused.out")" \
                "$(epoch_losses "$TMP/train_flash.out")" "$(best_loss "$TMP/train_unfused_journal.txt")" \
                "$(best_loss "$TMP/train_flash_journal.txt")" <<'PYEOF'
import sys
tol, best_tol = float(sys.argv[1]), float(sys.argv[2])
a = [l.split() for l in sys.argv[3].splitlines()]
b = [l.split() for l in sys.argv[4].splitlines()]
if len(a) != 2 or len(a) != len(b):
    print("epochs: %d vs %d" % (len(a), len(b))); sys.exit(1)
worst = max(abs(float(x) - float(y)) for ra, rb in zip(a, b) for x, y in zip(ra[1:], rb[1:]))
best = abs(float(sys.argv[5]) - float(sys.argv[6]))
print("epoch losses max diff %.3g (tol %g), best val loss diff %.3g (tol %g)" % (worst, tol, best, best_tol))
sys.exit(0 if worst <= tol and best <= best_tol else 1)
PYEOF
  ) && [ "$(calls train_flash)" -gt 0 ]; then
    pass "train flash_f32 vs unfused: $result, $(calls train_flash) overlay calls"
  else
    fail "train flash_f32 vs unfused: ${result:-}" "$TMP/train_unfused.out" "$TMP/train_flash.out"
  fi
  # The two trained models, both run unfused.
  CKPT=train_unfused config trained_unfused unfused "[]" fp32 true
  CKPT=train_flash config trained_flash unfused "[]" fp32 true
  if batch trained_unfused && batch trained_flash &&
     result=$(compare "$TMP/trained_unfused.dump.jsonl" "$TMP/trained_flash.dump.jsonl" "$TRAINED_TOL"); then
    pass "models trained with flash_f32 and with unfused: $result (tol $TRAINED_TOL)"
  else
    fail "models trained with flash_f32 and with unfused: ${result:-}" "$TMP/trained_flash.out"
  fi
else
  fail "train unfused and flash_f32" "$TMP/train_unfused.out" "$TMP/train_flash.out"
fi

# refused <label> <expected message> <config name> [command...]
refused() {
  local label=$1 want=$2 name=$3
  shift 3
  local cmd=("$@")
  [ ${#cmd[@]} -eq 0 ] && cmd=(infer --max_new 2)
  if "$BIN" "${cmd[@]}" --config "$TMP/$name.yaml" > "$TMP/$name.out" 2>&1; then
    fail "$label: accepted" "$TMP/$name.out"
  elif grep -qF -- "$want" "$TMP/$name.out"; then
    pass "$label: $(grep -F -- "$want" "$TMP/$name.out" | head -1 | sed "s#$CPU#<cpu>#g" | cut -c1-220)"
  else
    fail "$label: message" "$TMP/$name.out"
  fi
}
config no_bit flash_f32 "[]" fp32 true
refused "flash_f32 without the bit" \
  "model_algo.attention flash_f32 needs LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32; no loaded backend or overlay provides it (backend $CPU; overlays: none)" \
  no_bit
CKPT=train_bf16 config train_bf16 flash_f32 "$OV" bf16_mixed true 1
refused "train flash_f32 under bf16_mixed" \
  "ModelAlgoConfig: model_algo.attention flash_f32 needs precision fp32" train_bf16 train fresh_new

if [ "$failures" -ne 0 ]; then
  echo "$failures check(s) failed"
  exit 1
fi
echo "all flash_f32 checks passed"
