#!/bin/bash
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

# Backend overlays (include/backend_plugin_api.h, "Overlays"), run by
# tests/plugin_sdk_test.sh with the installed host and the overlays built
# from the SDK alone (tests/plugin_sdk/overlay.c) over the CPU backend:
#   - the overlay adds LITNICE_BACKEND_CAP_TEST_ENTRY, which only the
#     test-only model_algo.residual test_fused selects: with it, infer_batch
#     logits (dumped by the fake hooks plugin) and text are bit-identical to
#     the default residual, the overlay's entry is called, and inspect shows
#     what the overlay adds; so is training (the loss sequence);
#   - test_fused without an overlay is refused at setup, naming the bit;
#   - with the overlay loaded but test_fused not set, the entry is never
#     called (nothing is used because a bit is present);
#   - load refusals, each naming the entry or bit and the library: a base
#     entry, a bit the base has, an incomplete fused group, an entry outside
#     its group, an incomplete group, a base-only bit, two overlays with one bit, ABI
#     version, ops_struct_size, the device, and each library in the wrong
#     role; a failing overlay entry reaches the message with its owner;
#   - LITNICE_BACKEND_API_V1_MIN_SIZE: a 600-byte base table loads and
#     generates the CPU backend's text; one that sets a bit whose entry lies
#     past its struct_size is refused;
#   - the base view (LitniceBackendBase.api) is the base's own table, not the
#     composed one: overlay v1 checks it at create and on every call.
#
# model_algo.residual exists only in builds with LITNICELM_TEST_ALGOS. Without
# it, the checks that need test_fused print [SKIP]; all others run.
#
# Usage: backend_overlay_e2e.sh <litnicelm> <CPU backend .so> <dir of the
#        SDK-built overlays and stubs> <fake hooks .so> <tmp dir>
set -u
BIN=$1
CPU=$2
LIBS=$3
FAKE=$4
TMP=$5
OV=$LIBS/liblitnice_overlay_test_v

rm -rf "$TMP"
mkdir -p "$TMP"
failures=0
skips=0
pass() { echo "[PASS] $1"; }
skip() { echo "[SKIP] $1 (model_algo.residual unknown: built without LITNICELM_TEST_ALGOS)"; skips=$((skips + 1)); }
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

# config <name> <backend .so> <overlays, a YAML flow list> <residual> [epochs]
config() {
  local residual_line=""
  [ "$4" != add ] && residual_line="  residual: \"$4\""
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
  library: "$2"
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
  attention: "unfused"
  position_encoding: "rope"
$residual_line
training:
  learning_rate: 0.005
  lr_schedule: "cosine"
  min_lr_ratio: 0.02
  warmup_steps: 10
  beta1: 0.9
  beta2: 0.999
  eps: 0.00000001
  weight_decay: 0.0
  num_epochs_train: ${5:-3}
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
  kv_cache: true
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

config tok "$CPU" "[]" add
if ! "$BIN" tokenizer_training --config "$TMP/tok.yaml" > "$TMP/tok.out" 2>&1 ||
   ! "$BIN" encode --config "$TMP/tok.yaml" > "$TMP/encode.out" 2>&1 ||
   ! "$BIN" train fresh_new --config "$TMP/tok.yaml" > "$TMP/train.out" 2>&1; then
  fail "tokenizer, encoding and training on the CPU backend" "$TMP/tok.out" "$TMP/train.out"
  exit 1
fi

# batch <name> <backend .so> <overlays> <residual>: infer_batch with logits
# dumped; the overlay's call count in <name>.count.
batch() {
  config "$1" "$2" "$3" "$4"
  printf 'dump: "%s"\n' "$TMP/$1.dump.jsonl" > "$TMP/$1.hooks.yaml"
  LITNICE_TEST_OVERLAY_COUNT="$TMP/$1.count" \
    "$BIN" infer_batch --config "$TMP/$1.yaml" --prompts_file "$TMP/prompts.txt" \
    --out "$TMP/$1.gen" --max_new 6 --hooks "$FAKE" --hooks_config "$TMP/$1.hooks.yaml" \
    > "$TMP/$1.out" 2>&1
}
calls() { sed -nE 's/^test_entry calls ([0-9]+)$/\1/p' "$TMP/$1.count" 2>/dev/null; }

# Does this build accept model_algo.residual (LITNICELM_TEST_ALGOS)?
config probe "$CPU" "[]" test_fused
"$BIN" inspect --config "$TMP/probe.yaml" > "$TMP/probe.out" 2>&1
TEST_ALGOS=1
if grep -qF "unknown key" "$TMP/probe.out" && grep -qF "model_algo.residual" "$TMP/probe.out"; then
  TEST_ALGOS=0
fi

batch plain "$CPU" "[]" add || fail "infer_batch on the CPU backend" "$TMP/plain.out"

# Overlay v1 checks the base view at create (an alloc/copy/free round trip
# through it, and its test_entry NULL); a load with the default residual
# runs that check in every build.
config base_view "$CPU" "[\"${OV}1.so\"]" add
if "$BIN" infer --config "$TMP/base_view.yaml" --max_new 2 > "$TMP/base_view.out" 2>&1; then
  pass "base view at create: the base's own table (test_entry NULL), core round trip through it works"
else
  fail "base view at create" "$TMP/base_view.out"
fi

for v in 0 1; do
  [ "$TEST_ALGOS" = 0 ] && { skip "overlay v$v + model_algo.residual test_fused"; continue; }
  name=overlay_v$v
  if batch $name "$CPU" "[\"${OV}$v.so\"]" test_fused &&
     cmp -s "$TMP/plain.dump.jsonl" "$TMP/$name.dump.jsonl" &&
     cmp -s "$TMP/plain.gen" "$TMP/$name.gen" && [ "$(calls $name)" -gt 0 ]; then
    pass "overlay v$v + model_algo.residual test_fused: logits and text bit-identical to add, test_entry called $(calls $name) times$([ $v = 1 ] && echo ', base view checked on every call')"
  else
    fail "overlay v$v + model_algo.residual test_fused: identical to add" \
         "$TMP/$name.out" "$TMP/$name.dump.jsonl"
  fi
done

if batch loaded_unused "$CPU" "[\"${OV}0.so\"]" add &&
   cmp -s "$TMP/plain.dump.jsonl" "$TMP/loaded_unused.dump.jsonl" &&
   [ "$(calls loaded_unused)" = 0 ]; then
  pass "overlay loaded, model_algo.residual add: test_entry never called (0), output unchanged"
else
  fail "overlay loaded but unused" "$TMP/loaded_unused.out" "$TMP/loaded_unused.count"
fi

config inspect_ov "$CPU" "[\"${OV}0.so\"]" add
if "$BIN" inspect --config "$TMP/inspect_ov.yaml" > "$TMP/inspect_ov.out" 2>&1 &&
   grep -q "^backend: $CPU" "$TMP/inspect_ov.out" &&
   grep -qF "overlay 1 ${OV}0.so: adds LITNICE_BACKEND_CAP_TEST_ENTRY (test_entry)" "$TMP/inspect_ov.out" &&
   grep -qF "[DeviceBackend] Backend composition: base $CPU; overlay 1" "$TMP/inspect_ov.out"; then
  pass "inspect and the load log show what the overlay adds"
else
  fail "inspect and the load log show what the overlay adds" "$TMP/inspect_ov.out"
fi

# Training through the overlay: the same loss, step by step.
loss_of() { grep -oE "Validation epoch [0-9]+: val [0-9.]+ \(ppl [0-9.]+\) \| train [0-9.]+" "$1"; }
CKPT=train_add config train_add "$CPU" "[]" add 2
CKPT=train_ov config train_ov "$CPU" "[\"${OV}0.so\"]" test_fused 2
if [ "$TEST_ALGOS" = 0 ]; then
  skip "train through the overlay"
elif "$BIN" train fresh_new --config "$TMP/train_add.yaml" > "$TMP/train_add.out" 2>&1 &&
   "$BIN" train fresh_new --config "$TMP/train_ov.yaml" > "$TMP/train_ov.out" 2>&1 &&
   [ -n "$(loss_of "$TMP/train_add.out")" ] &&
   [ "$(loss_of "$TMP/train_add.out")" = "$(loss_of "$TMP/train_ov.out")" ] &&
   cmp -s "$TMP/train_add_latest.ckpt" "$TMP/train_ov_latest.ckpt"; then
  pass "train through the overlay: same epoch losses and checkpoint bytes as add"
else
  fail "train through the overlay" "$TMP/train_add.out" "$TMP/train_ov.out"
fi

# refused <label> <expected message> <backend .so> <overlays> [residual] [command...]
refused() {
  local label=$1 want=$2 lib=$3 overlays=$4 residual=${5:-add} tag
  tag=$(echo "$label" | tr -c 'a-zA-Z0-9\n' '_')
  shift 5 2>/dev/null || shift $#
  config "refused_$tag" "$lib" "$overlays" "$residual"
  local cmd=("$@")
  [ ${#cmd[@]} -eq 0 ] && cmd=(infer --max_new 2)
  if "$BIN" "${cmd[@]}" --config "$TMP/refused_$tag.yaml" > "$TMP/refused_$tag.out" 2>&1; then
    fail "$label: accepted" "$TMP/refused_$tag.out"
  elif grep -qF -- "$want" "$TMP/refused_$tag.out"; then
    pass "$label: $(grep -F -- "$want" "$TMP/refused_$tag.out" | head -1 | sed "s#$LIBS/##g; s#$CPU#<cpu>#g" | cut -c1-200)"
  else
    fail "$label: message" "$TMP/refused_$tag.out"
  fi
}
# refused_test_fused: refused, needing model_algo.residual test_fused.
refused_test_fused() {
  if [ "$TEST_ALGOS" = 0 ]; then skip "$1"; else refused "$@"; fi
}
refused_test_fused "test_fused without an overlay" \
  "model_algo.residual test_fused needs LITNICE_BACKEND_CAP_TEST_ENTRY; no loaded backend or overlay provides it (backend $CPU; overlays: none)" \
  "$CPU" "[]" test_fused
refused "an overlay setting a base entry" \
  "overlay ${OV}2.so: entry softmax_rows is provided by the base $CPU; overlays may only add entries the base does not provide" \
  "$CPU" "[\"${OV}2.so\"]"
refused "an overlay setting a bit the base has" \
  "overlay ${OV}3.so: bit LITNICE_BACKEND_CAP_TRAINING is set by the base $CPU" \
  "$CPU" "[\"${OV}3.so\"]"
refused "an incomplete fused group" \
  "overlay ${OV}4.so: entry linear_backward_params is NULL, but" \
  "$CPU" "[\"${OV}4.so\"]"
refused "an entry outside its group" \
  "overlay ${OV}5.so: entry test_entry is set, but the overlay does not set its group's bit LITNICE_BACKEND_CAP_TEST_ENTRY" \
  "$CPU" "[\"${OV}5.so\"]"
refused "an incomplete group" \
  "overlay ${OV}6.so: entry finish_exec_context_iteration is NULL, but LITNICE_BACKEND_CAP_EXEC_CONTEXT requires it" \
  "$CPU" "[\"${OV}6.so\"]"
refused "a base-only bit" \
  "overlay ${OV}11.so: bit LITNICE_BACKEND_CAP_NATIVE_HANDLE is base only; overlays may not set it" \
  "$CPU" "[\"${OV}11.so\"]"
refused "two overlays with one bit" \
  "overlay ${OV}1.so: bit LITNICE_BACKEND_CAP_TEST_ENTRY is set by overlay 1 ${OV}0.so too; two overlays may not provide the same bit" \
  "$CPU" "[\"${OV}0.so\", \"${OV}1.so\"]"
refused "overlay ABI version" \
  "overlay ${OV}7.so has ABI version 999; this program supports version 1" \
  "$CPU" "[\"${OV}7.so\"]"
refused "overlay ops_struct_size" \
  "overlay ${OV}8.so has ops_struct_size 592, smaller than LITNICE_BACKEND_API_V1_MIN_SIZE (600 bytes)" \
  "$CPU" "[\"${OV}8.so\"]"
refused "overlay refusing the device" \
  "backend ${OV}9.so (overlay 1): create on cpu failed: test overlay: gpu only" \
  "$CPU" "[\"${OV}9.so\"]"
refused_test_fused "a failing overlay entry" \
  "backend ${OV}10.so (overlay 1): test overlay: planted failure" \
  "$CPU" "[\"${OV}10.so\"]" test_fused
refused "a backend listed as an overlay" \
  "overlay $LIBS/liblitnice_backend_stub.so exports litnice_backend_get_api: it is a backend, not an overlay" \
  "$CPU" "[\"$LIBS/liblitnice_backend_stub.so\"]"
refused "an overlay named as backend.library" \
  "${OV}0.so exports litnice_backend_overlay_get_api: it is an overlay, not a backend (list it in backend.overlays)" \
  "${OV}0.so" "[]"
refused "a base table past whose struct_size a bit's entry lies" \
  "entry native_handle is NULL (past struct_size 600), but LITNICE_BACKEND_CAP_NATIVE_HANDLE requires it" \
  "$LIBS/liblitnice_backend_stub_v8.so" "[]"

# A base table of exactly LITNICE_BACKEND_API_V1_MIN_SIZE bytes loads.
config min_size "$LIBS/liblitnice_backend_stub_v7.so" "[]" add
config min_size_cpu "$CPU" "[]" add
if "$BIN" infer --config "$TMP/min_size.yaml" > "$TMP/min_size.out" 2>&1 &&
   "$BIN" infer --config "$TMP/min_size_cpu.yaml" > "$TMP/min_size_cpu.out" 2>&1 &&
   diff <(grep -v "Loaded backend\|elapsed\|ms\b" "$TMP/min_size.out" | tail -3) \
        <(grep -v "Loaded backend\|elapsed\|ms\b" "$TMP/min_size_cpu.out" | tail -3) > /dev/null; then
  pass "a 600-byte (LITNICE_BACKEND_API_V1_MIN_SIZE) base table loads and generates the CPU backend's text"
else
  fail "a 600-byte base table loads" "$TMP/min_size.out" "$TMP/min_size_cpu.out"
fi

if [ "$failures" -ne 0 ]; then
  echo "$failures check(s) failed"
  exit 1
fi
if [ "$skips" -ne 0 ]; then
  echo "all backend overlay checks passed ($skips skipped: no LITNICELM_TEST_ALGOS)"
else
  echo "all backend overlay checks passed"
fi
