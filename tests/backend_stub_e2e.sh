#!/bin/bash
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

# An out-of-tree backend through the C backend ABI (include/backend_plugin_api.h),
# run by tests/plugin_sdk_test.sh with the installed host and the stub
# backend built from the SDK alone (tests/plugin_sdk/stub_backend.c).
#
# A tiny model is trained on the program's CPU backend (fp32). Then, for
# learned and rope positions, ReLU and GELU, with and without the KV cache,
# infer_batch runs once on the CPU backend and once on the stub, with the
# fake hooks plugin dumping every pass's F32 logits: the stub's logits are
# within TOL (max abs diff) of the CPU backend's and every pass picks the same
# argmax token, so the generated text is identical. The observed max is
# printed.
#
# The stub implements only the mandatory core: train and bf16_mixed are
# refused with their messages. Broken tables are refused at load, each naming
# what is wrong: ABI version, struct_size, a NULL core entry, a fused bit
# with its entry NULL, LITNICE_BACKEND_CAP_TRAINING with its entries NULL; a
# failing op's last_error text reaches the program's message.
#
# Usage: backend_stub_e2e.sh <litnicelm> <CPU backend .so> <dir of
#        liblitnice_backend_stub*.so> <fake hooks .so> <tmp dir>
set -u
BIN=$1
CPU=$2
STUBS=$3
FAKE=$4
TMP=$5
TOL=${TOL:-1e-4}
STUB=$STUBS/liblitnice_backend_stub.so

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

# config <name> <backend .so> <position encoding> <activation> <precision> <kv_cache>
config() {
  cat > "$TMP/$1.yaml" <<EOF
conf:
  version: "1"
transformer_layers: 0
parameter_bytes: 0
optimizer_bytes: 0
arena_alignment: 64
max_steps: 1
precision: $5
backend:
  library: "$2"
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
  activation: "$4"
model_algo:
  attention: "unfused"
  position_encoding: "$3"
training:
  learning_rate: 0.005
  lr_schedule: "cosine"
  min_lr_ratio: 0.02
  warmup_steps: 10
  beta1: 0.9
  beta2: 0.999
  eps: 0.00000001
  weight_decay: 0.0
  num_epochs_train: 3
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
  journal_file: "$TMP/journal.txt"
checkpoint:
  latest: "$TMP/$3_$4_latest.ckpt"
  best: "$TMP/$3_$4_best.ckpt"
inference:
  prompt: "quick"
  max_new: 6
  temp: 0.0
  top_k: 0
  top_p: 1.0
  seed: 12345
  kv_cache: $6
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

config tok "$CPU" rope relu fp32 true
if ! "$BIN" tokenizer_training --config "$TMP/tok.yaml" > "$TMP/tok.out" 2>&1 ||
   ! "$BIN" encode --config "$TMP/tok.yaml" > "$TMP/encode.out" 2>&1; then
  fail "tokenizer training and encoding" "$TMP/tok.out" "$TMP/encode.out"
  exit 1
fi

# Logits of the stub against the CPU backend, pass by pass.
compare() {
  python3 -I - "$1" "$2" "$TOL" <<'PYEOF'
import json, struct, sys
def load(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if "logits" in r:
            b = bytes.fromhex(r["logits"])
            rows[(r["prompt"], r["pass"])] = struct.unpack("<%df" % (len(b) // 4), b)
    return rows
cpu, stub, tol = load(sys.argv[1]), load(sys.argv[2]), float(sys.argv[3])
if not cpu or set(cpu) != set(stub):
    print("passes differ: cpu %d, stub %d" % (len(cpu), len(stub))); sys.exit(1)
worst, flips = 0.0, 0
for k in cpu:
    a, b = cpu[k], stub[k]
    worst = max(worst, max(abs(x - y) for x, y in zip(a, b)))
    flips += max(range(len(a)), key=a.__getitem__) != max(range(len(b)), key=b.__getitem__)
print("passes %d max_abs_diff %.3g argmax_differ %d" % (len(cpu), worst, flips))
sys.exit(0 if worst <= tol and flips == 0 else 1)
PYEOF
}

for model in "learned relu" "rope relu" "rope gelu_tanh"; do
  set -- $model
  pos=$1 act=$2
  config "train_${pos}_$act" "$CPU" "$pos" "$act" fp32 true
  if ! "$BIN" train fresh_new --config "$TMP/train_${pos}_$act.yaml" \
       > "$TMP/train_${pos}_$act.out" 2>&1; then
    fail "train $pos $act on the CPU backend" "$TMP/train_${pos}_$act.out"
    continue
  fi
  for kv in true false; do
    name=${pos}_${act}_kv$kv
    for side in cpu stub; do
      lib=$CPU; [ $side = stub ] && lib=$STUB
      config "${side}_$name" "$lib" "$pos" "$act" fp32 "$kv"
      printf 'dump: "%s"\n' "$TMP/${side}_$name.dump.jsonl" > "$TMP/${side}_$name.hooks.yaml"
      "$BIN" infer_batch --config "$TMP/${side}_$name.yaml" --prompts_file "$TMP/prompts.txt" \
        --out "$TMP/${side}_$name.gen" --max_new 6 --hooks "$FAKE" \
        --hooks_config "$TMP/${side}_$name.hooks.yaml" > "$TMP/${side}_$name.out" 2>&1
      echo $? > "$TMP/${side}_$name.rc"
    done
    if [ "$(cat "$TMP/cpu_$name.rc")" != 0 ] || [ "$(cat "$TMP/stub_$name.rc")" != 0 ]; then
      fail "infer_batch $name on both backends" "$TMP/cpu_$name.out" "$TMP/stub_$name.out"
      continue
    fi
    if result=$(compare "$TMP/cpu_$name.dump.jsonl" "$TMP/stub_$name.dump.jsonl") &&
       cmp -s "$TMP/cpu_$name.gen" "$TMP/stub_$name.gen"; then
      pass "stub = CPU backend, $name: $result, same generated text"
    else
      fail "stub = CPU backend, $name: $result" "$TMP/cpu_$name.gen" "$TMP/stub_$name.gen"
    fi
  done
done

# refused <label> <backend .so> <expected message> <tag> <command...>: the
# command exits nonzero with the message in its output.
refused() {
  local label=$1 lib=$2 want=$3 tag=$4 out=$TMP/refused_$4.out
  shift 4
  config "refused_$label" "$lib" rope relu "${PRECISION:-fp32}" true
  # train writes a new run: its own checkpoint files.
  [ "$1" = train ] && sed -i "s#$TMP/rope_relu_#$TMP/refused_${tag}_#" "$TMP/refused_$label.yaml"
  if "$BIN" "$@" --config "$TMP/refused_$label.yaml" > "$out" 2>&1; then
    fail "$label: accepted" "$out"
  elif grep -qF -- "$want" "$out"; then
    pass "$label: $(grep -F -- "$want" "$out" | head -1 | cut -c1-160)"
  else
    fail "$label: message" "$out"
  fi
}
refused "train on an inference-only backend" "$STUB" \
  "train needs LITNICE_BACKEND_CAP_TRAINING; no loaded backend or overlay provides it" train train fresh_new
PRECISION=bf16_mixed refused "bf16_mixed without BF16ACT" "$STUB" \
  "bf16_mixed: backend has no BF16-activation (_bf16act) kernels" bf16 infer --max_new 2
refused "ABI version" "$STUBS/liblitnice_backend_stub_v1.so" \
  "has ABI version 999; this program supports version 1" v1 infer --max_new 2
refused "struct_size" "$STUBS/liblitnice_backend_stub_v2.so" \
  "has struct_size 592, smaller than LITNICE_BACKEND_API_V1_MIN_SIZE (600 bytes)" v2 infer --max_new 2
refused "NULL core entry" "$STUBS/liblitnice_backend_stub_v3.so" \
  "entry layernorm_forward is NULL, but the mandatory core requires it" v3 infer --max_new 2
refused "fused bit with a NULL entry" "$STUBS/liblitnice_backend_stub_v4.so" \
  "entry linear_forward is NULL, but its fused_ops bit requires it" v4 infer --max_new 2
refused "failing op" "$STUBS/liblitnice_backend_stub_v5.so" \
  "stub backend: softmax: planted failure" v5 infer --max_new 2
refused "training bit with NULL entries" "$STUBS/liblitnice_backend_stub_v6.so" \
  "entry add_inplace is NULL, but LITNICE_BACKEND_CAP_TRAINING requires it" v6 infer --max_new 2

if [ "$failures" -ne 0 ]; then
  echo "$failures check(s) failed"
  exit 1
fi
echo "all stub backend checks passed"
