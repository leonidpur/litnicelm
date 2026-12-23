#!/bin/bash
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

# The explicitly selected fused ops (include/backend_plugin_api.h:
# LITNICE_BACKEND_FUSED_LINEAR, _FUSED_LINEAR_GELU,
# _FUSED_CAUSAL_ATTENTION_BF16ACT), run by tests/plugin_sdk_test.sh with the
# installed host and the reference overlays tests/plugin_sdk/
# fused_linear_ref_overlay.c, fused_linear_gelu_ref_overlay.c and
# causal_attention_bf16_ref_overlay.c (built from the SDK alone):
#   - CPU backend, fp32, ReLU and GELU (tanh): preset portable_fused
#     (fused_linear projections and FFN) through the overlays against the
#     same model composed (model_algo.attention fused_inplace, no overlays):
#     infer_batch logits within TOL (max abs diff, default 1e-4), the same
#     argmax at every pass, identical text, with and without the KV cache;
#     2 epochs of training with every epoch's losses within LOSS_TOL
#     (default 1e-3); the overlays' entries are called;
#   - all three overlays loaded with nothing selecting them: never called,
#     logits bit-identical; inspect shows what each adds;
#   - refusals, each naming the option and the bit: model_algo.projections
#     fused_linear, model_algo.ffn_linear fused_linear and preset
#     portable_fused without LITNICE_BACKEND_FUSED_LINEAR; a GELU FFN with
#     ffn_linear fused_linear and only LITNICE_BACKEND_FUSED_LINEAR;
#   - with a CUDA backend (operands copied through the base): fp32
#     portable_fused as above; bf16_mixed model_algo.attention cudnn_flash
#     and preset max_fused against fused_inplace, logits within BF16_REL of
#     the largest |logit| (default 2^-7, one BF16 spacing at the bottom of
#     its binade) and 1 epoch of training within BF16_LOSS_TOL (default
#     2e-2); cudnn_flash and max_fused refused without the bits. Skipped
#     without a CUDA backend.
#
# Usage: fused_ops_ref_e2e.sh <litnicelm> <CPU backend .so> <CUDA backend .so or "">
#        <directory of the reference overlays> <fake hooks .so> <tmp dir>
set -u
BIN=$1
CPU=$2
CUDA=$3
REFS=$4
FAKE=$5
TMP=$6
TOL=${TOL:-1e-4}
LOSS_TOL=${LOSS_TOL:-1e-3}
BF16_REL=${BF16_REL:-0.0078125}
BF16_LOSS_TOL=${BF16_LOSS_TOL:-2e-2}
LIN=$REFS/liblitnice_fused_linear_ref_overlay.so
GELU=$REFS/liblitnice_fused_linear_gelu_ref_overlay.so
ATT=$REFS/liblitnice_causal_attention_bf16_ref_overlay.so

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
skip() { echo "[SKIP] $1"; }

python3 -I - "$TMP" <<'PYEOF' || exit 1
import sys
tmp = sys.argv[1]
text = ("a quick brown fox jumps over seven lazy dogs\nwhile twelve wizards box "
        "nimbly near the old mill. pale moonlight drifts\nacross frozen valleys. ")
open(f"{tmp}/corpus.txt", "w").write(text * 48)
prompts = ["quick brow", "lazy dogs\\n", "pale", "twelve wiz", "nimbly near the "]
open(f"{tmp}/prompts.txt", "w").write("".join(p + "\n" for p in prompts))
PYEOF

# config <name> <library> <model_algo line> <overlays, a YAML flow list>
#        <precision> <activation> <kv_cache> [epochs]
# The checkpoint is $TMP/<CKPT>_{latest,best}.ckpt (default model_<activation>).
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
  overlays: $4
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
  activation: "$6"
model_algo:
  $3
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
  num_epochs_train: ${8:-2}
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
  latest: "$TMP/${CKPT:-model_$6}_latest.ckpt"
  best: "$TMP/${CKPT:-model_$6}_best.ckpt"
inference:
  prompt: "quick"
  max_new: 6
  temp: 0.0
  top_k: 0
  top_p: 1.0
  seed: 12345
  kv_cache: $7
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

COMPOSED='attention: "fused_inplace"'
PORTABLE='preset: "portable_fused"'

# compare <dump a> <dump b> <tol>: max abs logit diff and argmax flips. A tol
# "rel:<r>" is r times the largest |logit| of <dump a>.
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
a, b = load(sys.argv[1]), load(sys.argv[2])
if not a or set(a) != set(b):
    print("passes differ: %d vs %d" % (len(a), len(b))); sys.exit(1)
if sys.argv[3].startswith("rel:"):
    tol = float(sys.argv[3][4:]) * max(abs(x) for row in a.values() for x in row)
else:
    tol = float(sys.argv[3])
worst, flips = 0.0, 0
for k in a:
    worst = max(worst, max(abs(x - y) for x, y in zip(a[k], b[k])))
    flips += max(range(len(a[k])), key=a[k].__getitem__) != max(range(len(b[k])), key=b[k].__getitem__)
print("passes %d max_abs_diff %.3g argmax_differ %d (tol %.3g)" % (len(a), worst, flips, tol))
sys.exit(0 if worst <= tol and flips == 0 else 1)
PYEOF
}

# run_counted <name> <command...>: the overlays' call counts in <name>.count.*
run_counted() {
  local name=$1
  shift
  LITNICE_TEST_FUSED_LINEAR_COUNT="$TMP/$name.count.lin" \
  LITNICE_TEST_FUSED_LINEAR_GELU_COUNT="$TMP/$name.count.gelu" \
  LITNICE_TEST_ATTENTION_BF16_COUNT="$TMP/$name.count.att" "$@"
}
# calls <name> <lin|gelu|att>: that overlay's calls (0 when it did not run).
calls() { sed -nE 's/^[a-z0-9_]+ calls ([0-9]+)$/\1/p' "$TMP/$1.count.$2" 2>/dev/null || true; }
calls0() { local n; n=$(calls "$1" "$2"); echo "${n:-0}"; }

# batch <name>: infer_batch of config <name> with logits dumped.
batch() {
  printf 'dump: "%s"\n' "$TMP/$1.dump.jsonl" > "$TMP/$1.hooks.yaml"
  run_counted "$1" "$BIN" infer_batch --config "$TMP/$1.yaml" --prompts_file "$TMP/prompts.txt" \
    --out "$TMP/$1.gen" --max_new 6 --hooks "$FAKE" --hooks_config "$TMP/$1.hooks.yaml" \
    > "$TMP/$1.out" 2>&1
}

# same_logits <label> <composed config> <fused config> <tol> <overlay counts that must be > 0...>
same_logits() {
  local label=$1 a=$2 b=$3 tol=$4
  shift 4
  if ! batch "$a" || ! batch "$b"; then
    fail "$label: infer_batch" "$TMP/$a.out" "$TMP/$b.out"
    return
  fi
  local result counts="" ok=1 k
  for k in "$@"; do
    counts="$counts $k $(calls0 "$b" "$k")"
    [ "$(calls0 "$b" "$k")" -gt 0 ] || ok=0
  done
  if result=$(compare "$TMP/$a.dump.jsonl" "$TMP/$b.dump.jsonl" "$tol") &&
     cmp -s "$TMP/$a.gen" "$TMP/$b.gen" && [ $ok = 1 ]; then
    pass "$label: $result, text identical, overlay calls:$counts"
  else
    fail "$label: ${result:-} calls:$counts" "$TMP/$b.out"
  fi
}

# Losses per epoch: "<epoch> <val> <train>".
epoch_losses() { grep -oE "Validation epoch [0-9]+: val [0-9.]+ \(ppl [0-9.]+\) \| train [0-9.]+" "$1" |
                 sed -E 's/.*epoch ([0-9]+): val ([0-9.]+).*train ([0-9.]+)/\1 \2 \3/'; }
# same_training <label> <composed config> <fused config> <tol> <epochs> <overlay counts...>
same_training() {
  local label=$1 a=$2 b=$3 tol=$4 epochs=$5
  shift 5
  if ! "$BIN" train fresh_new --config "$TMP/$a.yaml" > "$TMP/$a.out" 2>&1 ||
     ! run_counted "$b" "$BIN" train fresh_new --config "$TMP/$b.yaml" > "$TMP/$b.out" 2>&1; then
    fail "$label: training" "$TMP/$a.out" "$TMP/$b.out"
    return
  fi
  local result counts="" ok=1 k
  for k in "$@"; do
    counts="$counts $k $(calls0 "$b" "$k")"
    [ "$(calls0 "$b" "$k")" -gt 0 ] || ok=0
  done
  if result=$(python3 -I - "$tol" "$epochs" "$(epoch_losses "$TMP/$a.out")" \
                "$(epoch_losses "$TMP/$b.out")" <<'PYEOF'
import sys
tol, epochs = float(sys.argv[1]), int(sys.argv[2])
a = [l.split() for l in sys.argv[3].splitlines()]
b = [l.split() for l in sys.argv[4].splitlines()]
if len(a) != epochs or len(a) != len(b):
    print("epochs: %d vs %d" % (len(a), len(b))); sys.exit(1)
worst = max(abs(float(x) - float(y)) for ra, rb in zip(a, b) for x, y in zip(ra[1:], rb[1:]))
print("epoch losses max diff %.3g (tol %g)" % (worst, tol))
sys.exit(0 if worst <= tol else 1)
PYEOF
  ) && [ $ok = 1 ]; then
    pass "$label: $result, overlay calls:$counts"
  else
    fail "$label: ${result:-} calls:$counts" "$TMP/$a.out" "$TMP/$b.out"
  fi
}

# refused <label> <expected message> <config name>
refused() {
  local label=$1 want=$2 name=$3
  if "$BIN" infer --max_new 2 --config "$TMP/$name.yaml" > "$TMP/$name.out" 2>&1; then
    fail "$label: accepted" "$TMP/$name.out"
  elif grep -qF -- "$want" "$TMP/$name.out"; then
    pass "$label: $(grep -F -- "$want" "$TMP/$name.out" | head -1 | sed "s#$CPU#<cpu>#g; s#${CUDA:-@@}#<cuda>#g" | cut -c1-220)"
  else
    fail "$label: message" "$TMP/$name.out"
  fi
}

# One composed model per activation, trained on the CPU backend.
config tok "$CPU" "$COMPOSED" "[]" fp32 relu true
if ! "$BIN" tokenizer_training --config "$TMP/tok.yaml" > "$TMP/tok.out" 2>&1 ||
   ! "$BIN" encode --config "$TMP/tok.yaml" > "$TMP/encode.out" 2>&1; then
  fail "tokenizer and encoding" "$TMP/tok.out" "$TMP/encode.out"
  exit 1
fi
for act in relu gelu_tanh; do
  config model_$act "$CPU" "$COMPOSED" "[]" fp32 $act true
  if ! "$BIN" train fresh_new --config "$TMP/model_$act.yaml" > "$TMP/model_$act.out" 2>&1; then
    fail "training the $act model on the CPU backend" "$TMP/model_$act.out"
    exit 1
  fi
done

# --- CPU backend, fp32
for act in relu gelu_tanh; do
  ov="[\"$LIN\"]"
  counts=lin
  if [ $act = gelu_tanh ]; then ov="[\"$LIN\", \"$GELU\"]"; counts="lin gelu"; fi
  for kv in true false; do
    config cpu_${act}_composed_kv$kv "$CPU" "$COMPOSED" "[]" fp32 $act $kv
    config cpu_${act}_fused_kv$kv "$CPU" "$PORTABLE" "$ov" fp32 $act $kv
    # shellcheck disable=SC2086
    same_logits "cpu fp32 $act portable_fused = composed, kv_cache $kv" \
      cpu_${act}_composed_kv$kv cpu_${act}_fused_kv$kv "$TOL" $counts
  done
  CKPT=train_cpu_${act}_composed config train_cpu_${act}_composed "$CPU" "$COMPOSED" "[]" fp32 $act true
  CKPT=train_cpu_${act}_fused config train_cpu_${act}_fused "$CPU" "$PORTABLE" "$ov" fp32 $act true
  # shellcheck disable=SC2086
  same_training "train cpu fp32 $act portable_fused vs composed" \
    train_cpu_${act}_composed train_cpu_${act}_fused "$LOSS_TOL" 2 $counts
done

ALL="[\"$LIN\", \"$GELU\", \"$ATT\"]"
config loaded_unused "$CPU" "$COMPOSED" "$ALL" fp32 gelu_tanh true
if batch loaded_unused &&
   cmp -s "$TMP/cpu_gelu_tanh_composed_kvtrue.dump.jsonl" "$TMP/loaded_unused.dump.jsonl" &&
   [ "$(calls0 loaded_unused lin)$(calls0 loaded_unused gelu)$(calls0 loaded_unused att)" = 000 ]; then
  pass "three overlays loaded, nothing selects them: never called, logits bit-identical"
else
  fail "overlays loaded but unselected" "$TMP/loaded_unused.out"
fi
if "$BIN" inspect --config "$TMP/loaded_unused.yaml" > "$TMP/inspect.out" 2>&1 &&
   grep -qF "overlay 1 $LIN: adds LITNICE_BACKEND_FUSED_LINEAR (linear_forward, linear_backward_params, linear_backward_params_accumulate)" "$TMP/inspect.out" &&
   grep -qF "overlay 2 $GELU: adds LITNICE_BACKEND_FUSED_LINEAR_GELU (linear_forward_gelu, linear_forward_gelu_aux, linear_backward_input_dgelu)" "$TMP/inspect.out" &&
   grep -qF "overlay 3 $ATT: adds LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT (causal_attention_forward, causal_attention_backward)" "$TMP/inspect.out"; then
  pass "inspect shows what each overlay adds"
else
  fail "inspect shows what each overlay adds" "$TMP/inspect.out"
fi

NONE="no loaded backend or overlay provides it (backend $CPU; overlays: none)"
config no_lin_proj "$CPU" 'projections: "fused_linear"' "[]" fp32 relu true
refused "projections fused_linear without the bit" \
  "model_algo.projections fused_linear needs LITNICE_BACKEND_FUSED_LINEAR; $NONE" no_lin_proj
config no_lin_ffn "$CPU" 'ffn_linear: "fused_linear"' "[]" fp32 relu true
refused "ffn_linear fused_linear without the bit" \
  "model_algo.ffn_linear fused_linear needs LITNICE_BACKEND_FUSED_LINEAR; $NONE" no_lin_ffn
config no_lin_preset "$CPU" "$PORTABLE" "[]" fp32 relu true
refused "preset portable_fused without the bit" \
  "model_algo.preset portable_fused needs LITNICE_BACKEND_FUSED_LINEAR; $NONE" no_lin_preset
config no_gelu "$CPU" 'ffn_linear: "fused_linear"' "[\"$LIN\"]" fp32 gelu_tanh true
refused "GELU ffn_linear fused_linear with LITNICE_BACKEND_FUSED_LINEAR only" \
  "model_algo.ffn_linear fused_linear (model.activation gelu_tanh) needs LITNICE_BACKEND_FUSED_LINEAR_GELU; no loaded backend or overlay provides it (backend $CPU; overlays: $LIN)" \
  no_gelu

# --- CUDA backend: the overlays on device tensors, through host copies
if [ -z "$CUDA" ]; then
  skip "CUDA backend: fp32 portable_fused, bf16_mixed cudnn_flash and max_fused (no CUDA backend)"
else
  config cuda_gelu_composed "$CUDA" "$COMPOSED" "[]" fp32 gelu_tanh true
  config cuda_gelu_fused "$CUDA" "$PORTABLE" "[\"$LIN\", \"$GELU\"]" fp32 gelu_tanh true
  same_logits "cuda fp32 gelu_tanh portable_fused = composed" \
    cuda_gelu_composed cuda_gelu_fused "$TOL" lin gelu

  config cuda_bf16_composed "$CUDA" "$COMPOSED" "[]" bf16_mixed gelu_tanh true
  config cuda_bf16_flash "$CUDA" 'attention: "cudnn_flash"' "[\"$ATT\"]" bf16_mixed gelu_tanh true
  config cuda_bf16_max "$CUDA" 'preset: "max_fused"' "$ALL" bf16_mixed gelu_tanh true
  same_logits "cuda bf16_mixed cudnn_flash ~ composed" cuda_bf16_composed cuda_bf16_flash \
    "rel:$BF16_REL" att
  same_logits "cuda bf16_mixed max_fused ~ composed" cuda_bf16_composed cuda_bf16_max \
    "rel:$BF16_REL" lin gelu att

  CKPT=train_cuda_bf16_composed config train_cuda_bf16_composed "$CUDA" "$COMPOSED" "[]" \
    bf16_mixed gelu_tanh true 1
  CKPT=train_cuda_bf16_max config train_cuda_bf16_max "$CUDA" 'preset: "max_fused"' "$ALL" \
    bf16_mixed gelu_tanh true 1
  same_training "train cuda bf16_mixed max_fused vs composed" \
    train_cuda_bf16_composed train_cuda_bf16_max "$BF16_LOSS_TOL" 1 lin gelu att

  CUDA_NONE="no loaded backend or overlay provides it (backend $CUDA; overlays: none)"
  config cuda_no_att "$CUDA" 'attention: "cudnn_flash"' "[]" bf16_mixed relu true
  refused "cudnn_flash without the bit" \
    "model_algo.attention cudnn_flash needs LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT; $CUDA_NONE" \
    cuda_no_att
  config cuda_no_max "$CUDA" 'preset: "max_fused"' "[]" bf16_mixed relu true
  refused "preset max_fused without the bits" \
    "model_algo.preset max_fused needs LITNICE_BACKEND_FUSED_" cuda_no_max
fi

if [ "$failures" -ne 0 ]; then
  echo "$failures check(s) failed"
  exit 1
fi
echo "all fused-ops reference checks passed"
