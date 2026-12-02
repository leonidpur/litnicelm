#!/bin/bash
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

# model.activation and ReLU regression, end to end:
#
# A. Activation in the checkpoint (self-contained corpus, CPU backend): a
#    gelu_tanh model trains and is written as format version 8 with
#    reserved = 1; the same model under relu is version 7 with reserved = 0;
#    the gelu_tanh checkpoint loads under its own config and fails to load
#    under a relu config with "model.activation file=gelu_tanh config=relu".
#
# B. ReLU bitwise against the pre-GELU baseline (tests/golden/
#    relu_regression.txt, recorded with the build of commit af06e9c):
#    - conf/char_book_abcdef_cpu.yaml as shipped (library and outputs
#      redirected), 10 epochs on the CPU plugin: the same epoch losses and a
#      byte-identical final checkpoint (weights, AdamW moments, step and
#      convergence state, so every loss it records);
#    - CUDA training is not run-to-run deterministic (atomics in the loss,
#      embedding-gradient and norm kernels), even at the baseline, so on
#      CUDA the check is the forward pass: that checkpoint loaded under
#      conf/char_book_abcdef_cuda.yaml (fused_inplace attention) in fp32 and
#      bf16_mixed, and under the portable_fused and max_fused presets: top-5
#      logits (6 decimals) for three prompts and 40 greedy characters,
#      identical to the baseline. (The baseline's CUDA config used the
#      inplace_fused_bias_relu FFN; FeedForward gives the same values here:
#      prompts shorter than max_seq_len and decode steps are strided views of
#      the FFN buffers, which take Ops' GEMM + kernel path, not cuBLASLt.)
#    The public configs read ${LITNICELM_WORK_ROOT}/synthetic/syntetic1.txt:
#    it is copied from <corpus root> into a work root under <tmp dir>, which
#    part B runs in (nothing is written to <corpus root>). The golden values
#    hold only for the platform they were recorded on (CPU, compiler, build
#    type and flags, GPU, cuBLASLt); elsewhere, or without the corpus, part
#    B is skipped.
#
# Exit 0 when every part that ran passed, 77 (ctest: skipped) when none
# ran.
#
# Usage: relu_regression.sh <litnicelm> <CPU plugin .so> <CUDA plugin .so or "">
#                           <golden file> <tmp dir> <build fingerprint>
#                           <corpus root>
#   RECORD=1 writes part B's golden file instead of comparing (run with the
#   baseline build).
set -u
BIN=$1
CPU=$2
CUDA=$3
GOLDEN=$4
TMP=$5
BUILD_FINGERPRINT=$6
CORPUS_ROOT=$7
REPO=$(cd "$(dirname "$0")/.." && pwd)
export LITNICELM_LOG_CONFIG=${LITNICELM_LOG_CONFIG:-$REPO/conf/logging.yaml}
rm -rf "$TMP"
mkdir -p "$TMP"
FAILS=0
RAN=0
fail() { echo "[FAIL] $1"; [ -n "${2:-}" ] && tail -5 "$2"; FAILS=$((FAILS + 1)); }
pass() { echo "[PASS] $1"; }

# The header's format version and reserved field (bytes 4 and 92).
header() { python3 -c "import struct,sys
b=open(sys.argv[1],'rb').read(96)
print(struct.unpack('<I',b[4:8])[0], struct.unpack('<I',b[92:96])[0])" "$1"; }

# --- A. activation in the checkpoint
part_a() {
  local dir=$TMP/a
  mkdir -p "$dir"
  python3 - "$dir/corpus.txt" <<'EOF'
import random, sys
r = random.Random(3)
words = "pale moonlight drifts across frozen valleys near the old mill".split()
open(sys.argv[1], "w").write(" ".join(r.choice(words) for _ in range(3000)) + "\n")
EOF
  # config <name> <activation>
  config() {
    cat > "$dir/$1.yaml" <<EOF
conf:
  version: "1"
transformer_layers: 0
parameter_bytes: 0
optimizer_bytes: 0
arena_alignment: 64
max_steps: 1
backend:
  library: "$CPU"
tokenizer:
  type: "only_seen_chars"
  target_vocab_size: 128
  training_corpus: "$dir/corpus.txt"
  inter_file_boundary: ""
  artifacts_dir: "$dir/tokenizer"
  bpe_vocab_file: ""
  bpe_merges_file: ""
  bpe_validation_num_threads: 1
  bpe_validation_sample_rate: 1
  run_validation: true
tokenization:
  input_corpus: "$dir/corpus.txt"
  output_binary: "$dir/corpus.bin"
  chunk_size_mb: 1
memory:
  alignment_bytes: 64
model:
  n_layers: 1
  n_heads: 2
  d_model: 32
  d_ff: 128
  max_seq_len: 16
  activation: "$2"
model_algo:
  preset: "portable_fused"
training:
  learning_rate: 0.003
  beta1: 0.9
  beta2: 0.999
  eps: 0.00000001
  weight_decay: 0.0
  incremental: false
  dry_run: false
  num_epochs_train: 1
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
  model_file_latest: "$dir/gelu_tanh_latest.ckpt"
  model_file_best: "$dir/gelu_tanh_best.ckpt"
  journal_file: "$dir/$1_journal.txt"
inference:
  prompt: "pale moon"
  max_new: 16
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
EOF
  }
  config gelu gelu_tanh
  config relu relu
  if ! "$BIN" tokenizer_training --config "$dir/gelu.yaml" > "$dir/tok.out" 2>&1 ||
     ! "$BIN" encode --config "$dir/gelu.yaml" > "$dir/encode.out" 2>&1; then
    fail "A: tokenizer/encode" "$dir/encode.out"
    return
  fi
  RAN=$((RAN + 1))
  if ! "$BIN" train --config "$dir/gelu.yaml" --epochs 1 > "$dir/gelu.train" 2>&1; then
    fail "A: gelu_tanh training exit" "$dir/gelu.train"
    return
  fi
  local h
  h=$(header "$dir/gelu_tanh_latest.ckpt")
  [ "$h" = "8 1" ] && pass "A: gelu_tanh checkpoint is format v8, reserved 1" ||
    fail "A: gelu_tanh checkpoint header (version reserved) = $h, want 8 1"
  if "$BIN" infer --config "$dir/gelu.yaml" > "$dir/gelu.infer" 2>&1; then
    pass "A: gelu_tanh checkpoint loads under model.activation gelu_tanh"
  else
    fail "A: gelu_tanh checkpoint under gelu_tanh" "$dir/gelu.infer"
  fi
  # relu.yaml points at the same (gelu_tanh) checkpoint.
  if "$BIN" infer --config "$dir/relu.yaml" > "$dir/relu.infer" 2>&1; then
    fail "A: gelu_tanh checkpoint loaded under model.activation relu" "$dir/relu.infer"
  elif grep -q "model.activation file=gelu_tanh config=relu" "$dir/relu.infer"; then
    pass "A: gelu_tanh checkpoint refused under model.activation relu"
  else
    fail "A: refusal under relu without the activation mismatch message" "$dir/relu.infer"
  fi
  sed -i "s#gelu_tanh_\(latest\|best\)#relu_\1#" "$dir/relu.yaml"
  if "$BIN" train --config "$dir/relu.yaml" --epochs 1 > "$dir/relu.train" 2>&1; then
    h=$(header "$dir/relu_latest.ckpt")
    [ "$h" = "7 0" ] && pass "A: relu checkpoint is format v7, reserved 0" ||
      fail "A: relu checkpoint header (version reserved) = $h, want 7 0"
  else
    fail "A: relu training exit" "$dir/relu.train"
  fi
}

# --- B. ReLU bitwise against the baseline
platform() {
  local gpu="none" lt="none"
  if [ -n "$CUDA" ] && command -v nvidia-smi > /dev/null; then
    gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    lt=$(basename "$(readlink -f "$(ldd "$CUDA" | awk '/libcublasLt/ {print $3}')")")
  fi
  echo "$BUILD_FINGERPRINT | $(uname -m) | gpu $gpu | $lt"
}

# Redirects a public config's library and outputs into dir.
public_config() {
  sed -e "s#^\(  library: \).*#\1\"$2\"#" \
      -e "s#\${LITNICELM_WORK_ROOT}/synthetic/checkpoints/[a-z0-9_]*_\(latest\|best\)\.ckpt#$3/public_\1.ckpt#" \
      -e "s#journal_file: .*#journal_file: \"$3/journal.txt\"#" \
      -e "s#artifacts_dir: .*#artifacts_dir: \"$3/tokenizer\"#" \
      -e "s#output_binary: .*#output_binary: \"$3/corpus.bin\"#" "$1"
}

# inspect for three prompts and greedy inference: the forward's output.
forward_record() {
  # Prompts from the corpus's alphabet (a-f, k, m, n, space).
  for p in "a b c " "e d f d f e" "k m n n k"; do
    "$BIN" inspect --config "$1" --prompt "$p" 2>&1 | sed -n '/^Prompt=/,$p'
  done
  "$BIN" infer --config "$1" --prompt "n m k m " --max_new 40 --temp 0 2>&1 | tail -1
}

part_b() {
  local dir=$TMP/b
  mkdir -p "$dir"
  if [ ! -f "$CORPUS_ROOT/synthetic/syntetic1.txt" ]; then
    echo "[SKIP] B: no corpus $CORPUS_ROOT/synthetic/syntetic1.txt"
    return
  fi
  mkdir -p "$dir/root/synthetic"
  cp "$CORPUS_ROOT/synthetic/syntetic1.txt" "$dir/root/synthetic/"
  export LITNICELM_WORK_ROOT=$dir/root
  local here
  here=$(platform)
  if [ "${RECORD:-0}" != 1 ]; then
    local recorded
    recorded=$(sed -n 's/^platform //p' "$GOLDEN")
    if [ "$recorded" != "$here" ]; then
      echo "[SKIP] B: golden recorded on '$recorded', this is '$here'"
      return
    fi
  fi
  RAN=$((RAN + 1))
  local out=$dir/record.txt
  echo "platform $here" > "$out"
  public_config "$REPO/conf/char_book_abcdef_cpu.yaml" "$CPU" "$dir" > "$dir/cpu.yaml"
  if ! "$BIN" tokenizer_training --config "$dir/cpu.yaml" > "$dir/tok.out" 2>&1 ||
     ! "$BIN" encode --config "$dir/cpu.yaml" > "$dir/encode.out" 2>&1 ||
     ! "$BIN" train --config "$dir/cpu.yaml" --incremental=false --epochs 10 \
         > "$dir/cpu.train" 2>&1; then
    fail "B: public CPU config run" "$dir/cpu.train"
    return
  fi
  grep "New best train loss" "$dir/cpu.train" | sed 's/^/cpu /' >> "$out"
  echo "cpu checkpoint $(sha256sum < "$dir/public_latest.ckpt" | cut -c1-64)" >> "$out"
  if [ -n "$CUDA" ]; then
    public_config "$REPO/conf/char_book_abcdef_cuda.yaml" "$CUDA" "$dir" > "$dir/cuda_fp32.yaml"
    sed 's/^precision: .*//; s/^conf:/precision: bf16_mixed\nconf:/' "$dir/cuda_fp32.yaml" \
      > "$dir/cuda_bf16_mixed.yaml"
    for preset in portable_fused max_fused; do
      sed -e "s/^  attention: .*/  preset: \"$preset\"/" \
        "$dir/cuda_bf16_mixed.yaml" > "$dir/cuda_$preset.yaml"
    done
    for c in cuda_fp32 cuda_bf16_mixed cuda_portable_fused cuda_max_fused; do
      forward_record "$dir/$c.yaml" | sed "s/^/$c /" >> "$out"
    done
  fi
  if [ "${RECORD:-0}" = 1 ]; then
    cp "$out" "$GOLDEN"
    echo "[RECORD] B: wrote $GOLDEN ($(wc -l < "$GOLDEN") lines)"
    return
  fi
  if diff "$GOLDEN" "$out" > "$dir/diff.txt"; then
    pass "B: public CPU config: epoch losses and checkpoint byte-identical to the baseline"
    [ -n "$CUDA" ] && pass "B: CUDA forward (fp32, bf16_mixed, portable_fused, max_fused) identical to the baseline"
  else
    fail "B: differs from the baseline (see $dir/diff.txt)" "$dir/diff.txt"
  fi
}

[ "${RECORD:-0}" = 1 ] || part_a
part_b

if [ $FAILS -gt 0 ]; then
  echo "relu_regression: $FAILS failure(s)"
  exit 1
fi
if [ $RAN -eq 0 ]; then
  echo "relu_regression: nothing ran"
  exit 77
fi
echo "relu_regression: all parts that ran passed"
exit 0
