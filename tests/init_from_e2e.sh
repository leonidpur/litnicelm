#!/bin/bash
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

# checkpoint.source (train init_from_*) end to end.
#
# A tiny character model S is trained for 2 epochs. Then:
#   - zero steps: train resave_init_from of a run T with checkpoint.source = S
#     writes a checkpoint whose parameter payload is byte-identical to S's,
#     whose AdamW payload is all zero, with step 0, epoch 0 and an empty
#     convergence state, and whose .run sidecar records S (path and sha256)
#     as its parent; the log names S and its sha256 (= sha256sum S); T's
#     latest is not written;
#   - mismatches: with one of model.n_layers, n_heads, d_model, d_ff,
#     max_seq_len, vocab_size, activation, model_algo.position_encoding or
#     the tokenizer (same vocab size, other artifacts: .tokfp differs)
#     changed, train init_from_new exits non-zero, names the field and
#     writes no checkpoint; a source without a .tokfp sidecar is refused;
#   - init_from, then resume: T starts from S (train init_from_new, step 0 to
#     1 epoch) and stops after epoch 1; train resume (checkpoint.source still
#     set, matching the lineage) resumes T's own checkpoint at that step, does
#     not load S again, logs the lineage and ends at the step an
#     uninterrupted 2-epoch run ends at; the lineage is carried forward to
#     every later save. train init_from_new refuses a run whose latest
#     exists, instead of restarting it from S;
#   - same file: checkpoint.source = T's latest, T's best, or a symlink to
#     T's latest is refused, by init_from_new and init_from_overwrite;
#   - S's sha256 is the same at the end as at the start.
# The other modes' exit conditions are in train_modes_e2e.sh.
#
# Usage: init_from_e2e.sh <litnicelm> <backend plugin .so> <tmp dir>
# (the CUDA plugin when built, else the CPU one).
set -u
BIN=$1
PLUGIN=$2
TMP=$3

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
text = ("a quick brown fox jumps over seven lazy dogs while twelve wizards box "
        "nimbly near the old mill. pale moonlight drifts across frozen valleys. ")
open(f"{tmp}/corpus.txt", "w").write(text * 64)
# "z" spelled "Z": another only_seen_chars tokenizer with the same vocab size.
open(f"{tmp}/corpus2.txt", "w").write(text.replace("z", "Z") * 64)
EOF

# config <name> [key=value ...]: the base config with overrides of
# N_LAYERS N_HEADS D_MODEL D_FF MAX_SEQ VOCAB ACT POS TOKDIR INIT (the
# checkpoint.source; empty: none).
config() {
  local name=$1
  shift
  local N_LAYERS=1 N_HEADS=2 D_MODEL=32 D_FF=64 MAX_SEQ=16 VOCAB=128 ACT=relu POS=rope
  local TOKDIR="$TMP/tokenizer" INIT="" CORPUS="$TMP/corpus.txt"
  local kv
  for kv in "$@"; do
    local "$kv"
  done
  cat > "$TMP/$name.yaml" <<EOF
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
  target_vocab_size: $VOCAB
  training_corpus: "$CORPUS"
  inter_file_boundary: ""
  artifacts_dir: "$TOKDIR"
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
  n_layers: $N_LAYERS
  n_heads: $N_HEADS
  d_model: $D_MODEL
  d_ff: $D_FF
  max_seq_len: $MAX_SEQ
  activation: "$ACT"
model_algo:
  attention: "unfused"
  position_encoding: "$POS"
training:
  learning_rate: 0.005
  lr_schedule: "cosine"
  min_lr_ratio: 0.1
  warmup_steps: 2
  beta1: 0.9
  beta2: 0.999
  eps: 0.00000001
  weight_decay: 0.0
  num_epochs_train: 2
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
  journal_file: "$TMP/$name/journal.txt"
checkpoint:
  source: "$INIT"
  latest: "$TMP/$name/latest.ckpt"
  best: "$TMP/$name/best.ckpt"
inference:
  prompt: "quiet"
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

# compare_init <source> <resaved>: parameters equal, AdamW zero, step 0,
# epoch 0, a fresh convergence state (no best, no stop, no epochs counted)
# (v7 header: step at 80, epoch at 88, data_bytes at 96, adam_bytes at 104,
# convergence 112..136; payloads from 152).
compare_init() {
  python3 - "$1" "$2" <<'EOF'
import struct, sys
src, out = (open(p, "rb").read() for p in sys.argv[1:3])
def parts(b):
    data, adam = struct.unpack_from("<QQ", b, 96)
    step, = struct.unpack_from("<Q", b, 80)
    epoch, = struct.unpack_from("<I", b, 88)
    return (b[152:152 + data], b[152 + data:152 + data + adam], step, epoch,
            struct.unpack_from("<ffIIII", b, 112))
sp, sa, _, _, _ = parts(src)
op, oa, step, epoch, conv = parts(out)
problems = []
if sp != op: problems.append("parameter payload differs")
if len(oa) != len(sa) or any(oa): problems.append("AdamW payload not all zero")
if step or epoch: problems.append(f"step {step}, epoch {epoch}")
best_loss, last_loss, best_epoch, without, flags, stop_reason = conv
if best_epoch or without or stop_reason or flags & 0b11 or last_loss != -1.0:
    problems.append(f"convergence state not fresh: {conv}")
if src[:80] != out[:80]: problems.append("model header differs")
if problems:
    sys.exit("; ".join(problems))
print(f"{len(op)} parameter bytes identical, {len(oa)} AdamW bytes zero")
EOF
}

config S
if ! "$BIN" tokenizer_training --config "$TMP/S.yaml" > "$TMP/tok.out" 2>&1 ||
   ! "$BIN" encode --config "$TMP/S.yaml" > "$TMP/encode.out" 2>&1; then
  fail "tokenizer training and encoding" "$TMP/tok.out" "$TMP/encode.out"
  exit 1
fi
if ! "$BIN" train fresh_new --config "$TMP/S.yaml" > "$TMP/S.out" 2>&1; then
  fail "training the source" "$TMP/S.out"
  exit 1
fi
SRC="$TMP/S/latest.ckpt"
SRC_SHA=$(sha256sum "$SRC" | cut -d' ' -f1)
STEPS_2=$(sed -nE 's/.*Saved latest: .*\(epoch 2, step ([0-9]+),.*/\1/p' "$TMP/S.out" | tail -1)
STEPS_1=$(sed -nE 's/.*Saved latest: .*\(epoch 1, step ([0-9]+),.*/\1/p' "$TMP/S.out" | tail -1)
pass "source trained (2 epochs, $STEPS_2 steps)"

# 1. Zero steps.
config T0 INIT="$SRC"
if ! "$BIN" train resave_init_from --config "$TMP/T0.yaml" --resave "$TMP/T0.resaved" > "$TMP/T0.out" 2>&1; then
  fail "train resave_init_from exits 0" "$TMP/T0.out"
elif ! msg=$(compare_init "$SRC" "$TMP/T0.resaved" 2>&1); then
  fail "init + 0 steps: $msg" "$TMP/T0.out"
elif ! grep -q "Initialized weights from init_from $SRC (sha256 $SRC_SHA)" "$TMP/T0.out"; then
  fail "log does not name the source and its sha256 $SRC_SHA" "$TMP/T0.out"
elif ! grep -qx "lineage.0.path=$SRC" "$TMP/T0.resaved.run" ||
     ! grep -qx "lineage.0.sha256=$SRC_SHA" "$TMP/T0.resaved.run" ||
     ! grep -qx "lineage.0.run_name=S" "$TMP/T0.resaved.run" ||
     ! grep -qx "run_name=T0" "$TMP/T0.resaved.run"; then
  fail "the resaved sidecar does not record run T0 with parent S ($SRC, $SRC_SHA)" "$TMP/T0.resaved.run"
elif [ -e "$TMP/T0/latest.ckpt" ] || [ -e "$TMP/T0/best.ckpt" ]; then
  fail "train resave_init_from wrote the run's latest or best checkpoint" "$TMP/T0.out"
else
  pass "init + 0 steps: $msg; log shows sha256; sidecar records the parent"
fi

# 2. Mismatches.
config TOK2 TOKDIR="$TMP/tokenizer2" CORPUS="$TMP/corpus2.txt"
"$BIN" tokenizer_training --config "$TMP/TOK2.yaml" > "$TMP/tok2.out" 2>&1 ||
  fail "second tokenizer" "$TMP/tok2.out"
check_refused() {  # <label> <expected text> <overrides...>
  local label=$1 want=$2
  shift 2
  config "M_$label" INIT="$SRC" "$@"
  if "$BIN" train init_from_new --config "$TMP/M_$label.yaml" > "$TMP/M_$label.out" 2>&1; then
    fail "$label mismatch accepted" "$TMP/M_$label.out"
  elif ! grep -q "init_from refused" "$TMP/M_$label.out" ||
       ! grep -qF "$want" "$TMP/M_$label.out"; then
    fail "$label mismatch: no 'init_from refused ... $want'" "$TMP/M_$label.out"
  elif [ -e "$TMP/M_$label/latest.ckpt" ]; then
    fail "$label mismatch wrote a checkpoint" "$TMP/M_$label.out"
  else
    pass "$label mismatch refused ($want)"
  fi
}
check_refused n_layers "model.n_layers" N_LAYERS=2
check_refused n_heads "model.n_heads" N_HEADS=4
check_refused d_model "model.d_model" D_MODEL=64
check_refused d_ff "model.d_ff" D_FF=128
check_refused max_seq_len "model.max_seq_len" MAX_SEQ=32
check_refused vocab_size "model.vocab_size" VOCAB=96
check_refused activation "activation" ACT=gelu_tanh
check_refused position_encoding "position_encoding" POS=learned
vocab_len() { python3 -c 'import json, sys; print(len(json.load(open(sys.argv[1]))["vocab"]))' "$1"; }
if [ "$(vocab_len "$TMP/tokenizer2/char_seen.json")" != "$(vocab_len "$TMP/tokenizer/char_seen.json")" ]; then
  fail "the second tokenizer's vocab size differs; the tokenizer check would not be isolated" \
    "$TMP/tokenizer2/char_seen.json"
fi
check_refused tokenizer "tokenizer fingerprint mismatch" TOKDIR="$TMP/tokenizer2" CORPUS="$TMP/corpus2.txt"

cp "$SRC" "$TMP/nosidecar.ckpt"
config M_nosidecar INIT="$TMP/nosidecar.ckpt"
if "$BIN" train init_from_new --config "$TMP/M_nosidecar.yaml" > "$TMP/M_nosidecar.out" 2>&1 ||
   ! grep -q "no tokenizer fingerprint" "$TMP/M_nosidecar.out"; then
  fail "source without .tokfp not refused" "$TMP/M_nosidecar.out"
else
  pass "source without .tokfp refused"
fi

# 3. init_from, then resume.
config T INIT="$SRC"
"$BIN" train init_from_new --config "$TMP/T.yaml" --stop_after_epoch 1 > "$TMP/T_leg1.out" 2>&1
leg1_step=$(sed -nE 's/.*Saved latest: .*\(epoch 1, step ([0-9]+),.*/\1/p' "$TMP/T_leg1.out" | tail -1)
if ! grep -q "Initialized weights from init_from $SRC" "$TMP/T_leg1.out" ||
   ! grep -q "Training epochs 1-2, starting at step 0" "$TMP/T_leg1.out" ||
   [ "$leg1_step" != "$STEPS_1" ]; then
  fail "train init_from_new: init_from applied from step 0 to step $STEPS_1" "$TMP/T_leg1.out"
else
  pass "train init_from_new: init_from applied, epoch 1 ends at step $leg1_step"
fi
"$BIN" train resume --config "$TMP/T.yaml" > "$TMP/T_leg2.out" 2>&1
leg2_step=$(sed -nE 's/.*Saved latest: .*\(epoch 2, step ([0-9]+),.*/\1/p' "$TMP/T_leg2.out" | tail -1)
if ! grep -q "Resumed at Step \[$leg1_step/" "$TMP/T_leg2.out" ||
   ! grep -qF "Lineage: $TMP/T/latest.ckpt: S ($SRC, sha256 $SRC_SHA)" "$TMP/T_leg2.out" ||
   grep -q "Initialized weights from init_from" "$TMP/T_leg2.out" ||
   [ "$leg2_step" != "$STEPS_2" ]; then
  fail "train resume continues its own checkpoint at step $leg1_step and ends at $STEPS_2" "$TMP/T_leg2.out"
else
  pass "train resume resumed at step $leg1_step (S not loaded, lineage logged), ended at step $leg2_step"
fi
if grep -qx "lineage.0.path=$SRC" "$TMP/T/latest.ckpt.run" &&
   grep -qx "lineage.0.sha256=$SRC_SHA" "$TMP/T/latest.ckpt.run" &&
   grep -qx "lineage.0.path=$SRC" "$TMP/T/best.ckpt.run"; then
  pass "the lineage is carried forward through the resume (latest and best)"
else
  fail "the lineage was not carried forward through the resume" "$TMP/T/latest.ckpt.run" "$TMP/T/best.ckpt.run"
fi
cp "$TMP/T/latest.ckpt" "$TMP/T_latest.before"
if "$BIN" train init_from_new --config "$TMP/T.yaml" > "$TMP/T_again.out" 2>&1 ||
   ! grep -q "starts a new run, but checkpoint.latest $TMP/T/latest.ckpt exists" "$TMP/T_again.out" ||
   ! cmp -s "$TMP/T/latest.ckpt" "$TMP/T_latest.before"; then
  fail "train init_from_new over the run's own latest not refused" "$TMP/T_again.out"
else
  pass "train init_from_new refuses a run whose latest exists, which stays untouched"
fi

# 4. Same file.
# init_from_new and init_from_overwrite of a run whose paths are T's own.
same_refused() {  # <label> <checkpoint.source> <expected text>
  config Tn INIT="$2"
  sed -i "s#$TMP/Tn/\(latest\|best\)#$TMP/T/\1#" "$TMP/Tn.yaml"
  local mode
  for mode in init_from_new init_from_overwrite; do
    if "$BIN" train $mode --config "$TMP/Tn.yaml" > "$TMP/same_$1_$mode.out" 2>&1 ||
       ! grep -qF "$3" "$TMP/same_$1_$mode.out"; then
      fail "$mode: checkpoint.source = $1 not refused" "$TMP/same_$1_$mode.out"
    else
      pass "$mode: checkpoint.source = $1 refused"
    fi
  done
}
ln -s "$TMP/T/latest.ckpt" "$TMP/link.ckpt"
same_refused "own latest" "$TMP/T/latest.ckpt" "this run's own latest checkpoint"
same_refused "own best" "$TMP/T/best.ckpt" "this run's own best checkpoint"
same_refused "symlink to own latest" "$TMP/link.ckpt" "this run's own latest checkpoint"
if cmp -s "$TMP/T/latest.ckpt" "$TMP/T_latest.before"; then
  pass "refused runs left the run's own checkpoint untouched"
else
  fail "a refused run changed $TMP/T/latest.ckpt"
fi

# 5. The source is never written.
if [ "$(sha256sum "$SRC" | cut -d' ' -f1)" == "$SRC_SHA" ]; then
  pass "source sha256 unchanged"
else
  fail "source checkpoint changed"
fi

if [ $failures -ne 0 ]; then
  echo "$failures check(s) failed"
  exit 1
fi
echo "all init_from checks passed"
