#!/bin/bash
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

# The train modes' exit conditions end to end (no mode falls back to another):
#   - fresh_new / init_from_new refuse when checkpoint.latest or best exists,
#     and leave it untouched;
#   - fresh_overwrite / init_from_overwrite replace the run's own files
#     (.run sidecar naming this run, in the current or the one-line legacy
#     format), and refuse files owned by another run or with no or an
#     unparsable sidecar;
#   - resume exits when checkpoint.latest is missing or unreadable (no
#     fresh start), when checkpoint.source is set but the checkpoint records
#     no lineage, and when the source path or sha256 differs from the
#     lineage; a two-step lineage (S -> T -> U) is recorded and logged;
#   - resave_resume / resave_init_from: --resave required, refused when the
#     path exists or is the run's latest, best or source; resave_resume
#     copies the lineage into the resaved sidecar;
#   - dry_run writes no checkpoint or sidecar, and leaves existing ones
#     untouched;
#   - checkpoint.source with fresh_* or dry_run, and init_from_* without it,
#     are errors;
#   - removed flags (--incremental, --no-incremental, --incremental=,
#     --resave_checkpoint, the dry_run command), a missing or unknown mode,
#     and removed keys (training.incremental, training.dry_run,
#     training.init_from, paths.model_file_latest, paths.model_file_best)
#     are errors naming the replacement.
#
# Usage: train_modes_e2e.sh <litnicelm> <backend plugin .so> <tmp dir>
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
text = ("a quick brown fox jumps over seven lazy dogs while twelve wizards box "
        "nimbly near the old mill. pale moonlight drifts across frozen valleys. ")
open(f"{sys.argv[1]}/corpus.txt", "w").write(text * 16)
EOF

# config <name> [SOURCE=…] [DIR=…] [EXTRA_TRAINING=…] [EXTRA_PATHS=…]: a
# 1-epoch run named <name> (the run name is the file's stem) whose
# checkpoints are $TMP/<DIR>/{latest,best}.ckpt (DIR defaults to name).
config() {
  local name=$1
  shift
  local SOURCE="" DIR=$name EXTRA_TRAINING="" EXTRA_PATHS=""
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
  beta1: 0.9
  beta2: 0.999
  eps: 0.00000001
  weight_decay: 0.0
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
$EXTRA_TRAINING
paths:
  journal_file: "$TMP/$DIR/journal.txt"
$EXTRA_PATHS
checkpoint:
  source: "$SOURCE"
  latest: "$TMP/$DIR/latest.ckpt"
  best: "$TMP/$DIR/best.ckpt"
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

# run <label> <args...>: runs the binary into $TMP/<label>.out; sets OUT.
run() {
  OUT="$TMP/$1.out"
  shift
  "$BIN" "$@" > "$OUT" 2>&1
}
# expect_ok <label> <args...>
expect_ok() {
  local label=$1
  if run "$@"; then
    return 0
  fi
  fail "$label: exit non-zero" "$OUT"
  return 1
}
# expect_refused <label> <expected text> <args...>: exits non-zero and the
# output contains the text.
expect_refused() {
  local label=$1 want=$2
  shift 2
  if run "$label" "$@"; then
    fail "$label: exit 0, expected a refusal" "$OUT"
    return 1
  fi
  if ! grep -qF -- "$want" "$OUT"; then
    fail "$label: refused without \"$want\"" "$OUT"
    return 1
  fi
  return 0
}
sums() { sha256sum "$@" 2>/dev/null | cut -d' ' -f1 | tr '\n' ' '; }
files_of() { ls "$TMP/$1" 2>/dev/null | grep -E '\.ckpt' | tr '\n' ' '; }

config R
if ! "$BIN" tokenizer_training --config "$TMP/R.yaml" > "$TMP/tok.out" 2>&1 ||
   ! "$BIN" encode --config "$TMP/R.yaml" > "$TMP/encode.out" 2>&1; then
  fail "tokenizer training and encoding" "$TMP/tok.out" "$TMP/encode.out"
  exit 1
fi

# --- CLI and config: removed and missing
for flag in --incremental --no-incremental --incremental=true; do
  expect_refused "flag$flag" "choose the mode on the command line" \
    train resume --config "$TMP/R.yaml" "$flag" &&
    pass "$flag refused, naming train resume"
done
expect_refused flag_resave_checkpoint "train resave_resume|resave_init_from" \
  train resave_resume --config "$TMP/R.yaml" --resave_checkpoint "$TMP/x.ckpt" &&
  pass "--resave_checkpoint refused, naming --resave"
expect_refused flag_resave_checkpoint_eq "--resave <path>" \
  train resave_resume --config "$TMP/R.yaml" --resave_checkpoint="$TMP/x.ckpt" &&
  pass "--resave_checkpoint= refused, naming --resave"
for cmd in dry_run --dry_run; do
  expect_refused "cmd$cmd" "litnicelm train dry_run" "$cmd" --config "$TMP/R.yaml" &&
    pass "the $cmd command refused, naming train dry_run"
done
expect_refused no_command "litnicelm train <mode>" --config "$TMP/R.yaml" &&
  pass "no command: refused, listing the modes"
expect_refused no_mode "train needs a mode" train --config "$TMP/R.yaml" &&
  pass "train without a mode refused"
expect_refused bad_mode "is not a mode" train incremental --config "$TMP/R.yaml" &&
  pass "train with an unknown mode refused"
expect_refused resave_missing "requires --resave <path>" \
  train resave_resume --config "$TMP/R.yaml" && pass "resave_resume without --resave refused"
expect_refused resave_wrong_mode "--resave is only for" \
  train resume --config "$TMP/R.yaml" --resave "$TMP/x.ckpt" && pass "--resave with train resume refused"
expect_refused resave_epochs "trains nothing" \
  train resave_resume --config "$TMP/R.yaml" --resave "$TMP/x.ckpt" --epochs 2 &&
  pass "resave_resume with --epochs refused"

removed_key() {  # <label> <expected> <config overrides>
  local label=$1 want=$2
  shift 2
  config "K_$label" "$@"
  expect_refused "key_$label" "$want" train fresh_new --config "$TMP/K_$label.yaml" &&
    pass "removed key $label refused: $want"
}
removed_key incremental "training.incremental was removed: choose the mode on the command line" \
  EXTRA_TRAINING="  incremental: true"
removed_key dry_run "training.dry_run was removed: use \"litnicelm train dry_run" \
  EXTRA_TRAINING="  dry_run: false"
removed_key init_from "training.init_from was removed: use checkpoint.source" \
  EXTRA_TRAINING="  init_from: \"$TMP/S.ckpt\""
removed_key model_file_latest "paths.model_file_latest was removed: use checkpoint.latest" \
  EXTRA_PATHS="  model_file_latest: \"$TMP/K/l.ckpt\""
removed_key model_file_best "paths.model_file_best was removed: use checkpoint.best" \
  EXTRA_PATHS="  model_file_best: \"$TMP/K/b.ckpt\""

# --- fresh_new, fresh_overwrite
config N
expect_refused resume_missing "which does not exist; there is no fallback" \
  train resume --config "$TMP/N.yaml" &&
  { [ -z "$(files_of N)" ] && pass "resume without checkpoint.latest exits, writes nothing" ||
      fail "resume without checkpoint.latest wrote $(files_of N)"; }
expect_refused resave_resume_missing "which does not exist" \
  train resave_resume --config "$TMP/N.yaml" --resave "$TMP/N_resaved.ckpt" &&
  { [ ! -e "$TMP/N_resaved.ckpt" ] && pass "resave_resume without checkpoint.latest exits" ||
      fail "resave_resume without checkpoint.latest wrote the resave"; }

if expect_ok R_fresh train fresh_new --config "$TMP/R.yaml"; then
  if [ -f "$TMP/R/latest.ckpt" ] && [ -f "$TMP/R/best.ckpt" ] &&
     grep -qx "run_name=R" "$TMP/R/latest.ckpt.run" &&
     grep -qx "run_name=R" "$TMP/R/best.ckpt.run" &&
     ! grep -q "^lineage" "$TMP/R/latest.ckpt.run"; then
    pass "fresh_new writes latest and best, each sidecar naming run R, no lineage"
  else
    fail "fresh_new: latest/best or their run sidecars missing" "$OUT" "$TMP/R/latest.ckpt.run"
  fi
fi
before=$(sums "$TMP"/R/*.ckpt*)
expect_refused R_fresh_again "starts a new run, but checkpoint.latest" \
  train fresh_new --config "$TMP/R.yaml" &&
  { [ "$(sums "$TMP"/R/*.ckpt*)" = "$before" ] && pass "fresh_new refuses an existing run, untouched" ||
      fail "fresh_new refused, but changed R's files"; }

# deleted_all <dir>: the overwrite log line naming all six files of the run in
# <dir>: latest and best, each with its .tokfp and .run sidecars.
deleted_all() {
  local d=$TMP/$1
  echo "Replacing this run's files; deleted: $d/latest.ckpt, $d/latest.ckpt.tokfp, $d/latest.ckpt.run, $d/best.ckpt, $d/best.ckpt.tokfp, $d/best.ckpt.run"
}
if expect_ok R_overwrite train fresh_overwrite --config "$TMP/R.yaml"; then
  if grep -qF "$(deleted_all R)" "$OUT" &&
     grep -qx "run_name=R" "$TMP/R/latest.ckpt.run"; then
    pass "fresh_overwrite deletes latest, best and their .tokfp/.run, then saves anew"
  else
    fail "fresh_overwrite: not all six old files reported deleted, or no sidecar" "$OUT"
  fi
fi

# Q points at R's files.
config Q DIR=R
before=$(sums "$TMP"/R/*.ckpt*)
expect_refused Q_overwrite "belongs to run \"R\", not this run \"Q\"" \
  train fresh_overwrite --config "$TMP/Q.yaml" &&
  { [ "$(sums "$TMP"/R/*.ckpt*)" = "$before" ] && pass "fresh_overwrite refuses another run's files, untouched" ||
      fail "fresh_overwrite refused, but changed R's files"; }

# One-line sidecars written before lineage was recorded.
cp "$TMP/R/latest.ckpt.run" "$TMP/R_latest.run.saved"
cp "$TMP/R/best.ckpt.run" "$TMP/R_best.run.saved"
echo "20261201-101010-ab12_R" > "$TMP/R/latest.ckpt.run"
echo "20261201-101010-ab12_R" > "$TMP/R/best.ckpt.run"
expect_ok R_legacy_own train fresh_overwrite --config "$TMP/R.yaml" &&
  pass "a one-line sidecar naming run R is R's own"
echo "20261201-101010-ab12_other_run" > "$TMP/R/latest.ckpt.run"
expect_refused R_legacy_other "belongs to run \"other_run\"" \
  train fresh_overwrite --config "$TMP/R.yaml" &&
  pass "a one-line sidecar naming another run is refused (run name after the first _)"
echo "garbage-without-run-name" > "$TMP/R/latest.ckpt.run"
expect_refused R_unparsable "its owner is unknown" train fresh_overwrite --config "$TMP/R.yaml" &&
  pass "an unparsable sidecar is refused"
rm "$TMP/R/latest.ckpt.run"
expect_refused R_nosidecar "its owner is unknown" train fresh_overwrite --config "$TMP/R.yaml" &&
  pass "a missing sidecar is refused"
cp "$TMP/R_latest.run.saved" "$TMP/R/latest.ckpt.run"
cp "$TMP/R_best.run.saved" "$TMP/R/best.ckpt.run"

# --- checkpoint.source rules
SRC="$TMP/S.ckpt"
cp "$TMP/R/latest.ckpt" "$SRC"
cp "$TMP/R/latest.ckpt.tokfp" "$SRC.tokfp"
cp "$TMP/R/latest.ckpt.run" "$SRC.run"
SRC_SHA=$(sha256sum "$SRC" | cut -d' ' -f1)
config FS SOURCE="$SRC"
expect_refused fresh_with_source "starts from random weights, but checkpoint.source" \
  train fresh_new --config "$TMP/FS.yaml" && pass "fresh_new with checkpoint.source refused"
expect_refused dry_with_source "starts from random weights, but checkpoint.source" \
  train dry_run --config "$TMP/FS.yaml" && pass "dry_run with checkpoint.source refused"
expect_refused init_without_source "needs checkpoint.source" \
  train init_from_new --config "$TMP/N.yaml" && pass "init_from_new without checkpoint.source refused"

# --- init_from_overwrite: another run's files
config Q2 DIR=R SOURCE="$SRC"
before=$(sums "$TMP"/R/*.ckpt*)
expect_refused Q2_init_overwrite "belongs to run \"R\", not this run \"Q2\"" \
  train init_from_overwrite --config "$TMP/Q2.yaml" &&
  { [ "$(sums "$TMP"/R/*.ckpt*)" = "$before" ] &&
      pass "init_from_overwrite refuses another run's files, untouched" ||
      fail "init_from_overwrite refused, but changed R's files"; }

# --- lineage: T from S, U from T
config T SOURCE="$SRC"
expect_ok T_init train init_from_new --config "$TMP/T.yaml" &&
  { grep -qx "lineage.0.path=$SRC" "$TMP/T/latest.ckpt.run" &&
    grep -qx "lineage.0.sha256=$SRC_SHA" "$TMP/T/latest.ckpt.run" &&
    grep -qx "lineage.0.run_name=R" "$TMP/T/latest.ckpt.run" &&
      pass "init_from_new records the parent (path, sha256, run name)" ||
      fail "init_from_new: parent not recorded" "$TMP/T/latest.ckpt.run"; }
# A source that passes the checks but fails to load: nothing is deleted. The
# config is run T's (same stem), so ownership passes and the load decides.
echo "not a checkpoint" > "$TMP/broken.ckpt"
cp "$SRC.tokfp" "$TMP/broken.ckpt.tokfp"
mkdir -p "$TMP/broken"
sed "s#^  source: .*#  source: \"$TMP/broken.ckpt\"#" "$TMP/T.yaml" > "$TMP/broken/T.yaml"
before=$(sums "$TMP"/T/*.ckpt*)
expect_refused T_broken_source "init_from refused" \
  train init_from_overwrite --config "$TMP/broken/T.yaml" &&
  { [ "$(sums "$TMP"/T/*.ckpt*)" = "$before" ] &&
      pass "init_from_overwrite with a source that fails to load deletes nothing" ||
      fail "init_from_overwrite failed to load the source, but changed T's files"; }
expect_ok T_overwrite train init_from_overwrite --config "$TMP/T.yaml" &&
  { grep -qF "$(deleted_all T)" "$OUT" &&
    grep -qx "lineage.0.path=$SRC" "$TMP/T/latest.ckpt.run" &&
      pass "init_from_overwrite deletes latest, best and their .tokfp/.run, then saves anew" ||
      fail "init_from_overwrite: not all six old files reported deleted" "$OUT"; }
config U SOURCE="$TMP/T/latest.ckpt"
T_SHA=$(sha256sum "$TMP/T/latest.ckpt" | cut -d' ' -f1)
expect_ok U_init train init_from_new --config "$TMP/U.yaml" &&
  { grep -qx "lineage.0.run_name=T" "$TMP/U/latest.ckpt.run" &&
    grep -qx "lineage.1.path=$SRC" "$TMP/U/latest.ckpt.run" &&
      pass "a second init_from records the whole chain (T, then S)" ||
      fail "the chain U <- T <- S is not recorded" "$TMP/U/latest.ckpt.run"; }
expect_ok U_resume train resume --config "$TMP/U.yaml" --epochs 2 &&
  { grep -qF "Lineage: $TMP/U/latest.ckpt: T ($TMP/T/latest.ckpt, sha256 $T_SHA) <- R ($SRC, sha256 $SRC_SHA)" "$OUT" &&
    grep -qx "lineage.1.path=$SRC" "$TMP/U/latest.ckpt.run" &&
      pass "resume logs the lineage chain and carries it forward" ||
      fail "resume: lineage chain not logged or not carried forward" "$OUT"; }
rm -f "$TMP/U_resaved.ckpt"
expect_ok U_resave train resave_resume --config "$TMP/U.yaml" --resave "$TMP/U_resaved.ckpt" &&
  { cmp -s <(grep "^lineage" "$TMP/U/latest.ckpt.run") <(grep "^lineage" "$TMP/U_resaved.ckpt.run") &&
      pass "resave_resume copies the lineage into the resaved sidecar" ||
      fail "resave_resume: lineage not copied" "$TMP/U_resaved.ckpt.run"; }

# resume with a source that does not match the lineage
sed -i "s#source: \"$TMP/T/latest.ckpt\"#source: \"$SRC\"#" "$TMP/U.yaml"
expect_refused U_wrong_path "is not the source $TMP/T/latest.ckpt" \
  train resume --config "$TMP/U.yaml" --epochs 3 && pass "resume refuses another source path"
config V SOURCE="$TMP/S_copy.ckpt"
cp "$SRC" "$TMP/S_copy.ckpt"
cp "$SRC.tokfp" "$TMP/S_copy.ckpt.tokfp"
expect_ok V_init train init_from_new --config "$TMP/V.yaml"
cp "$TMP/U/latest.ckpt" "$TMP/S_copy.ckpt"
expect_refused V_wrong_sha "has sha256" train resume --config "$TMP/V.yaml" --epochs 2 &&
  pass "resume refuses a source whose sha256 changed"
config R_src DIR=R SOURCE="$SRC"
expect_refused R_no_lineage "records no lineage" train resume --config "$TMP/R_src.yaml" --epochs 2 &&
  grep -qF "remove checkpoint.source from the config to resume a checkpoint without lineage" "$OUT" &&
  pass "resume with checkpoint.source but no recorded lineage refused, naming the fix"

# --- resave path rules
expect_refused resave_exists "exists" \
  train resave_resume --config "$TMP/R.yaml" --resave "$SRC" && pass "resave to an existing file refused"
expect_refused resave_latest "is checkpoint.latest" \
  train resave_resume --config "$TMP/R.yaml" --resave "$TMP/R/latest.ckpt" &&
  pass "resave to checkpoint.latest refused"
expect_refused resave_best "is checkpoint.best" \
  train resave_resume --config "$TMP/R.yaml" --resave "$TMP/R/best.ckpt" &&
  pass "resave to checkpoint.best refused"
expect_refused resave_source "is checkpoint.source" \
  train resave_init_from --config "$TMP/T.yaml" --resave "$SRC" &&
  pass "resave to checkpoint.source refused"

# --- resume: unreadable latest
config B
mkdir -p "$TMP/B"
head -c 100 "$SRC" > "$TMP/B/latest.ckpt"
before=$(sums "$TMP/B/latest.ckpt")
expect_refused B_unreadable "there is no fallback to a fresh start" train resume --config "$TMP/B.yaml" &&
  { [ "$(sums "$TMP/B/latest.ckpt")" = "$before" ] && ! grep -q "Fresh initialization" "$OUT" &&
      [ ! -e "$TMP/B/best.ckpt" ] &&
      pass "resume exits on an unreadable latest, no fresh start, nothing written" ||
      fail "resume on an unreadable latest started fresh or wrote files" "$OUT"; }

# --- dry_run
config D
expect_ok D_dry train dry_run --config "$TMP/D.yaml" &&
  { [ -z "$(files_of D)" ] && pass "dry_run writes no checkpoint or sidecar" ||
      fail "dry_run wrote $(files_of D)" "$OUT"; }
before=$(sums "$TMP"/R/*.ckpt*)
expect_ok R_dry train dry_run --config "$TMP/R.yaml" --epochs 2 &&
  { [ "$(sums "$TMP"/R/*.ckpt*)" = "$before" ] && ! grep -q "Resuming from" "$OUT" &&
      pass "dry_run starts from random weights and leaves the run's files untouched" ||
      fail "dry_run resumed or changed R's files" "$OUT"; }

if [ $failures -ne 0 ]; then
  echo "$failures check(s) failed"
  exit 1
fi
echo "all train mode checks passed"
