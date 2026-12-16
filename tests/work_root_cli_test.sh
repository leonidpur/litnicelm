#!/bin/bash
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm
#
# The program's required settings, end to end:
# - LITNICELM_WORK_ROOT unset or empty: exit 1, "LITNICELM_WORK_ROOT is required";
# - no logging configuration found: exit 1, "logging configuration is required";
# - --help and list_variants need neither;
# - a config error is written to the log file too, and the runs and
#   TensorBoard sinks default to <work root>/runs and <work root>/tensorboard,
#   with run ids starting with the log file's process run id.
#
# Usage: work_root_cli_test.sh <litnicelm> <repo root> <tmp dir> <runs.so> <tensorboard.so>
set -uo pipefail
BIN=$1; REPO=$2; TMP=$3; RUNS_SO=$4; TB_SO=$5
rm -rf "$TMP"; mkdir -p "$TMP/empty_cwd"
fail=0
check() { if eval "$2"; then echo "[PASS] $1"; else echo "[FAIL] $1"; fail=1; fi; }

CFG="$REPO/conf/char_book_abcdef_cpu.yaml"
LOGCFG="$REPO/tests/logging_test.yaml"

out=$(cd "$TMP/empty_cwd" && env -u LITNICELM_WORK_ROOT LITNICELM_LOG_CONFIG="$LOGCFG" "$BIN" train dry_run --config "$CFG" 2>&1); rc=$?
check "unset LITNICELM_WORK_ROOT: exit 1 with message" '[ $rc -eq 1 ] && grep -q "LITNICELM_WORK_ROOT is required" <<<"$out"'
out=$(cd "$TMP/empty_cwd" && LITNICELM_WORK_ROOT= LITNICELM_LOG_CONFIG="$LOGCFG" "$BIN" train dry_run --config "$CFG" 2>&1); rc=$?
check "empty LITNICELM_WORK_ROOT: exit 1 with message" '[ $rc -eq 1 ] && grep -q "LITNICELM_WORK_ROOT is required" <<<"$out"'
out=$(cd "$TMP/empty_cwd" && env -u LITNICELM_LOG_CONFIG LITNICELM_WORK_ROOT="$TMP/root" "$BIN" train dry_run --config "$CFG" 2>&1); rc=$?
check "no logging configuration: exit 1 with message" '[ $rc -eq 1 ] && grep -q "logging configuration is required" <<<"$out"'
out=$(cd "$TMP/empty_cwd" && env -u LITNICELM_WORK_ROOT -u LITNICELM_LOG_CONFIG "$BIN" --help 2>&1); rc=$?
check "--help needs neither" '[ $rc -eq 0 ] && grep -q "LITNICELM_WORK_ROOT" <<<"$out"'
out=$(cd "$TMP/empty_cwd" && env -u LITNICELM_WORK_ROOT -u LITNICELM_LOG_CONFIG "$BIN" list_variants 2>&1); rc=$?
check "list_variants needs neither" '[ $rc -eq 0 ]'

# A config error reaches the log file; the file is named by operation.
out=$(LITNICELM_WORK_ROOT="$TMP/root" LITNICELM_LOG_CONFIG="$LOGCFG" "$BIN" infer --log-config "$LOGCFG" --config "$TMP/missing.yaml" 2>&1); rc=$?
log=$(ls "$TMP"/root/logs/*/*_infer.log 2>/dev/null | head -1)
check "config error: exit 1, log file <root>/logs/<date>/<id>_infer.log" '[ $rc -eq 1 ] && [ -n "$log" ]'
check "config error is in the log file" 'grep -q "main.fatal_error Fatal error: Config::load_from_file: failed to open" "$log"'

# Runs and TensorBoard sink defaults under the work root; run ids share the
# log file's process run id.
mkdir -p "$TMP/root2/synthetic" "$TMP/cwd"
printf 'abc abd abe\nbca bcd\n' > "$TMP/root2/synthetic/syntetic1.txt"
cp "$CFG" "$TMP/sinks.yaml"
printf '\ntracking:\n  sinks: [%s, %s]\n' "$RUNS_SO" "$TB_SO" >> "$TMP/sinks.yaml"
(cd "$TMP/cwd" && LITNICELM_WORK_ROOT="$TMP/root2" LITNICELM_LOG_CONFIG="$LOGCFG" "$BIN" tokenizer_training --config "$TMP/sinks.yaml") > "$TMP/sinks.out" 2>&1; rc=$?
log=$(ls "$TMP"/root2/logs/*/*_tokenizer_training.log 2>/dev/null | head -1)
id=$(basename "${log:-x}" _tokenizer_training.log)
check "tokenizer_training with runs+tensorboard sinks succeeds" '[ $rc -eq 0 ]'
check "runs sink defaults to <work root>/runs/<process id>_<run>" 'ls -d "$TMP/root2/runs/${id}_"* >/dev/null 2>&1'
check "nothing written to runs/ or tensorboard/ in the current directory" '[ -z "$(ls -A "$TMP/cwd")" ]'
[ $fail -eq 0 ] && echo "All work-root CLI tests passed." || { echo "Work-root CLI tests FAILED."; cat "$TMP/sinks.out" | tail -20; }
exit $fail
