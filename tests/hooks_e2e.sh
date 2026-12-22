#!/bin/bash
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

# The forward-hook host end to end (docs/HOOKS.md), with the recording fake
# plugin (tests/fake_hooks_plugin.cpp). Trains a tiny 2-layer character model
# (learned positions) in FP32, exports it and, with the given backend and
# precision, checks:
#   the host's call sequence: `infer` (kv_cache on and off) and `infer_batch`
#     (prompt index, passes), the context's plugin path, sha256 and prompt
#     lengths, and the output unchanged by the attached plugin (infer and
#     infer_batch, byte-identical);
#   the tensors the host hands the plugin (hooks_dump_check.py, against the
#     export): point 0 = wte[id] + wpe[pos], and point n_layers through ln_f
#     and lm_head gives the on_pass_end logits, at the last position of every
#     pass (infer_batch prompt passes, infer KV-cached decode passes);
#   the core gateway from a real run: an unknown op and a COPY into the
#     residual are refused, and the run goes on;
#   the refusals: missing / symbol-less / wrong-ABI plugin, flag pairing, a
#     missing options file, --hooks on other commands, a duplicate option key,
#     a plugin's create() error, a prompt over the context, and a plugin error
#     mid-run; a plugin refused after dlopen is unloaded.
#
# Usage: hooks_e2e.sh <litnicelm> <backend plugin .so> <tmp dir> <fp32|bf16_mixed>
#                     <fake .so> <fake_bad_abi .so> <fake_nosym .so>
set -u
BIN=$1
PLUGIN=$2
TMP=$3
PRECISION=$4
FAKE=$5
FAKE_BAD_ABI=$6
FAKE_NOSYM=$7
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

python3 - "$TMP" <<'PYEOF' || exit 1
import sys
tmp = sys.argv[1]
text = ("a quick brown fox jumps over seven lazy dogs\nwhile twelve wizards box "
        "nimbly near the old mill. pale moonlight drifts\nacross frozen valleys. ")
open(f"{tmp}/corpus.txt", "w").write(text * 48)
esc = lambda s: s.replace("\\", "\\\\").replace("\n", "\\n")
# Prompt 2 has 4 tokens; prompt 4 is the full context (16).
prompts = ["quick brow", "lazy dogs\n", "pale", "twelve wiz", "nimbly near the "]
open(f"{tmp}/prompts.txt", "w").write("".join(esc(p) + "\n" for p in prompts))
open(f"{tmp}/two.txt", "w").write("quick\nlazy dog\n")
open(f"{tmp}/long.txt", "w").write("a quick brown fox jumps\n")
PYEOF

# config <name> <position_encoding> <precision> [kv_cache]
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
  kv_cache: ${4:-true}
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

config train_learned learned fp32
config cap_learned learned "$PRECISION"
if ! "$BIN" train fresh_new --config "$TMP/train_learned.yaml" > "$TMP/train_learned.out" 2>&1; then
  fail "learned: training" "$TMP/train_learned.out"
  echo "hooks_e2e: $failures failure(s)"
  exit 1
fi
if ! "$BIN" export --config "$TMP/train_learned.yaml" --out "$TMP/export_learned" \
    > "$TMP/export_learned.out" 2>&1; then
  fail "learned: export" "$TMP/export_learned.out"
  echo "hooks_e2e: $failures failure(s)"
  exit 1
fi
pass "learned: trained $EPOCHS epochs and exported"

# The host's call sequence, with the recording fake plugin (learned model).
config fake_kv learned "$PRECISION" true
config fake_nokv learned "$PRECISION" false
for kv in kv nokv; do
  L=$TMP/fake_$kv.log
  rm -f "$L"
  echo "log: \"$L\"" > "$TMP/fake_${kv}_hooks.yaml"
  if "$BIN" infer --config "$TMP/fake_$kv.yaml" --prompt "quick" --max_new 3 \
       --hooks "$FAKE" --hooks_config "$TMP/fake_${kv}_hooks.yaml" > "$TMP/fake_$kv.out" 2>&1 &&
     "$BIN" infer --config "$TMP/fake_$kv.yaml" --prompt "quick" --max_new 3 \
       > "$TMP/fake_${kv}_plain.out" 2>&1 &&
     python3 - "$L" "$kv" "$TMP/fake_$kv.out" "$TMP/fake_${kv}_plain.out" "$FAKE" \
       "$(sha256sum "$FAKE" | cut -d' ' -f1)" > "$L.check" 2>&1 <<'PYEOF'
import re, sys
log, kv, hooked, plain, fake, fake_sha = sys.argv[1:]
lines = [re.sub(r"^end n_vocab=\d+$", "end", l) for l in open(log).read().splitlines()]
kv_on = kv == "kv"
want = [f"create d_model=32 n_layers=2 context=16 command=infer max_new=3 kv_cache={int(kv_on)}"]
want += [f"plugin path={fake} sha256={fake_sha}", "prompts n=1 tokens=5"]  # HooksContextV2
for p in range(3):
    n = 5 + p  # "quick" is 5 tokens, one more per step
    s = 1 if kv_on and p > 0 else n
    want += [f"begin prompt=0 pass={p} n_ids={n}"] + [f"point {i} S={s}" for i in range(3)] + ["end"]
want += ["finish", "destroy"]
if lines != want:
    sys.exit("calls:\n" + "\n".join(lines) + "\nexpected:\n" + "\n".join(want))
gen = lambda f: [l for l in open(f).read().splitlines() if not l.startswith("[")]
if gen(hooked) != gen(plain):
    sys.exit("generated text differs with the fake plugin")
print("ok")
PYEOF
  then
    pass "host: infer call sequence, kv_cache $kv (pass 0 full prompt, then S=$([ $kv = kv ] && echo 1 || echo 'window')); output unchanged"
  else
    fail "host: infer call sequence, kv_cache $kv" "$L" "$L.check" "$TMP/fake_$kv.out"
  fi
done

L=$TMP/fake_batch.log
rm -f "$L"
echo "log: \"$L\"" > "$TMP/fake_batch.yaml"
if "$BIN" infer_batch --config "$TMP/fake_kv.yaml" --prompts_file "$TMP/two.txt" \
     --out "$TMP/fake_batch.gen" --max_new 2 --hooks "$FAKE" \
     --hooks_config "$TMP/fake_batch.yaml" > "$TMP/fake_batch.out" 2>&1 &&
   [ "$(grep '^begin' "$L" | tr '\n' '|')" = \
     "begin prompt=0 pass=0 n_ids=5|begin prompt=0 pass=1 n_ids=6|begin prompt=1 pass=0 n_ids=8|begin prompt=1 pass=1 n_ids=9|" ] &&
   grep -q "command=infer_batch" "$L" && grep -qx "prompts n=2 tokens=5,8" "$L"; then
  pass "host: infer_batch prompt index and passes"
else
  fail "host: infer_batch prompt index and passes" "$L" "$TMP/fake_batch.out"
fi

# What the host hands the plugin, against the exported weights: point 0 and
# point n_layers at the last position of each pass, read through the gateway.
CHECK="python3 -I $(dirname "$0")/hooks_dump_check.py"
D=$TMP/dump_batch.jsonl
rm -f "$D"
printf 'dump: "%s"\n' "$D" > "$TMP/dump_batch.yaml"
if "$BIN" infer_batch --config "$TMP/cap_learned.yaml" --prompts_file "$TMP/prompts.txt" \
     --out "$TMP/dump_batch.gen" --max_new 1 --hooks "$FAKE" \
     --hooks_config "$TMP/dump_batch.yaml" > "$TMP/dump_batch.out" 2>&1 &&
   $CHECK "$D" "$TMP/export_learned" "$PRECISION" 5 > "$D.check" 2>&1; then
  pass "host: point 0 and point n_layers, infer_batch (5 prompts, last position): $(tail -1 "$D.check")"
else
  fail "host: point 0 and point n_layers, infer_batch" "$D.check" "$TMP/dump_batch.out"
fi
D=$TMP/dump_decode.jsonl
rm -f "$D"
printf 'dump: "%s"\n' "$D" > "$TMP/dump_decode.yaml"
if "$BIN" infer --config "$TMP/fake_kv.yaml" --prompt "quick" --max_new 3 --hooks "$FAKE" \
     --hooks_config "$TMP/dump_decode.yaml" > "$TMP/dump_decode.out" 2>&1 &&
   $CHECK "$D" "$TMP/export_learned" "$PRECISION" 3 > "$D.check" 2>&1; then
  pass "host: point 0 and point n_layers, infer KV-cached decode (3 passes): $(tail -1 "$D.check")"
else
  fail "host: point 0 and point n_layers, infer KV-cached decode" "$D.check" "$TMP/dump_decode.out"
fi

# The core gateway from a real plugin: an unknown op is refused, and so is a
# COPY into the residual the plugin was handed (read-only, enforced by the core).
L=$TMP/fake_probe.log
rm -f "$L"
printf 'log: "%s"\nprobe: 1\n' "$L" > "$TMP/fake_probe.yaml"
if "$BIN" infer --config "$TMP/fake_kv.yaml" --prompt "quick" --max_new 1 \
     --hooks "$FAKE" --hooks_config "$TMP/fake_probe.yaml" > "$TMP/fake_probe.out" 2>&1 &&
   grep -qF "probe unknown op: rc=1 gateway: unknown op 99 (known: 1..5)" "$L" &&
   grep -qF "probe write residual: rc=1 gateway: COPY: out[0]: not inside memory from ALLOC" "$L"; then
  pass "gateway: unknown op and a write into the residual refused, run unaffected"
else
  fail "gateway: probe" "$L" "$TMP/fake_probe.out"
fi

# The plugin changes nothing: infer_batch gives the same continuations.
echo "log: \"$TMP/fake_ident.log\"" > "$TMP/fake_ident.yaml"
if "$BIN" infer_batch --config "$TMP/cap_learned.yaml" --prompts_file "$TMP/prompts.txt" \
     --out "$TMP/plain.gen" --max_new 3 > "$TMP/plain.out" 2>&1 &&
   "$BIN" infer_batch --config "$TMP/cap_learned.yaml" --prompts_file "$TMP/prompts.txt" \
     --out "$TMP/hooked.gen" --max_new 3 --hooks "$FAKE" --hooks_config "$TMP/fake_ident.yaml" \
     > "$TMP/hooked.out" 2>&1 &&
   cmp -s "$TMP/plain.gen" "$TMP/hooked.gen"; then
  pass "host: infer_batch text with the fake plugin = without hooks"
else
  fail "host: infer_batch text differs with the fake plugin" "$TMP/plain.out" "$TMP/hooked.out"
fi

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
IB="$BIN infer_batch --config $TMP/cap_learned.yaml --prompts_file $TMP/prompts.txt --out $TMP/r.gen --max_new 1"
printf 'log: "%s"\n' "$TMP/r.log" > "$TMP/r.yaml"
refuse "missing plugin" "hooks: plugin not found: $TMP/none.so" \
  $IB --hooks "$TMP/none.so" --hooks_config "$TMP/r.yaml"
refuse "plugin without litnice_hooks_get_api" "does not export litnice_hooks_get_api" \
  $IB --hooks "$FAKE_NOSYM" --hooks_config "$TMP/r.yaml"
refuse "plugin ABI mismatch" "ABI mismatch in $FAKE_BAD_ABI (expected 2, got 999)" \
  $IB --hooks "$FAKE_BAD_ABI" --hooks_config "$TMP/r.yaml"
refuse "--hooks without --hooks_config" "go together" $IB --hooks "$FAKE"
refuse "--hooks_config without --hooks" "go together" $IB --hooks_config "$TMP/r.yaml"
refuse "missing --hooks_config file" "--hooks_config not found" \
  $IB --hooks "$FAKE" --hooks_config "$TMP/none.yaml"
refuse "--hooks on inspect" "Unknown flag: --hooks" \
  "$BIN" inspect --config "$TMP/cap_learned.yaml" --hooks "$FAKE" --hooks_config "$TMP/r.yaml"
refuse "--hooks on train" "--hooks" \
  "$BIN" train fresh_new --config "$TMP/train_learned.yaml" --hooks "$FAKE" \
  --hooks_config "$TMP/r.yaml"
printf 'log: "%s"\nlog: "%s"\n' "$TMP/r.log" "$TMP/r2.log" > "$TMP/dup.yaml"
refuse "duplicate option key" "key log given twice" \
  $IB --hooks "$FAKE" --hooks_config "$TMP/dup.yaml"
printf 'bogus: 1\n' > "$TMP/bogus.yaml"
refuse "plugin create() error reported" "hooks plugin fake: unknown option bogus" \
  $IB --hooks "$FAKE" --hooks_config "$TMP/bogus.yaml"
refuse "infer_batch prompt over the context" \
  "prompt 0 has 23 tokens, over the trained context of 16 (refused with --hooks)" \
  "$BIN" infer_batch --config "$TMP/cap_learned.yaml" --prompts_file "$TMP/long.txt" \
  --out "$TMP/r.gen" --max_new 1 --hooks "$FAKE" --hooks_config "$TMP/r.yaml"
refuse "infer prompt over the context" "over the trained context of 16 (refused with --hooks)" \
  "$BIN" infer --config "$TMP/cap_learned.yaml" --prompt "a quick brown fox jumps" \
  --max_new 1 --hooks "$FAKE" --hooks_config "$TMP/r.yaml"
printf 'log: "%s"\nfail_at_pass: 1\n' "$TMP/fail.log" > "$TMP/fail.yaml"
refuse "plugin error reported" "hooks plugin fake: fake failure at pass 1" \
  "$BIN" infer --config "$TMP/fake_kv.yaml" --prompt "quick" --max_new 3 \
  --hooks "$FAKE" --hooks_config "$TMP/fail.yaml"

# A plugin refused after dlopen is unloaded before the error is reported
# (glibc's LD_DEBUG=files logs the dlclose as "destroying link map").
unloaded() {
  local name=$1 lib=$2 yaml=$3
  if LD_DEBUG=files "$BIN" infer --config "$TMP/fake_kv.yaml" --prompt "quick" \
       --max_new 1 --hooks "$lib" --hooks_config "$yaml" > "$TMP/unload.out" 2>&1; then
    fail "unloaded after $name (exit 0)" "$TMP/unload.out"
  elif grep -qF "file=$lib [0];  destroying link map" "$TMP/unload.out"; then
    pass "plugin unloaded after $name"
  else
    fail "plugin still loaded after $name" "$TMP/unload.out"
  fi
}
unloaded "a failing create()" "$FAKE" "$TMP/bogus.yaml"
unloaded "an ABI mismatch" "$FAKE_BAD_ABI" "$TMP/bogus.yaml"

if [ "$failures" -ne 0 ]; then
  echo "hooks_e2e: $failures failure(s)"
  exit 1
fi
echo "hooks_e2e: all checks passed"
