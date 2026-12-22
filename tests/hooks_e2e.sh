#!/bin/bash
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

# Forward-hook plugins end to end (docs/HOOKS.md). Trains a tiny 2-layer
# character model (learned positions, then rope) in FP32, exports it, and
# with the given backend and precision checks:
#   interp plugin, through `infer_batch --max_new 1 --hooks` (capture_check.py):
#     (b) point n_layers -> ln_f + lm_head (Python, FP32 safetensors) gives the
#         engine's logits: point n is the pre-LN_f hidden; all points distinct;
#     (e) point 0 = the embedding rows (+ learned position rows);
#     capture twice is byte-identical; the generated text with the plugin
#     equals the text without hooks; positions "all" over ragged prompts
#     (4..16 tokens) with the data size logged before the run and max_bytes
#     at exactly that size;
#   the host, with a recording fake plugin: the call sequence of `infer`
#     (kv_cache on and off) and `infer_batch` (prompt index, passes), and the
#     output unchanged by the attached observer;
#   the refusals: missing / symbol-less / wrong-ABI plugin, flag pairing,
#     --hooks on other commands, duplicate and unknown option keys, max_new,
#     a prompt over the context, a non-empty out, a position outside a
#     prompt and data over max_bytes (both before the run, no out directory
#     left), and a plugin error mid-run.
#
# Usage: hooks_e2e.sh <litnicelm> <backend plugin .so> <tmp dir> <fp32|bf16_mixed>
#                     <interp .so> <fake .so> <fake_bad_abi .so> <fake_nosym .so>
set -u
BIN=$1
PLUGIN=$2
TMP=$3
PRECISION=$4
INTERP=$5
FAKE=$6
FAKE_BAD_ABI=$7
FAKE_NOSYM=$8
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

# capyaml <file> <out dir> [layers] [positions] [extra yaml line]
capyaml() {
  {
    echo "out: \"$2\""
    echo "layers: \"${3:-all}\""
    echo "positions: \"${4:-0,3,-1}\""
    echo "logits_top_k: 1000"
    [ -n "${5:-}" ] && echo "$5"
  } > "$1"
}

# capture <config> <hooks yaml> <log> [extra flags...]: infer_batch + interp
capture() {
  local c=$1 y=$2 log=$3
  shift 3
  "$BIN" infer_batch --config "$TMP/$c.yaml" --prompts_file "$TMP/prompts.txt" \
    --out "$log.gen" --max_new 1 --hooks "$INTERP" --hooks_config "$y" "$@" > "$log" 2>&1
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
  capyaml "$B.yaml" "$B"
  if ! capture "cap_$pos" "$B.yaml" "$B.out"; then
    fail "$pos: capture exits 0" "$B.out"
    continue
  fi
  if $CHECK base "$B" "$TMP/export_$pos" "$PRECISION" > "$B.check" 2>&1; then
    pass "$pos $PRECISION: $(tr '\n' ' ' < "$B.check")"
  else
    fail "$pos: (b)/(e)" "$B.check"
  fi

  # Every position of ragged prompts (10, 10, 4, 10, 16 tokens = 50 rows of
  # 3 points x 32 floats): the size is logged before the run; max_bytes at
  # exactly that size passes.
  W=$TMP/all_$pos
  capyaml "$W.yaml" "$W" all all "max_bytes: 19200"
  if capture "cap_$pos" "$W.yaml" "$W.out" &&
     $CHECK base "$W" "$TMP/export_$pos" "$PRECISION" > "$W.check" 2>&1 &&
     grep -qF "expected data 19200 bytes (50 rows x 3 points x d_model 32 x 4)" "$W.out"; then
    pass "$pos: positions all, ragged prompts, size logged: $(tr '\n' ' ' < "$W.check")"
  else
    fail "$pos: positions all" "$W.out" "$W.check"
  fi

  A=$TMP/again_$pos
  capyaml "$A.yaml" "$A"
  if capture "cap_$pos" "$A.yaml" "$A.out" &&
     $CHECK same "$B" "$A" > "$A.check" 2>&1; then
    pass "$pos: capture twice: $(cat "$A.check")"
  else
    fail "$pos: capture twice differs" "$A.out" "$A.check"
  fi

  # The plugin changes nothing: same continuations as without hooks.
  if "$BIN" infer_batch --config "$TMP/cap_$pos.yaml" --prompts_file "$TMP/prompts.txt" \
       --out "$TMP/plain_$pos.gen" --max_new 1 > "$TMP/plain_$pos.out" 2>&1 &&
     cmp -s "$TMP/plain_$pos.gen" "$B.out.gen"; then
    pass "$pos: infer_batch text with the plugin = without hooks"
  else
    fail "$pos: infer_batch text differs with the plugin" "$TMP/plain_$pos.out"
  fi
done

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
capyaml "$TMP/r.yaml" "$TMP/r"
refuse "missing plugin" "hooks: plugin not found: $TMP/none.so" \
  $IB --hooks "$TMP/none.so" --hooks_config "$TMP/r.yaml"
refuse "plugin without litnice_hooks_get_api" "does not export litnice_hooks_get_api" \
  $IB --hooks "$FAKE_NOSYM" --hooks_config "$TMP/r.yaml"
refuse "plugin ABI mismatch" "ABI mismatch in $FAKE_BAD_ABI (expected 2, got 999)" \
  $IB --hooks "$FAKE_BAD_ABI" --hooks_config "$TMP/r.yaml"
refuse "--hooks without --hooks_config" "go together" $IB --hooks "$INTERP"
refuse "--hooks_config without --hooks" "go together" $IB --hooks_config "$TMP/r.yaml"
refuse "missing --hooks_config file" "--hooks_config not found" \
  $IB --hooks "$INTERP" --hooks_config "$TMP/none.yaml"
refuse "--hooks on inspect" "Unknown flag: --hooks" \
  "$BIN" inspect --config "$TMP/cap_learned.yaml" --hooks "$INTERP" --hooks_config "$TMP/r.yaml"
refuse "--hooks on train" "--hooks" \
  "$BIN" train fresh_new --config "$TMP/train_learned.yaml" --hooks "$INTERP" \
  --hooks_config "$TMP/r.yaml"
printf 'out: "%s"\nlayers: "all"\nlayers: "0"\npositions: "-1"\n' "$TMP/r" > "$TMP/dup.yaml"
refuse "duplicate option key" "key layers given twice" \
  $IB --hooks "$INTERP" --hooks_config "$TMP/dup.yaml"
capyaml "$TMP/unknown.yaml" "$TMP/r" all -1 'positons: "-1"'
refuse "unknown option key" "hooks plugin interp: unknown option positons" \
  $IB --hooks "$INTERP" --hooks_config "$TMP/unknown.yaml"
refuse "max_new other than 1" "needs --max_new 1 (one forward pass per prompt), got 2" \
  "$BIN" infer_batch --config "$TMP/cap_learned.yaml" --prompts_file "$TMP/prompts.txt" \
  --out "$TMP/r.gen" --max_new 2 --hooks "$INTERP" --hooks_config "$TMP/r.yaml"
refuse "infer_batch prompt over the context" \
  "prompt 0 has 23 tokens, over the trained context of 16 (refused with --hooks)" \
  "$BIN" infer_batch --config "$TMP/cap_learned.yaml" --prompts_file "$TMP/long.txt" \
  --out "$TMP/r.gen" --max_new 1 --hooks "$INTERP" --hooks_config "$TMP/r.yaml"
refuse "infer prompt over the context" "over the trained context of 16 (refused with --hooks)" \
  "$BIN" infer --config "$TMP/cap_learned.yaml" --prompt "a quick brown fox jumps" \
  --max_new 1 --hooks "$INTERP" --hooks_config "$TMP/r.yaml"
capyaml "$TMP/nonempty.yaml" "$TMP/base_learned"
refuse "non-empty out" "is not an empty directory" \
  $IB --hooks "$INTERP" --hooks_config "$TMP/nonempty.yaml"
capyaml "$TMP/layer.yaml" "$TMP/r" 0-3 -1
refuse "layer past n_layers" "outside 0..2" $IB --hooks "$INTERP" --hooks_config "$TMP/layer.yaml"
# Position 5 fits prompts 0 and 1, not prompt 2 (4 tokens): refused by the
# size plan, before the first prompt.
capyaml "$TMP/midrun.yaml" "$TMP/midrun" all 5
refuse "position outside a prompt" "prompt 2: position 5 outside a prompt of 4 tokens" \
  $IB --hooks "$INTERP" --hooks_config "$TMP/midrun.yaml"
if [ -e "$TMP/midrun" ] || [ -e "$TMP/midrun.partial" ]; then
  fail "position outside a prompt leaves no out directory" "$TMP/midrun"
else
  pass "position outside a prompt leaves no out directory"
fi
capyaml "$TMP/big.yaml" "$TMP/big" all all "max_bytes: 19199"
refuse "data over max_bytes" \
  "expected data 19200 bytes (50 rows x 3 points x d_model 32 x 4) is over max_bytes 19199" \
  $IB --hooks "$INTERP" --hooks_config "$TMP/big.yaml"
if [ -e "$TMP/big" ] || [ -e "$TMP/big.partial" ]; then
  fail "data over max_bytes leaves no out directory" "$TMP/big"
else
  pass "data over max_bytes leaves no out directory"
fi
capyaml "$TMP/badsize.yaml" "$TMP/r" all -1 'max_bytes: "2GB"'
refuse "max_bytes not a size" "max_bytes: not an integer" \
  $IB --hooks "$INTERP" --hooks_config "$TMP/badsize.yaml"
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
printf 'bogus: 1\n' > "$TMP/bogus.yaml"
unloaded "a failing create()" "$FAKE" "$TMP/bogus.yaml"
unloaded "an ABI mismatch" "$FAKE_BAD_ABI" "$TMP/bogus.yaml"

if [ "$failures" -ne 0 ]; then
  echo "hooks_e2e: $failures failure(s)"
  exit 1
fi
echo "hooks_e2e: all checks passed"
