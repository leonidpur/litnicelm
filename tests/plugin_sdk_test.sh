#!/bin/bash
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

# The out-of-tree plugin SDK is complete (docs/PLUGINS.md): installs it from
# the build tree into a temporary prefix and checks
#   - the C API directory holds exactly the C ABI headers;
#   - copies of the fake hooks plugins build with find_package alone
#     (Litnicelm::plugin_c_api) and need nothing of liblitnicelm_utils; the
#     fake log plugin builds on Litnicelm::utils;
#   - every C API header compiles as C99 and as C++ with plugin_c_api alone;
#   - the installed host resolves liblitnicelm_utils.so from its own directory;
#   - hooks_e2e.sh passes with the installed host and the SDK-built fakes
#     (CPU, fp32);
#   - a C11 stub backend builds from the SDK alone and backend_stub_e2e.sh
#     passes with it and the installed host (include/backend_plugin_api.h);
#   - C11 backend overlays build from the SDK alone and backend_overlay_e2e.sh
#     passes with them, over the installed CPU backend;
#   - the reference FP32 fused attention overlay builds from the SDK alone and
#     flash_f32_e2e.sh passes with it, over the installed CPU backend;
#   - the reference overlays for the other fused ops build from the SDK alone
#     and fused_ops_ref_e2e.sh passes with them, over the installed CPU
#     backend and, when the build has one, the CUDA backend.
#
# Usage: plugin_sdk_test.sh <build dir> <tmp dir>
set -u
BUILD=$1
TMP=$2
SRC=$(cd "$(dirname "$0")/.." && pwd)
failures=0
pass() { echo "[PASS] $1"; }
fail() {
  echo "[FAIL] $1"
  shift
  for f in "$@"; do echo "       see $f"; done
  failures=$((failures + 1))
}

rm -rf "$TMP"
mkdir -p "$TMP"
SDK=$TMP/sdk

if ! cmake --install "$BUILD" --prefix "$SDK" --component plugin_sdk > "$TMP/install.out" 2>&1; then
  fail "SDK installs" "$TMP/install.out"
  exit 1
fi
pass "SDK installs"

expected="backend_plugin_api.h
hooks_plugin_api.h
litnice_core_gateway.h
litnice_types.h
litnicelm_utils/plugin_log_c.h
litnicelm_utils/tensor_view_struct.h
tracking_plugin_api.h"
got=$(cd "$SDK/include/litnicelm/c_api" && find . -type f | sed 's|^\./||' | LC_ALL=C sort)
if [ "$got" = "$expected" ]; then
  pass "C API directory holds exactly the C ABI headers"
else
  echo "$got" > "$TMP/c_api_files.txt"
  fail "C API directory holds exactly the C ABI headers" "$TMP/c_api_files.txt"
fi

# The consumer sees copies only: no path back into this source tree.
CONSUMER=$TMP/consumer
mkdir -p "$CONSUMER"
cp "$SRC"/tests/plugin_sdk/CMakeLists.txt "$SRC"/tests/plugin_sdk/c_api_check.c \
   "$SRC"/tests/plugin_sdk/c_api_check.cpp "$SRC"/tests/fake_hooks_plugin.cpp \
   "$SRC"/tests/fake_log_plugin.cpp "$SRC"/tests/plugin_sdk/stub_backend.c \
   "$SRC"/tests/plugin_sdk/overlay.c "$SRC"/tests/plugin_sdk/flash_f32_ref_overlay.c \
   "$SRC"/tests/plugin_sdk/ref_overlay_host.h "$SRC"/tests/plugin_sdk/fused_linear_ref_overlay.c \
   "$SRC"/tests/plugin_sdk/fused_linear_gelu_ref_overlay.c \
   "$SRC"/tests/plugin_sdk/causal_attention_bf16_ref_overlay.c "$CONSUMER/"
if ! cmake -S "$CONSUMER" -B "$CONSUMER/build" -DCMAKE_PREFIX_PATH="$SDK" \
       > "$TMP/consumer_configure.out" 2>&1 ||
   ! cmake --build "$CONSUMER/build" -j 4 > "$TMP/consumer_build.out" 2>&1; then
  fail "the test plugins and the C API check build from the SDK alone" \
       "$TMP/consumer_configure.out" "$TMP/consumer_build.out"
  echo "$failures check(s) failed"
  exit 1
fi
if grep -rq -- "$SRC" "$CONSUMER/build/compile_commands.json" 2>/dev/null ||
   grep -q -- "-I$SRC\|isystem $SRC" "$TMP/consumer_build.out"; then
  fail "the consumer build uses no path in the source tree" "$TMP/consumer_build.out"
else
  pass "the test plugins and the C API check build from the SDK alone"
fi
B=$CONSUMER/build
FAKE=$B/liblitnice_hooks_fake.so
if nm -D --defined-only "$FAKE" | grep -qw litnice_hooks_get_api &&
   ! readelf -d "$FAKE" | grep -q 'NEEDED.*liblitnicelm_utils' &&
   readelf -d "$B/liblitnicelm_fake_log_plugin.so" | grep -q 'NEEDED.*liblitnicelm_utils'; then
  pass "SDK-built fake exports litnice_hooks_get_api without utils; the log plugin links utils"
else
  fail "SDK-built plugins' symbols and links"
fi

HOST=$SDK/lib/litnicelm/litnicelm
if ldd "$HOST" > "$TMP/ldd.out" 2>&1 &&
   grep -q "liblitnicelm_utils.so => $SDK/lib/litnicelm/liblitnicelm_utils.so" "$TMP/ldd.out"; then
  pass "installed host resolves liblitnicelm_utils.so from its own directory"
else
  fail "installed host resolves liblitnicelm_utils.so from its own directory" "$TMP/ldd.out"
fi

if "$SRC/tests/hooks_e2e.sh" "$HOST" "$SDK/lib/litnicelm/liblitnice_backend_cpu.so" \
     "$TMP/hooks_e2e" fp32 "$FAKE" "$B/liblitnice_hooks_fake_bad_abi.so" \
     "$B/liblitnice_hooks_fake_nosym.so" > "$TMP/hooks_e2e.out" 2>&1; then
  pass "hooks_e2e with the installed host and the SDK-built fakes"
else
  fail "hooks_e2e with the installed host and the SDK-built fakes" "$TMP/hooks_e2e.out"
fi

if nm -D --defined-only "$B/liblitnice_backend_stub.so" | grep -qw litnice_backend_get_api; then
  pass "SDK-built C11 stub backend exports litnice_backend_get_api"
else
  fail "SDK-built C11 stub backend exports litnice_backend_get_api"
fi
if "$SRC/tests/backend_stub_e2e.sh" "$HOST" "$SDK/lib/litnicelm/liblitnice_backend_cpu.so" \
     "$B" "$FAKE" "$TMP/backend_stub_e2e" > "$TMP/backend_stub_e2e.out" 2>&1; then
  pass "backend_stub_e2e with the installed host and the SDK-built stub backend"
  grep -E '^\[PASS\] stub = CPU' "$TMP/backend_stub_e2e.out" | sed 's/^/       /'
else
  fail "backend_stub_e2e with the installed host and the SDK-built stub backend" \
       "$TMP/backend_stub_e2e.out"
fi

if "$SRC/tests/backend_overlay_e2e.sh" "$HOST" "$SDK/lib/litnicelm/liblitnice_backend_cpu.so" \
     "$B" "$FAKE" "$TMP/backend_overlay_e2e" > "$TMP/backend_overlay_e2e.out" 2>&1; then
  pass "backend_overlay_e2e with the installed host and the SDK-built overlays"
else
  fail "backend_overlay_e2e with the installed host and the SDK-built overlays" \
       "$TMP/backend_overlay_e2e.out"
fi

if "$SRC/tests/flash_f32_e2e.sh" "$HOST" "$SDK/lib/litnicelm/liblitnice_backend_cpu.so" \
     "$B/liblitnice_flash_f32_ref_overlay.so" "$FAKE" "$TMP/flash_f32_e2e" \
     > "$TMP/flash_f32_e2e.out" 2>&1; then
  pass "flash_f32_e2e with the installed host and the SDK-built reference overlay"
  grep -E '^\[PASS\] (flash_f32 = unfused|train flash_f32 vs|models trained)' \
    "$TMP/flash_f32_e2e.out" | sed 's/^/       /'
else
  fail "flash_f32_e2e with the installed host and the SDK-built reference overlay" \
       "$TMP/flash_f32_e2e.out"
fi

CUDA_BACKEND=$BUILD/liblitnice_backend_cublas_plugin.so
[ -f "$CUDA_BACKEND" ] && nvidia-smi > /dev/null 2>&1 || CUDA_BACKEND=""
if "$SRC/tests/fused_ops_ref_e2e.sh" "$HOST" "$SDK/lib/litnicelm/liblitnice_backend_cpu.so" \
     "$CUDA_BACKEND" "$B" "$FAKE" "$TMP/fused_ops_ref_e2e" > "$TMP/fused_ops_ref_e2e.out" 2>&1; then
  pass "fused_ops_ref_e2e with the installed host and the SDK-built reference overlays"
  grep -E '^\[(PASS|SKIP)\] (cpu|cuda|train)' "$TMP/fused_ops_ref_e2e.out" | sed 's/^/       /'
else
  fail "fused_ops_ref_e2e with the installed host and the SDK-built reference overlays" \
       "$TMP/fused_ops_ref_e2e.out"
fi

if [ "$failures" -ne 0 ]; then
  echo "$failures check(s) failed"
  exit 1
fi
echo "all plugin SDK checks passed"
