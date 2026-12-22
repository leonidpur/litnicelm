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
#     (CPU, fp32).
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

expected="hooks_plugin_api.h
litnice_core_gateway.h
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
   "$SRC"/tests/fake_log_plugin.cpp "$CONSUMER/"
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

if [ "$failures" -ne 0 ]; then
  echo "$failures check(s) failed"
  exit 1
fi
echo "all plugin SDK checks passed"
