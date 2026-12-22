// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

// Checks the interp plugin's capture specs (docs/HOOKS.md): the `layers`,
// `positions` and `max_bytes` options, position resolution and the data-size
// plan.
// Usage: litnice_hook_spec_test

#include "hook_spec.hpp"

#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const std::string &what) {
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << what << "\n";
  if (!ok) {
    ++g_failures;
  }
}

// Passes when fn throws std::runtime_error whose message contains `text`.
void refuses(const std::function<void()> &fn, const std::string &text,
             const std::string &what) {
  try {
    fn();
  } catch (const std::runtime_error &e) {
    const std::string msg = e.what();
    check(msg.find(text) != std::string::npos,
          what + " (message: " + msg + ")");
    return;
  }
  check(false, what + " (no exception)");
}

void test_points() {
  using hook_spec::parse_points;
  check(parse_points("0-8", 8) == std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8},
        "layers 0-8");
  check(parse_points("all", 3) == std::vector<int>{0, 1, 2, 3}, "layers all");
  check(parse_points("4,0,8", 8) == std::vector<int>{0, 4, 8}, "layers sorted");
  check(parse_points("0,2-4", 8) == std::vector<int>{0, 2, 3, 4}, "layers mix");
  refuses([] { parse_points("0-9", 8); }, "outside 0..8", "layers past n_layers");
  refuses([] { parse_points("4-2", 8); }, "reversed", "layers reversed range");
  refuses([] { parse_points("1,1", 8); }, "given twice", "layers duplicate");
  refuses([] { parse_points("1-2,2", 8); }, "given twice", "layers overlapping");
  refuses([] { parse_points("x", 8); }, "not an integer", "layers not a number");
  refuses([] { parse_points("1,", 8); }, "empty number", "layers trailing comma");
  refuses([] { parse_points("", 8); }, "empty", "layers empty");
  refuses([] { parse_points("-1", 8); }, "outside 0..8", "layers negative");
}

void test_positions() {
  using hook_spec::parse_positions;
  using hook_spec::resolve_position;
  check(parse_positions("-1").list == std::vector<int64_t>{-1} &&
            !parse_positions("-1").all,
        "positions -1");
  check(parse_positions("5,0,-2").list == std::vector<int64_t>{5, 0, -2},
        "positions order kept");
  check(parse_positions("all").all && parse_positions("all").list.empty(), "positions all");
  refuses([] { parse_positions("all,1"); }, "not an integer", "positions all mixed with a list");
  refuses([] { parse_positions(""); }, "empty", "positions empty");
  refuses([] { parse_positions("1,1"); }, "given twice", "positions duplicate");
  refuses([] { parse_positions("1.5"); }, "not an integer", "positions not an integer");
  check(resolve_position(-1, 7, "t") == 6, "resolve -1 of 7 = 6");
  check(resolve_position(-7, 7, "t") == 0, "resolve -7 of 7 = 0");
  check(resolve_position(6, 7, "t") == 6, "resolve 6 of 7 = 6");
  refuses([] { resolve_position(7, 7, "t"); }, "outside a prompt of 7 tokens",
          "resolve 7 of 7");
  refuses([] { resolve_position(-8, 7, "t"); }, "outside a prompt of 7 tokens",
          "resolve -8 of 7");
  using hook_spec::resolve_positions;
  check(resolve_positions(parse_positions("all"), 4, "t") ==
            std::vector<int64_t>{0, 1, 2, 3},
        "resolve all of 4 = 0..3");
  check(resolve_positions(parse_positions("0,-1"), 4, "t") == std::vector<int64_t>{0, 3},
        "resolve 0,-1 of 4 = 0,3");
}

void test_plan() {
  using hook_spec::parse_positions;
  using hook_spec::plan_capture;
  // ragged prompts 1, 3, 9 tokens; 3 points; d_model 8
  const hook_spec::CapturePlan all = plan_capture(parse_positions("all"), 3, 8, {1, 3, 9});
  check(all.rows == 13 && all.max_prompt_rows == 9 && all.bytes == 13ull * 3 * 8 * 4,
        "plan all: 13 rows, max 9, 1248 bytes");
  const hook_spec::CapturePlan last = plan_capture(parse_positions("-1"), 3, 8, {1, 3, 9});
  check(last.rows == 3 && last.max_prompt_rows == 1 && last.bytes == 3ull * 3 * 8 * 4,
        "plan -1: one row per prompt");
  check(plan_capture(parse_positions("all"), 3, 8, {}).bytes == 0, "plan no prompts: 0 bytes");
  refuses([] { plan_capture(parse_positions("0,2"), 3, 8, {3, 2}); },
          "prompt 1: position 2 outside a prompt of 2 tokens",
          "plan refuses a position outside a prompt, naming it");
}

void test_byte_size() {
  using hook_spec::parse_byte_size;
  check(parse_byte_size("1000", "m") == 1000, "max_bytes 1000");
  check(parse_byte_size("2GiB", "m") == (2ull << 30), "max_bytes 2GiB");
  check(parse_byte_size("3MiB", "m") == 3ull << 20, "max_bytes 3MiB");
  check(parse_byte_size("1KiB", "m") == 1024, "max_bytes 1KiB");
  refuses([] { parse_byte_size("0", "max_bytes"); }, "must be a positive size",
          "max_bytes 0");
  refuses([] { parse_byte_size("2GB", "max_bytes"); }, "not an integer", "max_bytes 2GB");
  refuses([] { parse_byte_size("GiB", "max_bytes"); }, "not an integer", "max_bytes unit only");
}

} // namespace

int main() {
  test_points();
  test_positions();
  test_plan();
  test_byte_size();
  std::cout << (g_failures == 0 ? "hook_spec: all checks passed\n"
                                : "hook_spec: failures\n");
  return g_failures == 0 ? 0 : 1;
}
