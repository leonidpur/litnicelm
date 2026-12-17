// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

// Checks the capture specs (docs/HOOKS.md): --layers and --positions
// parsing, position resolution, and the litnicelm-override-v1 file format
// with its refusals.
// Usage: litnice_hook_spec_test <scratch dir>

#include "interp/hook_spec.hpp"

#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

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

std::string write_file(const fs::path &dir, const std::string &name,
                       const std::string &text) {
  const fs::path p = dir / name;
  std::ofstream(p, std::ios::binary) << text;
  return p.string();
}

void test_points() {
  using hook_spec::parse_points;
  check(parse_points("0-8", 8) == std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8},
        "--layers 0-8");
  check(parse_points("all", 3) == std::vector<int>{0, 1, 2, 3}, "--layers all");
  check(parse_points("4,0,8", 8) == std::vector<int>{0, 4, 8}, "--layers sorted");
  check(parse_points("0,2-4", 8) == std::vector<int>{0, 2, 3, 4}, "--layers mix");
  refuses([] { parse_points("0-9", 8); }, "outside 0..8", "--layers past n_layers");
  refuses([] { parse_points("4-2", 8); }, "reversed", "--layers reversed range");
  refuses([] { parse_points("1,1", 8); }, "given twice", "--layers duplicate");
  refuses([] { parse_points("1-2,2", 8); }, "given twice", "--layers overlapping");
  refuses([] { parse_points("x", 8); }, "not an integer", "--layers not a number");
  refuses([] { parse_points("1,", 8); }, "empty number", "--layers trailing comma");
  refuses([] { parse_points("", 8); }, "empty", "--layers empty");
  refuses([] { parse_points("-1", 8); }, "outside 0..8", "--layers negative");
}

void test_positions() {
  using hook_spec::parse_positions;
  using hook_spec::resolve_position;
  check(parse_positions("-1") == std::vector<int64_t>{-1}, "--positions -1");
  check(parse_positions("5,0,-2") == std::vector<int64_t>{5, 0, -2},
        "--positions order kept");
  refuses([] { parse_positions("1,1"); }, "given twice", "--positions duplicate");
  refuses([] { parse_positions("1.5"); }, "not an integer", "--positions not an integer");
  check(resolve_position(-1, 7, "t") == 6, "resolve -1 of 7 = 6");
  check(resolve_position(-7, 7, "t") == 0, "resolve -7 of 7 = 0");
  check(resolve_position(6, 7, "t") == 6, "resolve 6 of 7 = 6");
  refuses([] { resolve_position(7, 7, "t"); }, "outside a prompt of 7 tokens",
          "resolve 7 of 7");
  refuses([] { resolve_position(-8, 7, "t"); }, "outside a prompt of 7 tokens",
          "resolve -8 of 7");
}

void test_override_file(const fs::path &dir) {
  const std::string ok = write_file(dir, "ok.txt",
                                    "# litnicelm-override-v1\n"
                                    "# a comment line\n"
                                    "\n"
                                    "0 1 -1 1 2.5 -3e-2   # trailing comment\n"
                                    "* 0 2 0.1 0.2 0.30000001\n"
                                    "2\t3\t0\t-1 -2 -3\n");
  const OverrideFile f = OverrideFile::load(ok, 3, 3);
  check(f.entries().size() == 3, "override file: 3 entries");
  check(f.entries()[0].prompt == 0 && f.entries()[0].point == 1 &&
            f.entries()[0].position == -1 &&
            f.entries()[0].vector == std::vector<float>{1.0f, 2.5f, -3e-2f},
        "override file: first entry");
  check(f.entries()[1].prompt == OverrideEntry::kAllPrompts, "override file: * prompt");
  check(f.entries()[1].vector[2] == 0.30000001f, "override file: float parsed exactly");
  check(f.for_prompt(0).size() == 2 && f.for_prompt(1).size() == 1 &&
            f.for_prompt(2).size() == 2,
        "override file: entries per prompt");
  check(f.max_per_prompt(3) == 2, "override file: max per prompt");

  auto bad = [&](const std::string &name, const std::string &body,
                 const std::string &text) {
    const std::string p = write_file(dir, name, body);
    refuses([&] { OverrideFile::load(p, 3, 3); }, text, "override file refused: " + name);
  };
  bad("no_header.txt", "0 1 -1 1 2 3\n", "first line must be");
  bad("count.txt", "# litnicelm-override-v1\n0 1 -1 1 2\n", "expected d_model = 3");
  bad("count_more.txt", "# litnicelm-override-v1\n0 1 -1 1 2 3 4\n",
      "expected d_model = 3");
  bad("layer.txt", "# litnicelm-override-v1\n0 4 -1 1 2 3\n", "outside 0..3");
  bad("nan.txt", "# litnicelm-override-v1\n0 1 -1 1 nan 3\n", "not a finite float");
  bad("junk.txt", "# litnicelm-override-v1\n0 1 -1 1 2x 3\n", "not a finite float");
  bad("prompt.txt", "# litnicelm-override-v1\n-1 1 -1 1 2 3\n", "must be >= 0 or *");
  bad("short.txt", "# litnicelm-override-v1\n0 1\n", "expected <prompt|*>");
  bad("dup.txt", "# litnicelm-override-v1\n0 1 -1 1 2 3\n0 1 -1 4 5 6\n",
      "given twice");
  bad("empty.txt", "", "empty");
  refuses([&] { OverrideFile::load((dir / "missing.txt").string(), 3, 3); },
          "cannot read", "override file refused: missing");
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: litnice_hook_spec_test <scratch dir>\n";
    return 2;
  }
  const fs::path dir(argv[1]);
  fs::remove_all(dir);
  fs::create_directories(dir);
  test_points();
  test_positions();
  test_override_file(dir);
  std::cout << (g_failures == 0 ? "hook_spec: all checks passed\n"
                                : "hook_spec: failures\n");
  return g_failures == 0 ? 0 : 1;
}
