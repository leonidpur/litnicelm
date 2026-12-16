// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

// Checks RunSidecar: the one-line format written before lineage was recorded,
// the key=value format (written and read back, and written by hand),
// malformed sidecars, a missing sidecar, and the helpers.
// Usage: litnice_run_sidecar_test <scratch dir>

#include "run_sidecar.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

int g_failures = 0;

void check(bool ok, const std::string &what) {
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << what << "\n";
  if (!ok) {
    ++g_failures;
  }
}

bool contains(const std::string &text, const std::string &part) {
  return text.find(part) != std::string::npos;
}

std::string g_dir;

// A checkpoint path whose sidecar holds text.
std::string with_sidecar(const std::string &name, const std::string &text) {
  const std::string checkpoint = g_dir + "/" + name + ".ckpt";
  std::ofstream(RunSidecar::path_for(checkpoint), std::ios::trunc) << text;
  return checkpoint;
}

// A malformed sidecar exists, is not ok, has an empty record and an error
// naming the sidecar and the reason.
void check_malformed(const std::string &name, const std::string &text,
                     const std::string &reason) {
  const std::string checkpoint = with_sidecar(name, text);
  const RunSidecarRead r = RunSidecar::read(checkpoint);
  check(r.exists && !r.ok && r.record.run_name.empty() && r.record.run_id.empty() &&
            r.record.lineage.empty() && contains(r.error, RunSidecar::path_for(checkpoint)) &&
            contains(r.error, reason),
        "malformed (" + name + ") is unparsable: " + r.error);
}

void test_helpers() {
  check(RunSidecar::path_for("/a/b/R_latest.ckpt") == "/a/b/R_latest.ckpt.run",
        "path_for appends .run");
  check(RunSidecar::run_name_of_config("/a/conf/my_run.yaml") == "my_run",
        "run_name_of_config is the config's stem");
  const RunRecord own = RunSidecar::for_this_process("R");
  check(own.run_name == "R" && own.run_id.size() > 2 &&
            own.run_id.compare(own.run_id.size() - 2, 2, "_R") == 0 &&
            own.run_id.find('_') == own.run_id.size() - 2 && own.lineage.empty(),
        "for_this_process: run_id <process run id>_R, no lineage: " + own.run_id);
  check(RunSidecar::lineage_text({}) == "none", "lineage_text of no lineage is none");
  check(RunSidecar::lineage_text({{"/s/T.ckpt", "aa", "T"}, {"/s/S.ckpt", "bb", ""}}) ==
            "T (/s/T.ckpt, sha256 aa) <- (no run name) (/s/S.ckpt, sha256 bb)",
        "lineage_text lists the chain, parent first");
}

void test_missing() {
  const RunSidecarRead r = RunSidecar::read(g_dir + "/nothing.ckpt");
  check(!r.exists && !r.ok && contains(r.error, "no sidecar") &&
            r.record.run_name.empty(),
        "missing sidecar: not exists, not ok: " + r.error);
}

void test_legacy() {
  RunSidecarRead r = RunSidecar::read(with_sidecar("legacy", "20261201-101010-ab12_R\n"));
  check(r.exists && r.ok && r.record.run_name == "R" &&
            r.record.run_id == "20261201-101010-ab12_R" && r.record.lineage.empty(),
        "one-line format: run name after the first _, no lineage");
  r = RunSidecar::read(with_sidecar("legacy_us", "20261201-101010-ab12_my_long_run"));
  check(r.ok && r.record.run_name == "my_long_run",
        "one-line format: a run name with _ keeps everything after the first _ (no newline)");
  check_malformed("legacy_no_us", "garbage-without-run-name\n", "is not <process run id>_<run name>");
  check_malformed("legacy_trailing_us", "20261201-101010-ab12_\n",
                  "is not <process run id>_<run name>");
}

void test_new_format() {
  const std::string checkpoint = g_dir + "/new.ckpt";
  RunRecord written;
  written.run_id = "20261216-120000-cd34_U";
  written.run_name = "U";
  written.lineage = {{"/w/T_latest.ckpt", "1111", "T"}, {"/w/S.ckpt", "2222", ""}};
  RunSidecar::write(checkpoint, written);
  RunSidecarRead r = RunSidecar::read(checkpoint);
  check(r.exists && r.ok && r.record.run_id == written.run_id && r.record.run_name == "U" &&
            r.record.lineage.size() == 2 && r.record.lineage[0].path == "/w/T_latest.ckpt" &&
            r.record.lineage[0].sha256 == "1111" && r.record.lineage[0].run_name == "T" &&
            r.record.lineage[1].path == "/w/S.ckpt" && r.record.lineage[1].sha256 == "2222" &&
            r.record.lineage[1].run_name.empty(),
        "key=value format: write then read gives back the record and its lineage");

  RunSidecar::write(checkpoint, RunSidecar::for_this_process("U"));
  r = RunSidecar::read(checkpoint);
  check(r.ok && r.record.run_name == "U" && r.record.lineage.empty(),
        "write replaces the sidecar: the old lineage is gone");

  r = RunSidecar::read(with_sidecar("by_hand", "run_name=R\n\nrun_id=x_R\n"));
  check(r.ok && r.record.run_name == "R" && r.record.run_id == "x_R",
        "key=value format: any key order, blank lines skipped");
  r = RunSidecar::read(with_sidecar("name_only", "run_name=R\n"));
  check(r.ok && r.record.run_name == "R" && r.record.run_id.empty(),
        "key=value format: run_name alone is enough");
  r = RunSidecar::read(
      with_sidecar("lineage_order", "run_name=R\nlineage.1.path=/b\nlineage.1.sha256=b\n"
                                    "lineage.0.sha256=a\nlineage.0.path=/a\n"));
  check(r.ok && r.record.lineage.size() == 2 && r.record.lineage[0].path == "/a" &&
            r.record.lineage[1].path == "/b" && r.record.lineage[0].run_name.empty(),
        "lineage entries are ordered by index; run_name is optional");
}

void test_malformed() {
  check_malformed("empty", "", "empty");
  check_malformed("blank", "\n\n", "empty");
  check_malformed("no_run_name", "run_id=x_R\n", "no run_name");
  check_malformed("empty_run_name", "run_name=\n", "no run_name");
  check_malformed("unknown_key", "run_name=R\nowner=R\n", "unknown key owner");
  check_malformed("not_key_value", "run_name=R\njust text\n", "is not key=value");
  check_malformed("two_plain_lines", "a_R\nb_R\n", "is not key=value");
  check_malformed("lineage_no_index", "run_name=R\nlineage.path=/a\n",
                  "malformed key lineage.path");
  check_malformed("lineage_bad_index", "run_name=R\nlineage.x.path=/a\n",
                  "malformed key lineage.x.path");
  check_malformed("lineage_gap", "run_name=R\nlineage.1.path=/a\nlineage.1.sha256=a\n",
                  "lineage entry 0 is missing");
  check_malformed("lineage_no_sha",
                  "run_name=R\nlineage.0.path=/a\nlineage.0.run_name=S\n",
                  "lineage entry 0 has no path or sha256");
  check_malformed("lineage_no_path", "run_name=R\nlineage.0.sha256=a\n",
                  "lineage entry 0 has no path or sha256");
  check_malformed("lineage_unknown_field",
                  "run_name=R\nlineage.0.path=/a\nlineage.0.sha256=a\nlineage.0.size=3\n",
                  "unknown field lineage.0.size");
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " <scratch dir>\n";
    return 2;
  }
  g_dir = argv[1];
  std::filesystem::remove_all(g_dir);
  std::filesystem::create_directories(g_dir);

  test_helpers();
  test_missing();
  test_legacy();
  test_new_format();
  test_malformed();

  std::cout << (g_failures == 0 ? "run_sidecar: all passed\n"
                                : "run_sidecar: " + std::to_string(g_failures) + " failed\n");
  return g_failures == 0 ? 0 : 1;
}
