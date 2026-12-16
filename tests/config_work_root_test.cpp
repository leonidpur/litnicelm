// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

// ${LITNICELM_WORK_ROOT} in config path values: a checked-in config is
// rewritten to use the variable in every path key, the three tracking sink
// path options are added, and loading must yield absolute paths under the root
// taken from the environment. An unset or empty variable is an error, even for
// a config without the variable; a non-path key keeps the text verbatim;
// another variable is rejected.
//
// Usage: litnice_config_work_root_test <tmp dir> <config.yaml>

#include <config.hpp>
#include <litnicelm_utils/path_expander.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace {

int failures = 0;

void expect(bool ok, const std::string &what) {
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << what << "\n";
  failures += !ok;
}

std::string read_file(const std::string &path) {
  std::ifstream in(path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string replace_all(std::string s, const std::string &from, const std::string &to) {
  for (size_t pos = s.find(from); pos != std::string::npos;
       pos = s.find(from, pos + to.size())) {
    s.replace(pos, from.size(), to);
  }
  return s;
}

bool under(const std::string &path, const std::string &root) {
  return path.rfind(root + "/", 0) == 0;
}

std::string tracking_option(const Config &cfg, const std::string &key) {
  for (const auto &[k, v] : cfg.tracking.options) {
    if (k == key) {
      return v;
    }
  }
  return "<missing>";
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "usage: " << argv[0] << " <tmp dir> <config.yaml>\n";
    return 2;
  }
  const std::filesystem::path tmp = argv[1];
  std::filesystem::create_directories(tmp);

  // The checked-in config writes its paths with the variable already; an
  // absolute spelling of the author's root is normalized for older copies.
  std::string text = replace_all(read_file(argv[2]), "/mnt/ext_ssd/litnicelm",
                                 "${LITNICELM_WORK_ROOT}");
  text += "\ntracking:\n"
          "  tensorboard.dir: \"${LITNICELM_WORK_ROOT}/probe/tb\"\n"
          "  runs.dir: \"${LITNICELM_WORK_ROOT}/probe/runs\"\n"
          "  journal.path: \"${LITNICELM_WORK_ROOT}/probe/journal.txt\"\n";
  const std::string with_var = (tmp / "with_var.yaml").string();
  std::ofstream(with_var) << text;

  const std::string root = "/tmp/litnicelm_work_root_test";
  try {
    setenv(PathExpander::kVariable, root.c_str(), 1);
    const Config cfg = Config::load_from_file(with_var);
    expect(under(cfg.checkpoint.latest, root) &&
               under(cfg.checkpoint.best, root) &&
               under(cfg.paths.journal_file, root),
           "checkpoint.* and paths.* expand under the root from the environment");
    expect(under(cfg.tokenizer.bpe_corpus_file, root) &&
               under(cfg.tokenizer.bpe_artifacts_dir, root),
           "tokenizer.training_corpus and artifacts_dir expand");
    expect(under(cfg.tokenization.input_corpus, root) &&
               under(cfg.tokenization.output_binary, root),
           "tokenization.input_corpus and output_binary expand");
    expect(tracking_option(cfg, "tensorboard.dir") == root + "/probe/tb" &&
               tracking_option(cfg, "runs.dir") == root + "/probe/runs" &&
               tracking_option(cfg, "journal.path") == root + "/probe/journal.txt",
           "tracking.tensorboard.dir, runs.dir and journal.path expand");
  } catch (const std::exception &e) {
    expect(false, std::string("load with variable: ") + e.what());
  }

  // Unset or empty: an error naming the variable, also without ${...}.
  const std::string absolute = (tmp / "absolute.yaml").string();
  std::ofstream(absolute) << replace_all(text, "${LITNICELM_WORK_ROOT}", root);
  const auto missing = [&](const std::string &path) {
    try {
      Config::load_from_file(path);
    } catch (const std::exception &e) {
      return std::string(e.what()).find(PathExpander::kMissing) != std::string::npos;
    }
    return false;
  };
  unsetenv(PathExpander::kVariable);
  expect(missing(with_var) && missing(absolute),
         "unset variable is an error, with or without ${...} in the config");
  setenv(PathExpander::kVariable, "", 1);
  expect(missing(with_var), "empty variable is an error");
  setenv(PathExpander::kVariable, root.c_str(), 1);

  const std::string verbatim = (tmp / "verbatim.yaml").string();
  std::ofstream(verbatim) << replace_all(
      read_file(argv[2]), "prompt: \"", "prompt: \"${LITNICELM_WORK_ROOT} ");
  try {
    const Config cfg = Config::load_from_file(verbatim);
    expect(cfg.inference.prompt.rfind("${LITNICELM_WORK_ROOT} ", 0) == 0,
           "non-path keys keep ${...} verbatim");
  } catch (const std::exception &e) {
    expect(false, std::string("load with variable in prompt: ") + e.what());
  }

  const std::string unknown = (tmp / "unknown_var.yaml").string();
  std::ofstream(unknown) << replace_all(text, "${LITNICELM_WORK_ROOT}", "${HOME}");
  bool rejected = false;
  try {
    Config::load_from_file(unknown);
  } catch (const std::exception &e) {
    const std::string msg = e.what();
    rejected = msg.find("line ") != std::string::npos &&
               msg.find("${HOME}") != std::string::npos;
  }
  expect(rejected, "unknown variable is rejected with line and key");

  std::cout << (failures == 0 ? "All work-root config tests passed.\n"
                              : "Work-root config tests FAILED.\n");
  return failures == 0 ? 0 : 1;
}
