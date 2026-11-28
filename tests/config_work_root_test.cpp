// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

// ${LITNICELM_WORK_ROOT} in config path values: a checked-in config is
// rewritten to use the variable in every path key, the two tracking sink path
// options are added, and loading must yield absolute paths under the root
// taken from the environment. An unset or empty variable falls back to the default
// root; a non-path key keeps the text verbatim; another variable is rejected.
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

  // Every path value in the checked-in config starts with the default root,
  // written either absolutely or already as the variable.
  std::string text = replace_all(read_file(argv[2]), PathExpander::kDefaultRoot,
                                 "${LITNICELM_WORK_ROOT}");
  text += "\ntracking:\n"
          "  tensorboard.dir: \"${LITNICELM_WORK_ROOT}/probe/tb\"\n"
          "  journal.path: \"${LITNICELM_WORK_ROOT}/probe/journal.txt\"\n";
  const std::string with_var = (tmp / "with_var.yaml").string();
  std::ofstream(with_var) << text;

  try {
    const std::string root = "/tmp/litnicelm_work_root_test";
    setenv(PathExpander::kVariable, root.c_str(), 1);
    const Config cfg = Config::load_from_file(with_var);
    expect(under(cfg.paths.model_file_latest, root) &&
               under(cfg.paths.model_file_best, root) &&
               under(cfg.paths.journal_file, root),
           "paths.* expand under the root from the environment");
    expect(under(cfg.tokenizer.bpe_corpus_file, root) &&
               under(cfg.tokenizer.bpe_artifacts_dir, root),
           "tokenizer.training_corpus and artifacts_dir expand");
    expect(under(cfg.tokenization.input_corpus, root) &&
               under(cfg.tokenization.output_binary, root),
           "tokenization.input_corpus and output_binary expand");
    expect(tracking_option(cfg, "tensorboard.dir") == root + "/probe/tb" &&
               tracking_option(cfg, "journal.path") == root + "/probe/journal.txt",
           "tracking.tensorboard.dir and tracking.journal.path expand");

    unsetenv(PathExpander::kVariable);
    const Config fallback = Config::load_from_file(with_var);
    expect(under(fallback.paths.model_file_best, PathExpander::kDefaultRoot),
           "unset variable falls back to the default root");

    setenv(PathExpander::kVariable, "", 1);
    const Config empty = Config::load_from_file(with_var);
    expect(under(empty.paths.model_file_best, PathExpander::kDefaultRoot),
           "empty variable falls back to the default root");
    unsetenv(PathExpander::kVariable);
  } catch (const std::exception &e) {
    expect(false, std::string("load with variable: ") + e.what());
  }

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
