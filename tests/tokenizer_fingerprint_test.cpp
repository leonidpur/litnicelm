// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

// Checks checkpoint_tokenizer_fingerprint: files in tokenizer.artifacts_dir
// that are not the tokenizer's own (a journal, a dataset, a subdirectory) do
// not change it; the tokenizer's own files and config fields do; a directory
// holding only the tokenizer's files gives the value the earlier every-file
// fingerprint gave, so existing .tokfp sidecars still match; and without an
// artifacts_dir, bpe_vocab_file and bpe_merges_file are hashed as before.
// Usage: litnice_tokenizer_fingerprint_test <scratch dir>

#include "checkpoint.hpp"
#include "tokenizer_artifacts.hpp"

#include <config.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void check(bool ok, const std::string &what) {
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << what << "\n";
  if (!ok) {
    ++g_failures;
  }
}

void write_file(const fs::path &path, const std::string &text) {
  std::ofstream(path, std::ios::binary | std::ios::trunc) << text;
}

void append_file(const fs::path &path, const std::string &text) {
  std::ofstream(path, std::ios::binary | std::ios::app) << text;
}

Config tokenizer_config(const std::string &type, uint32_t vocab, const std::string &boundary,
                        const fs::path &dir) {
  Config cfg{};
  cfg.tokenizer.type = type;
  cfg.tokenizer.target_vocab_size = vocab;
  cfg.tokenizer.inter_file_boundary = boundary;
  cfg.tokenizer.bpe_artifacts_dir = dir.string();
  return cfg;
}

// only_seen_chars: char_seen.json is its only artifact.
void test_only_seen_chars(const fs::path &root) {
  const fs::path dir = root / "only_seen_chars";
  fs::create_directories(dir);
  write_file(dir / "char_seen.json", "{\"chars\":\"abc\"}\n");
  Config cfg = tokenizer_config("only_seen_chars", 128, "", dir);
  const std::string clean = checkpoint_tokenizer_fingerprint(cfg);

  // Computed with the earlier rule (every regular file in artifacts_dir) on
  // this directory: a .tokfp written then still matches.
  check(clean == "61506710b02f52cb",
        "only_seen_chars: tokenizer files only gives the earlier fingerprint (" + clean + ")");

  write_file(dir / "journal.txt", "[2026-12-16 18:38:22] OPERATION: TRAIN_RUN\n");
  check(checkpoint_tokenizer_fingerprint(cfg) == clean,
        "only_seen_chars: a journal written into artifacts_dir does not change it");
  append_file(dir / "journal.txt", "[2026-12-16 18:38:24] OPERATION: TRAIN_RUN\n");
  check(checkpoint_tokenizer_fingerprint(cfg) == clean,
        "only_seen_chars: appending to that journal does not change it");
  write_file(dir / "tokenized_dataset.bin", std::string(64, '\x01'));
  fs::create_directories(dir / "checkpoints");
  write_file(dir / "checkpoints" / "run_latest.ckpt", "weights");
  write_file(dir / "spm.model", "not this tokenizer's file");
  check(checkpoint_tokenizer_fingerprint(cfg) == clean,
        "only_seen_chars: a dataset, a checkpoints/ folder and another tokenizer's file "
        "do not change it");

  write_file(dir / "char_seen.json", "{\"chars\":\"abd\"}\n");
  check(checkpoint_tokenizer_fingerprint(cfg) != clean,
        "only_seen_chars: changing char_seen.json changes it");
  write_file(dir / "char_seen.json", "{\"chars\":\"abc\"}\n");
  check(checkpoint_tokenizer_fingerprint(cfg) == clean,
        "only_seen_chars: restoring char_seen.json restores it");

  cfg.tokenizer.target_vocab_size = 64;
  check(checkpoint_tokenizer_fingerprint(cfg) != clean,
        "only_seen_chars: target_vocab_size is part of it");
  cfg.tokenizer.target_vocab_size = 128;

  const fs::path moved = root / "only_seen_chars_moved" / "tokenizer";
  fs::create_directories(moved);
  fs::copy_file(dir / "char_seen.json", moved / "char_seen.json");
  check(checkpoint_tokenizer_fingerprint(tokenizer_config("only_seen_chars", 128, "", moved)) ==
            clean,
        "only_seen_chars: the same files in another directory give the same fingerprint");
}

// sentencepiece: spm.model and spm.vocab.
void test_sentencepiece(const fs::path &root) {
  const fs::path dir = root / "sentencepiece";
  fs::create_directories(dir);
  write_file(dir / "spm.model", "model-bytes");
  write_file(dir / "spm.vocab", "vocab-bytes");
  const Config cfg = tokenizer_config("sentencepiece", 512, "<|endoftext|>", dir);
  const std::string clean = checkpoint_tokenizer_fingerprint(cfg);
  check(clean == "55da177217c2aea9",
        "sentencepiece: tokenizer files only gives the earlier fingerprint (" + clean + ")");
  check(checkpoint_tokenizer_fingerprint(tokenizer_config("SPM", 512, "<|endoftext|>", dir)) !=
            clean,
        "sentencepiece: the type's spelling is hashed as written (SPM differs), as before");

  write_file(dir / "journal.txt", "run\n");
  write_file(dir / "char_seen.json", "{}");
  write_file(dir / "spm.model.bak", "old model");
  check(checkpoint_tokenizer_fingerprint(cfg) == clean,
        "sentencepiece: a journal, char_seen.json and spm.model.bak do not change it");
  write_file(dir / "spm.vocab", "vocab-bytes, retrained");
  check(checkpoint_tokenizer_fingerprint(cfg) != clean,
        "sentencepiece: changing spm.vocab changes it");
}

void test_own_file_names() {
  using tokenizer_artifacts::own_file_names;
  check(own_file_names("only_seen_chars") == std::vector<std::string>{"char_seen.json"} &&
            own_file_names("Seen_Chars") == std::vector<std::string>{"char_seen.json"},
        "own_file_names: only_seen_chars and its spellings -> char_seen.json");
  check(own_file_names("bpe") == std::vector<std::string>{"spm.model", "spm.vocab"} &&
            own_file_names("spm") == own_file_names("sentencepiece"),
        "own_file_names: bpe/sentencepiece/spm -> spm.model, spm.vocab");
  check(own_file_names("character").empty() && own_file_names("unknown").empty(),
        "own_file_names: character and unknown types have none");
}

// Without an artifacts_dir (empty, or not a directory), bpe_vocab_file and
// bpe_merges_file are hashed, as before the fix.
void test_vocab_and_merges_files(const fs::path &root) {
  const fs::path dir = root / "files";
  fs::create_directories(dir);
  write_file(dir / "vocab.json", "vocab-file-bytes");
  write_file(dir / "merges.txt", "merges-file-bytes");
  Config cfg = tokenizer_config("bpe", 256, "", "");
  cfg.tokenizer.bpe_vocab_file = (dir / "vocab.json").string();
  cfg.tokenizer.bpe_merges_file = (dir / "merges.txt").string();
  const std::string clean = checkpoint_tokenizer_fingerprint(cfg);
  // Computed with the rule before the fix: these two files are unchanged.
  check(clean == "4a53508395de5a69",
        "no artifacts_dir: bpe_vocab_file and bpe_merges_file give the earlier fingerprint (" +
            clean + ")");
  Config missing_dir = cfg;
  missing_dir.tokenizer.bpe_artifacts_dir = (root / "no_such_dir").string();
  check(checkpoint_tokenizer_fingerprint(missing_dir) == clean,
        "artifacts_dir that is not a directory: the same two files are hashed");
  write_file(dir / "journal.txt", "run\n");
  check(checkpoint_tokenizer_fingerprint(cfg) == clean,
        "no artifacts_dir: another file next to them does not change it");
  write_file(dir / "merges.txt", "merges-file-bytes, retrained");
  check(checkpoint_tokenizer_fingerprint(cfg) != clean,
        "no artifacts_dir: changing bpe_merges_file changes it");
  write_file(dir / "merges.txt", "merges-file-bytes");
  write_file(dir / "vocab.json", "vocab-file-bytes, retrained");
  check(checkpoint_tokenizer_fingerprint(cfg) != clean,
        "no artifacts_dir: changing bpe_vocab_file changes it");
}

// A character tokenizer has no artifacts: only the config fields count.
void test_character(const fs::path &root) {
  const fs::path dir = root / "character";
  fs::create_directories(dir);
  const Config cfg = tokenizer_config("character", 256, "", dir);
  const std::string clean = checkpoint_tokenizer_fingerprint(cfg);
  write_file(dir / "journal.txt", "run\n");
  check(checkpoint_tokenizer_fingerprint(cfg) == clean,
        "character: a file in artifacts_dir does not change it");
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " <scratch dir>\n";
    return 2;
  }
  const fs::path root = argv[1];
  fs::remove_all(root);
  fs::create_directories(root);

  test_own_file_names();
  test_only_seen_chars(root);
  test_sentencepiece(root);
  test_character(root);
  test_vocab_and_merges_files(root);

  std::cout << (g_failures == 0
                    ? "tokenizer_fingerprint: all passed\n"
                    : "tokenizer_fingerprint: " + std::to_string(g_failures) + " failed\n");
  return g_failures == 0 ? 0 : 1;
}
