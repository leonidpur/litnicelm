// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <cstdint>
#include <fstream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// A file hook_run.json names, with the sha256 of its bytes.
struct HashedFile {
  std::string path;
  std::string sha256;
};

// One of the final position's most likely next tokens.
struct TopToken {
  int32_t id = 0;
  std::string token;
  float logit = 0.0f;
  double prob = 0.0;
};

struct CapturedPrompt {
  std::vector<int32_t> ids;
  std::vector<int64_t> positions_abs; // one data row each
  int64_t top_k_position = 0;         // the position top_k predicts from
  std::vector<TopToken> top_k;
};

// What hook_run.json records besides the prompts and the data layout.
struct HookRunRecord {
  // producer: what wrote this output
  std::string plugin;
  HashedFile plugin_file;
  std::string command;
  std::vector<std::pair<std::string, std::string>> options; // as given
  std::string started_utc; // ISO-8601
  double seconds = 0.0;
  // what was captured
  std::vector<int> points;
  std::string positions; // the option as given: "all" or a list
  int64_t d_model = 0;
  uint32_t n_layers = 0;
  uint32_t vocab_size = 0;
  std::string position_encoding;
  std::string precision;
  std::string activation_dtype; // "f32" | "bf16"
  // provenance
  HashedFile config;
  HashedFile checkpoint;
  HashedFile binary;
  std::optional<HashedFile> backend_plugin; // none: in-process CPU backend
  std::string prompts_file;
};

// The hook-run output directory (docs/HOOKS.md), format
// litnicelm-hook-run-v2:
//   hook_run.f32   little-endian float32, C order, [n_rows, n_points, d_model]:
//                  one row per captured (prompt, position), prompts in order;
//                  prompt i owns rows row_offset .. row_offset + n_rows - 1;
//   hook_run.json  producer, model, provenance, data layout and per-prompt
//                  ids, positions, row offsets and the engine's top-k;
//   vocab.json     the token strings, index = id.
// Everything is written to <out_dir>.partial and renamed to out_dir by
// finish(); a run that does not finish leaves no out_dir (the destructor
// removes the partial directory).
class CaptureWriter {
public:
  // Refuses an out_dir that exists and is not empty, and a leftover
  // <out_dir>.partial.
  explicit CaptureWriter(const std::string &out_dir);
  ~CaptureWriter();
  CaptureWriter(const CaptureWriter &) = delete;
  CaptureWriter &operator=(const CaptureWriter &) = delete;

  // rows: the prompt's [positions_abs.size(), n_points, d_model] values.
  void add_prompt(const std::vector<float> &rows, CapturedPrompt prompt);
  size_t prompts() const { return prompts_.size(); }

  // Writes hook_run.json and vocab.json and moves the directory into place;
  // call once, after the last prompt.
  void finish(const HookRunRecord &record, const std::vector<std::string> &vocab);

private:
  std::string hook_run_json(const HookRunRecord &r) const;

  std::string out_dir_;
  std::string partial_dir_;
  std::ofstream data_;
  std::vector<CapturedPrompt> prompts_;
  std::vector<uint64_t> row_offsets_;
  uint64_t rows_ = 0;
  uint64_t bytes_ = 0;
  bool finished_ = false;
};
