// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <cstdint>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

// A file the manifest names, with the sha256 of its bytes.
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
  std::vector<int64_t> positions_abs;
  std::vector<TopToken> top_k;
};

// What manifest.json records besides the prompts.
struct CaptureManifest {
  std::vector<int> layers;
  std::vector<int64_t> positions;
  int64_t d_model = 0;
  uint32_t n_layers = 0;
  uint32_t vocab_size = 0;
  std::string position_encoding;
  std::string precision;
  HashedFile config;
  HashedFile checkpoint;
  HashedFile binary;
  std::optional<HashedFile> backend_plugin; // none: in-process CPU backend
  std::optional<HashedFile> override_file;
  size_t override_entries = 0;
  std::string prompts_file;
};

// The output directory of `litnicelm capture` (docs/HOOKS.md):
// capture.f32 (little-endian float32, C order, [n_prompts, n_layers,
// n_positions, d_model]), written one prompt at a time, and manifest.json.
class CaptureWriter {
public:
  // Creates out_dir; refuses one that exists and is not empty.
  explicit CaptureWriter(const std::string &out_dir);

  // capture: one prompt's [n_layers, n_positions, d_model] values.
  void add_prompt(const std::vector<float> &capture, CapturedPrompt prompt);

  // Writes manifest.json; call once, after the last prompt.
  void finish(const CaptureManifest &manifest);

private:
  std::string manifest_json(const CaptureManifest &m) const;

  std::string out_dir_;
  std::ofstream capture_;
  std::vector<CapturedPrompt> prompts_;
};
