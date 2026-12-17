// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <config.hpp>

#include <cstdint>
#include <string>

// litnicelm capture (docs/HOOKS.md).
struct CaptureOptions {
  std::string config_path;   // recorded (with its sha256) in the manifest
  std::string checkpoint;    // empty: checkpoint.best
  std::string prompts_file;  // one prompt per line, infer_batch escapes
  std::string layers;        // hook_spec::parse_points
  std::string positions;     // hook_spec::parse_positions
  std::string override_file; // empty: no overrides
  std::string out_dir;
  uint32_t logits_top_k = 10;
};

// Full-prompt forward passes with ResidualHooks; writes capture.f32 and
// manifest.json to options.out_dir.
int run_capture_mode(const Config &cfg, const CaptureOptions &options);
