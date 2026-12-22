// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <string>

// What `infer` / `infer_batch --hooks <plugin.so> --hooks_config <file.yaml>`
// passes to the inference runtime (docs/HOOKS.md).
struct HookPluginOptions {
  std::string library;      // the plugin .so
  std::string config_file;  // its options, flat YAML
  std::string command;      // "infer" | "infer_batch"
  std::string config_path;  // the run's --config, recorded by the plugin
  std::string prompts_file; // infer_batch only
};
