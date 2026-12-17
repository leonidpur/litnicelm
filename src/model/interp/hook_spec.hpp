// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <cstdint>
#include <string>
#include <vector>

// The hook points and positions of a capture run (docs/HOOKS.md). Points
// are residual-stream points 0..n_layers; positions are absolute (>= 0) or
// counted from the end (-1 = last token), the same for every prompt.
namespace hook_spec {

// "0-8", "0,4,8", "all" (0..n_layers) or a mix such as "0,2-4": sorted,
// unique, each in [0, n_layers]. Throws std::runtime_error otherwise.
std::vector<int> parse_points(const std::string &spec, int n_layers);

// Comma list of integers, order kept; duplicates refused.
std::vector<int64_t> parse_positions(const std::string &spec);

// position for a prompt of seq_len tokens: p >= 0 as is, p < 0 as seq_len + p.
// Throws when the result is outside [0, seq_len); `what` names the caller.
int64_t resolve_position(int64_t position, int64_t seq_len,
                         const std::string &what);

} // namespace hook_spec

// One line of an override file: write `vector` into the residual stream at
// (point, position) of prompt `prompt` (kAllPrompts: every prompt).
struct OverrideEntry {
  static constexpr int64_t kAllPrompts = -1;
  int64_t prompt = kAllPrompts;
  int point = 0;
  int64_t position = -1;
  std::vector<float> vector;
};

// Override file, format litnicelm-override-v1 (docs/HOOKS.md): text, first
// line "# litnicelm-override-v1", then one entry per line
//   <prompt|*> <layer> <position> <d_model floats>
// whitespace separated, '#' starts a comment.
class OverrideFile {
public:
  static constexpr const char *kFormatLine = "# litnicelm-override-v1";

  // Throws std::runtime_error naming the line for any malformed entry, a
  // layer outside [0, n_layers], a wrong float count, or the same
  // (prompt, layer, position) twice.
  static OverrideFile load(const std::string &path, int64_t d_model, int n_layers);

  const std::vector<OverrideEntry> &entries() const { return entries_; }
  // The entries that apply to prompt `index` (its own and the '*' ones).
  std::vector<const OverrideEntry *> for_prompt(size_t index) const;
  // The most entries any one of n_prompts prompts gets.
  size_t max_per_prompt(size_t n_prompts) const;

private:
  std::vector<OverrideEntry> entries_;
};
