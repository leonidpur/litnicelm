// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <cstdint>
#include <string>
#include <vector>

// The hook points and positions of a hook run (docs/HOOKS.md), from the
// interp plugin's options `layers` and `positions`, and the size of the data
// it will write. Points are residual-stream points 0..n_layers; positions are
// "all" (every token of each prompt) or a list of absolute (>= 0) or
// from-the-end (-1 = last token) positions, the same list for every prompt.
namespace hook_spec {

// "0-8", "0,4,8", "all" (0..n_layers) or a mix such as "0,2-4": sorted,
// unique, each in [0, n_layers]. Throws std::runtime_error otherwise.
std::vector<int> parse_points(const std::string &spec, int n_layers);

struct PositionSpec {
  bool all = false;          // every position of each prompt
  std::vector<int64_t> list; // when !all: order kept, unique
};

// "all", or a comma list of integers (order kept; duplicates refused).
PositionSpec parse_positions(const std::string &spec);

// position for a prompt of seq_len tokens: p >= 0 as is, p < 0 as seq_len + p.
// Throws when the result is outside [0, seq_len); `what` names the caller.
int64_t resolve_position(int64_t position, int64_t seq_len,
                         const std::string &what);

// The absolute positions captured for a prompt of seq_len tokens:
// 0..seq_len-1 for "all", else each list entry resolved.
std::vector<int64_t> resolve_positions(const PositionSpec &spec, int64_t seq_len,
                                       const std::string &what);

// The data a run will write, known before its first prompt: one row (all
// points of one position of one prompt, F32) per captured position.
struct CapturePlan {
  uint64_t rows = 0;            // over all prompts
  uint64_t max_prompt_rows = 0; // the largest prompt's rows
  uint64_t bytes = 0;           // rows * n_points * d_model * 4
};

// Resolves every prompt's positions (throwing, naming the prompt, when one
// is outside it) and sums the rows. prompt_tokens: each prompt's length.
CapturePlan plan_capture(const PositionSpec &spec, uint64_t n_points, uint64_t d_model,
                         const std::vector<uint32_t> &prompt_tokens);

// A byte size: an integer, optionally followed by KiB, MiB or GiB, > 0.
uint64_t parse_byte_size(const std::string &text, const std::string &what);

} // namespace hook_spec
