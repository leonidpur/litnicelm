// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "hook_spec.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace {

// The whole of `text` as an integer; throws naming `what` otherwise.
int64_t parse_int(const std::string &text, const std::string &what) {
  if (text.empty()) {
    throw std::runtime_error(what + ": empty number");
  }
  errno = 0;
  char *end = nullptr;
  const long long v = std::strtoll(text.c_str(), &end, 10);
  if (errno != 0 || end != text.c_str() + text.size()) {
    throw std::runtime_error(what + ": not an integer: \"" + text + "\"");
  }
  return static_cast<int64_t>(v);
}

std::vector<std::string> split(const std::string &text, char sep) {
  std::vector<std::string> out;
  std::string item;
  std::istringstream in(text);
  while (std::getline(in, item, sep)) {
    out.push_back(item);
  }
  if (!text.empty() && text.back() == sep) {
    out.emplace_back();
  }
  return out;
}

} // namespace

namespace hook_spec {

std::vector<int> parse_points(const std::string &spec, int n_layers) {
  const std::string what = "layers: " + spec;
  if (spec == "all") {
    std::vector<int> all(static_cast<size_t>(n_layers) + 1);
    for (int i = 0; i <= n_layers; ++i) {
      all[static_cast<size_t>(i)] = i;
    }
    return all;
  }
  if (spec.empty()) {
    throw std::runtime_error("layers: empty");
  }
  std::set<int> points;
  for (const std::string &item : split(spec, ',')) {
    const size_t dash = item.find('-', 1);
    int64_t lo = 0;
    int64_t hi = 0;
    if (dash == std::string::npos) {
      lo = hi = parse_int(item, what);
    } else {
      lo = parse_int(item.substr(0, dash), what);
      hi = parse_int(item.substr(dash + 1), what);
    }
    if (lo < 0 || hi > n_layers || lo > hi) {
      throw std::runtime_error(what + ": \"" + item + "\" outside 0.." +
                               std::to_string(n_layers) + " or reversed");
    }
    for (int64_t p = lo; p <= hi; ++p) {
      if (!points.insert(static_cast<int>(p)).second) {
        throw std::runtime_error(what + ": layer " + std::to_string(p) +
                                 " given twice");
      }
    }
  }
  return std::vector<int>(points.begin(), points.end());
}

PositionSpec parse_positions(const std::string &spec) {
  const std::string what = "positions: " + spec;
  if (spec.empty()) {
    throw std::runtime_error("positions: empty");
  }
  PositionSpec out;
  if (spec == "all") {
    out.all = true;
    return out;
  }
  for (const std::string &item : split(spec, ',')) {
    const int64_t p = parse_int(item, what);
    if (std::find(out.list.begin(), out.list.end(), p) != out.list.end()) {
      throw std::runtime_error(what + ": position " + item + " given twice");
    }
    out.list.push_back(p);
  }
  return out;
}

int64_t resolve_position(int64_t position, int64_t seq_len,
                         const std::string &what) {
  const int64_t abs = position >= 0 ? position : seq_len + position;
  if (abs < 0 || abs >= seq_len) {
    throw std::runtime_error(what + ": position " + std::to_string(position) +
                             " outside a prompt of " + std::to_string(seq_len) +
                             " tokens");
  }
  return abs;
}

std::vector<int64_t> resolve_positions(const PositionSpec &spec, int64_t seq_len,
                                       const std::string &what) {
  std::vector<int64_t> out;
  if (spec.all) {
    for (int64_t p = 0; p < seq_len; ++p) {
      out.push_back(p);
    }
    return out;
  }
  for (int64_t p : spec.list) {
    out.push_back(resolve_position(p, seq_len, what));
  }
  return out;
}

CapturePlan plan_capture(const PositionSpec &spec, uint64_t n_points, uint64_t d_model,
                         const std::vector<uint32_t> &prompt_tokens) {
  CapturePlan plan;
  for (size_t i = 0; i < prompt_tokens.size(); ++i) {
    const uint64_t rows =
        resolve_positions(spec, prompt_tokens[i], "prompt " + std::to_string(i)).size();
    plan.rows += rows;
    plan.max_prompt_rows = std::max(plan.max_prompt_rows, rows);
  }
  plan.bytes = plan.rows * n_points * d_model * sizeof(float);
  return plan;
}

uint64_t parse_byte_size(const std::string &text, const std::string &what) {
  static const std::pair<const char *, uint64_t> kUnits[] = {
      {"KiB", 1ull << 10}, {"MiB", 1ull << 20}, {"GiB", 1ull << 30}};
  std::string number = text;
  uint64_t unit = 1;
  for (const auto &[suffix, size] : kUnits) {
    const std::string sfx(suffix);
    if (text.size() > sfx.size() && text.compare(text.size() - sfx.size(), sfx.size(), sfx) == 0) {
      number = text.substr(0, text.size() - sfx.size());
      unit = size;
    }
  }
  const int64_t v = parse_int(number, what);
  if (v <= 0 || static_cast<uint64_t>(v) > UINT64_MAX / unit) {
    throw std::runtime_error(what + ": must be a positive size, got \"" + text + "\"");
  }
  return static_cast<uint64_t>(v) * unit;
}

} // namespace hook_spec
