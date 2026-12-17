// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "hook_spec.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>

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
  const std::string what = "--layers " + spec;
  if (spec == "all") {
    std::vector<int> all(static_cast<size_t>(n_layers) + 1);
    for (int i = 0; i <= n_layers; ++i) {
      all[static_cast<size_t>(i)] = i;
    }
    return all;
  }
  if (spec.empty()) {
    throw std::runtime_error("--layers: empty");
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

std::vector<int64_t> parse_positions(const std::string &spec) {
  const std::string what = "--positions " + spec;
  if (spec.empty()) {
    throw std::runtime_error("--positions: empty");
  }
  std::vector<int64_t> out;
  for (const std::string &item : split(spec, ',')) {
    const int64_t p = parse_int(item, what);
    if (std::find(out.begin(), out.end(), p) != out.end()) {
      throw std::runtime_error(what + ": position " + item + " given twice");
    }
    out.push_back(p);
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

} // namespace hook_spec

OverrideFile OverrideFile::load(const std::string &path, int64_t d_model,
                                int n_layers) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("override file: cannot read " + path);
  }
  OverrideFile file;
  std::set<std::tuple<int64_t, int, int64_t>> seen;
  std::string line;
  size_t line_no = 0;
  while (std::getline(in, line)) {
    ++line_no;
    const std::string where = path + ":" + std::to_string(line_no);
    if (line_no == 1) {
      if (line != kFormatLine) {
        throw std::runtime_error(where + ": first line must be \"" +
                                 std::string(kFormatLine) + "\"");
      }
      continue;
    }
    const size_t hash = line.find('#');
    if (hash != std::string::npos) {
      line.resize(hash);
    }
    std::istringstream fields(line);
    std::string prompt_text;
    if (!(fields >> prompt_text)) {
      continue; // blank or comment-only line
    }
    std::string layer_text;
    std::string position_text;
    if (!(fields >> layer_text >> position_text)) {
      throw std::runtime_error(where + ": expected <prompt|*> <layer> <position> "
                               "<d_model floats>");
    }
    OverrideEntry e;
    if (prompt_text == "*") {
      e.prompt = OverrideEntry::kAllPrompts;
    } else {
      e.prompt = parse_int(prompt_text, where + " prompt");
      if (e.prompt < 0) {
        throw std::runtime_error(where + ": prompt index must be >= 0 or *");
      }
    }
    const int64_t layer = parse_int(layer_text, where + " layer");
    if (layer < 0 || layer > n_layers) {
      throw std::runtime_error(where + ": layer " + layer_text + " outside 0.." +
                               std::to_string(n_layers));
    }
    e.point = static_cast<int>(layer);
    e.position = parse_int(position_text, where + " position");
    e.vector.reserve(static_cast<size_t>(d_model));
    std::string value;
    while (fields >> value) {
      errno = 0;
      char *end = nullptr;
      const float v = std::strtof(value.c_str(), &end);
      if (errno != 0 || end != value.c_str() + value.size() || !std::isfinite(v)) {
        throw std::runtime_error(where + ": not a finite float: \"" + value + "\"");
      }
      e.vector.push_back(v);
    }
    if (static_cast<int64_t>(e.vector.size()) != d_model) {
      throw std::runtime_error(where + ": " + std::to_string(e.vector.size()) +
                               " floats, expected d_model = " +
                               std::to_string(d_model));
    }
    if (!seen.insert({e.prompt, e.point, e.position}).second) {
      throw std::runtime_error(where + ": (prompt, layer, position) given twice");
    }
    file.entries_.push_back(std::move(e));
  }
  if (line_no == 0) {
    throw std::runtime_error("override file: empty " + path);
  }
  return file;
}

std::vector<const OverrideEntry *> OverrideFile::for_prompt(size_t index) const {
  std::vector<const OverrideEntry *> out;
  for (const OverrideEntry &e : entries_) {
    if (e.prompt == OverrideEntry::kAllPrompts ||
        e.prompt == static_cast<int64_t>(index)) {
      out.push_back(&e);
    }
  }
  return out;
}

size_t OverrideFile::max_per_prompt(size_t n_prompts) const {
  size_t most = 0;
  for (size_t i = 0; i < n_prompts; ++i) {
    most = std::max(most, for_prompt(i).size());
  }
  return most;
}
