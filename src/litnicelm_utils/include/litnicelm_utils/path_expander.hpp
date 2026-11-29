// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// Expands ${LITNICELM_WORK_ROOT} in path values, so configs can name the
// external work root once instead of spelling out its absolute location.
// The root comes from the environment variable of the same name, which is
// required: unset or empty is an error (docs/FOLDERS.md). Values without "${"
// pass through unchanged; any other variable, or an unterminated "${", is an
// error.

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

class PathExpander {
public:
  static constexpr const char *kVariable = "LITNICELM_WORK_ROOT";
  static constexpr const char *kMissing =
      "LITNICELM_WORK_ROOT is required: the directory for datasets, "
      "checkpoints, logs and run records (see docs/FOLDERS.md)";

  // The value of LITNICELM_WORK_ROOT; throws kMissing when unset or empty.
  static std::string require_root() {
    const char *env = std::getenv(kVariable);
    if (env == nullptr || *env == '\0') {
      throw std::runtime_error(kMissing);
    }
    return env;
  }

  // Root from LITNICELM_WORK_ROOT; throws kMissing when unset or empty.
  static PathExpander from_environment() { return PathExpander(require_root()); }

  // Trailing slashes are dropped, except for the root directory itself.
  explicit PathExpander(std::string root) : root_(std::move(root)) {
    while (root_.size() > 1 && root_.back() == '/') {
      root_.pop_back();
    }
  }

  const std::string &root() const { return root_; }

  std::string expand(const std::string &value) const {
    std::string out;
    size_t pos = 0;
    while (true) {
      const size_t open = value.find("${", pos);
      if (open == std::string::npos) {
        out.append(value, pos, std::string::npos);
        return out;
      }
      const size_t close = value.find('}', open + 2);
      if (close == std::string::npos) {
        throw std::runtime_error("PathExpander: unterminated ${ in path: " + value);
      }
      const std::string name = value.substr(open + 2, close - open - 2);
      if (name != kVariable) {
        throw std::runtime_error("PathExpander: unknown variable ${" + name +
                                 "} in path: " + value + " (only ${" +
                                 kVariable + "} is supported)");
      }
      out.append(value, pos, open - pos);
      out += root_;
      pos = close + 1;
    }
  }

private:
  std::string root_;
};
