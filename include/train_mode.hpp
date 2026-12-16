// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <types.hpp>

#include <array>
#include <string>
#include <utility>

// The train modes as written on the command line, `litnicelm train <mode>`.
namespace train_mode {

inline constexpr std::array<std::pair<const char *, TrainMode>, 8> kNames = {{
    {"fresh_new", TrainMode::FreshNew},
    {"fresh_overwrite", TrainMode::FreshOverwrite},
    {"resume", TrainMode::Resume},
    {"init_from_new", TrainMode::InitFromNew},
    {"init_from_overwrite", TrainMode::InitFromOverwrite},
    {"resave_resume", TrainMode::ResaveResume},
    {"resave_init_from", TrainMode::ResaveInitFrom},
    {"dry_run", TrainMode::DryRun},
}};

inline std::string name(TrainMode mode) {
  for (const auto &[text, value] : kNames) {
    if (value == mode) {
      return text;
    }
  }
  return "none";
}

// TrainMode::None when text names no mode.
inline TrainMode parse(const std::string &text) {
  for (const auto &[name_text, value] : kNames) {
    if (text == name_text) {
      return value;
    }
  }
  return TrainMode::None;
}

// "fresh_new|fresh_overwrite|...".
inline std::string list() {
  std::string out;
  for (const auto &entry : kNames) {
    out += (out.empty() ? "" : "|") + std::string(entry.first);
  }
  return out;
}

inline bool is_resave(TrainMode mode) {
  return mode == TrainMode::ResaveResume || mode == TrainMode::ResaveInitFrom;
}
inline bool loads_latest(TrainMode mode) {
  return mode == TrainMode::Resume || mode == TrainMode::ResaveResume;
}
inline bool loads_source(TrainMode mode) {
  return mode == TrainMode::InitFromNew || mode == TrainMode::InitFromOverwrite ||
         mode == TrainMode::ResaveInitFrom;
}
inline bool overwrites(TrainMode mode) {
  return mode == TrainMode::FreshOverwrite || mode == TrainMode::InitFromOverwrite;
}
// Modes that start a new run in the run's own files and so must not find
// them.
inline bool requires_new(TrainMode mode) {
  return mode == TrainMode::FreshNew || mode == TrainMode::InitFromNew;
}

} // namespace train_mode
