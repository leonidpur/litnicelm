// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "train_mode_policy.hpp"

#include "checkpoint_files.hpp"
#include "run_sidecar.hpp"
#include <train_mode.hpp>

#include <filesystem>
#include <utility>

TrainModePolicy::TrainModePolicy(const Config &cfg, TrainMode mode, std::string run_name,
                                 std::string resave_path,
                                 const CheckpointInitializer &initializer)
    : cfg_(cfg), mode_(mode), mode_name_("train " + train_mode::name(mode)),
      run_name_(std::move(run_name)), resave_path_(std::move(resave_path)),
      initializer_(initializer) {}

void TrainModePolicy::check() const {
  if (mode_ == TrainMode::None) {
    throw CheckpointError("train needs a mode: " + train_mode::list());
  }
  check_source_allowed();
  if (train_mode::loads_source(mode_)) {
    initializer_.check_source();
  }
  if (train_mode::requires_new(mode_)) {
    check_new();
  }
  if (train_mode::overwrites(mode_)) {
    check_owned("checkpoint.latest", cfg_.checkpoint.latest);
    check_owned("checkpoint.best", cfg_.checkpoint.best);
  }
  if (train_mode::loads_latest(mode_)) {
    check_resume();
  }
  if (train_mode::is_resave(mode_)) {
    check_resave_path();
  }
}

void TrainModePolicy::check_source_allowed() const {
  const bool has_source = !cfg_.checkpoint.source.empty();
  if (train_mode::loads_source(mode_) && !has_source) {
    throw CheckpointError(mode_name_ + " needs checkpoint.source, the checkpoint whose "
                                       "weights the run starts from");
  }
  const bool random_init = mode_ == TrainMode::FreshNew ||
                           mode_ == TrainMode::FreshOverwrite || mode_ == TrainMode::DryRun;
  if (random_init && has_source) {
    throw CheckpointError(mode_name_ + " starts from random weights, but checkpoint.source " +
                          cfg_.checkpoint.source +
                          " is set: remove it, or use train init_from_new|init_from_overwrite");
  }
}

void TrainModePolicy::check_new() const {
  for (const auto &[key, path] : {std::pair<const char *, const std::string &>{
                                      "checkpoint.latest", cfg_.checkpoint.latest},
                                  {"checkpoint.best", cfg_.checkpoint.best}}) {
    if (std::filesystem::exists(path)) {
      const std::string overwrite =
          mode_ == TrainMode::FreshNew ? "fresh_overwrite" : "init_from_overwrite";
      throw CheckpointError(mode_name_ + " starts a new run, but " + key + " " + path +
                            " exists: use train resume to continue it, or train " +
                            overwrite + " to replace it");
    }
  }
}

void TrainModePolicy::check_owned(const char *key, const std::string &path) const {
  if (!std::filesystem::exists(path)) {
    return;
  }
  const RunSidecarRead sidecar = RunSidecar::read(path);
  if (!sidecar.ok) {
    throw CheckpointError(mode_name_ + " refuses to replace " + key + " " + path +
                          ": its owner is unknown (" + sidecar.error +
                          "); delete it by hand to replace it");
  }
  if (sidecar.record.run_name != run_name_) {
    throw CheckpointError(mode_name_ + " refuses to replace " + key + " " + path +
                          ": it belongs to run \"" + sidecar.record.run_name +
                          "\", not this run \"" + run_name_ +
                          "\" (the config file's name); point " + key +
                          " at this run's own file, or delete it by hand");
  }
}

void TrainModePolicy::check_resume() const {
  const std::string &latest = cfg_.checkpoint.latest;
  if (!std::filesystem::is_regular_file(latest)) {
    throw CheckpointError(mode_name_ + " needs checkpoint.latest " + latest +
                          ", which does not exist; there is no fallback to a fresh "
                          "start (use train fresh_new or init_from_new to start one)");
  }
  if (!cfg_.checkpoint.source.empty()) {
    check_lineage();
  }
}

void TrainModePolicy::check_lineage() const {
  const std::string &latest = cfg_.checkpoint.latest;
  const std::string &source = cfg_.checkpoint.source;
  const RunSidecarRead sidecar = RunSidecar::read(latest);
  if (!sidecar.ok || sidecar.record.lineage.empty()) {
    throw CheckpointError(
        mode_name_ + ": checkpoint.source " + source + " is set, but " + latest +
        " records no lineage (" + (sidecar.ok ? "started without init_from" : sidecar.error) +
        "); remove checkpoint.source from the config to resume a checkpoint without "
        "lineage");
  }
  const LineageEntry &parent = sidecar.record.lineage.front();
  if (!checkpoint_files::same_file(parent.path, source)) {
    throw CheckpointError(mode_name_ + ": checkpoint.source " + source + " is not the source " +
                          parent.path + " that " + latest + " was started from");
  }
  std::string sha;
  try {
    sha = checkpoint_files::sha256(source);
  } catch (const CheckpointError &e) {
    throw CheckpointError(mode_name_ + ": checkpoint.source: " + e.what() +
                          ", so it cannot be checked against the lineage of " + latest);
  }
  if (sha != parent.sha256) {
    throw CheckpointError(mode_name_ + ": checkpoint.source " + source + " has sha256 " + sha +
                          ", but " + latest + " was started from sha256 " + parent.sha256);
  }
}

void TrainModePolicy::check_resave_path() const {
  for (const auto &[key, path] : {std::pair<const char *, const std::string &>{
                                      "checkpoint.latest", cfg_.checkpoint.latest},
                                  {"checkpoint.best", cfg_.checkpoint.best},
                                  {"checkpoint.source", cfg_.checkpoint.source}}) {
    if (checkpoint_files::same_file(resave_path_, path)) {
      throw CheckpointError(mode_name_ + ": --resave " + resave_path_ + " is " + key + " " +
                            path + "; a resave never writes the run's checkpoints");
    }
  }
  if (std::filesystem::exists(resave_path_)) {
    throw CheckpointError(mode_name_ + ": --resave " + resave_path_ + " exists");
  }
}
