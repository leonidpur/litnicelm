// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include "checkpoint_initializer.hpp"

#include <config.hpp>

#include <string>

// The preconditions of each train mode that need no loading: which
// checkpoint files must or must not exist, who owns the ones an overwrite
// would replace, the --resave path, whether checkpoint.source is allowed and
// whether it matches the lineage of the checkpoint being resumed. Nothing
// falls back to another mode: a failed precondition is an error. cfg and
// initializer must outlive it.
class TrainModePolicy {
public:
  // run_name: this run's identity, the config file's stem.
  TrainModePolicy(const Config &cfg, TrainMode mode, std::string run_name,
                  std::string resave_path, const CheckpointInitializer &initializer);

  // Throws CheckpointError naming the mode and the problem.
  void check() const;

private:
  void check_source_allowed() const;
  void check_new() const;
  void check_owned(const char *key, const std::string &path) const;
  void check_resume() const;
  void check_lineage() const;
  void check_resave_path() const;

  const Config &cfg_;
  const TrainMode mode_;
  const std::string mode_name_;
  const std::string run_name_;
  const std::string resave_path_;
  const CheckpointInitializer &initializer_;
};
