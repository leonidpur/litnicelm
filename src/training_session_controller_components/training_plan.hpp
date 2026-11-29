// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <stdexcept>
#include <string>

#include <config.hpp>

#include <cstdint>

enum class RunMode {
  Train,
  DryRun,  // estimates timing; saves no checkpoints
};

// What this invocation will do, derived once from config and command.
struct TrainingPlan {
  RunMode mode = RunMode::Train;
  uint32_t last_epoch = 0;  // training.num_epochs_train or num_epochs_dry_run
  // --stop_after_epoch: end this invocation after that epoch, as if
  // interrupted; the LR schedule still spans last_epoch. 0: no early stop.
  uint32_t stop_after_epoch = 0;
  // --resave_checkpoint: write the restored state here and train nothing.
  // Empty: train as usual.
  std::string resave_path;

  bool dry_run() const { return mode == RunMode::DryRun; }
  bool resave() const { return !resave_path.empty(); }

  static TrainingPlan from(const Config &cfg, const Command &cmd) {
    TrainingPlan plan;
    plan.mode = (cmd.target == Command::Target::DRY_RUN || cfg.training.dry_run)
                    ? RunMode::DryRun
                    : RunMode::Train;
    plan.last_epoch = plan.dry_run() ? cfg.training.num_epochs_dry_run
                                     : cfg.training.num_epochs_train;
    plan.stop_after_epoch = cmd.stop_after_epoch;
    plan.resave_path = cmd.resave_checkpoint_path;
    if (plan.resave() && plan.dry_run()) {
      throw std::runtime_error("--resave_checkpoint is not allowed in a dry run");
    }
    return plan;
  }
};
