// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <string>

#include <config.hpp>
#include <train_mode.hpp>

#include <cstdint>

// What this invocation will do, derived once from config and command.
struct TrainingPlan {
  TrainMode mode = TrainMode::None;
  uint32_t last_epoch = 0;  // training.num_epochs_train or num_epochs_dry_run
  // --stop_after_epoch: end this invocation after that epoch, as if
  // interrupted; the LR schedule still spans last_epoch. 0: no early stop.
  uint32_t stop_after_epoch = 0;
  // --resave: the resave modes write the loaded state here and train
  // nothing.
  std::string resave_path;

  // Estimates timing; saves no checkpoints.
  bool dry_run() const { return mode == TrainMode::DryRun; }
  bool resave() const { return train_mode::is_resave(mode); }

  static TrainingPlan from(const Config &cfg, const Command &cmd) {
    TrainingPlan plan;
    plan.mode = cmd.train_mode;
    plan.last_epoch = plan.dry_run() ? cfg.training.num_epochs_dry_run
                                     : cfg.training.num_epochs_train;
    plan.stop_after_epoch = cmd.stop_after_epoch;
    plan.resave_path = cmd.resave_path;
    return plan;
  }
};
