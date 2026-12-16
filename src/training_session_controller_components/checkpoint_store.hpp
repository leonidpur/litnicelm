// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include "checkpoint.hpp"
#include "reporters.hpp"
#include "run_sidecar.hpp"
#include "training_observer.hpp"

#include <config.hpp>

#include <optional>
#include <string>
#include <utility>
#include <vector>

class DeviceBackend;
class ModelAlgoFactory;

// Result of loading the latest checkpoint.
struct CheckpointLoad {
  bool ok = false;
  TrainingPosition position;
  CheckpointConvergenceState convergence;
  std::string error;  // why loading failed, when it did
};

// Reads and writes the training checkpoints (checkpoint.latest and
// checkpoint.best) with their tokenizer-fingerprint and run sidecars: every
// save writes the run sidecar from run_record(). Decides nothing about when
// to save or what to load.
class CheckpointStore {
public:
  // algo and reporters must outlive the store; save and load are reported
  // through reporters.
  CheckpointStore(const Config &cfg, const ModelAlgoFactory &algo,
                  const Reporters &reporters);

  const std::string &latest_path() const;
  const std::string &best_path() const;
  bool latest_exists() const;

  // What every save writes to the checkpoint's .run sidecar.
  void set_run_record(RunRecord record) { run_record_ = std::move(record); }
  const RunRecord &run_record() const { return run_record_; }

  // Loads parameters and optimizer state into the arenas and checks the
  // tokenizer fingerprint.
  CheckpointLoad load_latest(DeviceBackend &device_backend,
                             const ArenaView &data_arena,
                             const AdamStateView &adam_state) const;
  // epoch_loss is only reported.
  bool save_latest(DeviceBackend &device_backend, const ArenaView &data_arena,
                   const AdamStateView &adam_state,
                   const TrainingPosition &training_position,
                   const CheckpointConvergenceState &convergence,
                   float train_loss, std::optional<float> val_loss) const;
  // Writes the given state to path, as save_latest writes the latest
  // checkpoint; throws CheckpointError when it cannot.
  void save_to(const std::string &path, DeviceBackend &device_backend,
               const ArenaView &data_arena, const AdamStateView &adam_state,
               const TrainingPosition &training_position,
               const CheckpointConvergenceState &convergence) const;
  // Copies the latest checkpoint and its sidecars to the best path.
  // best_loss is only reported.
  // best_metric: the loss best_loss was judged on, "val" or "train".
  bool promote_latest_to_best(float best_loss, const std::string &best_metric) const;
  // Deletes the latest and best checkpoints and their sidecars (the
  // overwrite modes, once their checks have passed); throws CheckpointError
  // when one cannot be deleted. Returns the paths deleted.
  std::vector<std::string> remove_run_files() const;

private:
  const Config &cfg_;
  const ModelAlgoFactory &algo_;
  const Reporters &reporters_;
  RunRecord run_record_;
};
