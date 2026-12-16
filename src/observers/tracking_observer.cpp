// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "tracking_observer.hpp"

#include "training_session_controller.hpp"

#include "build_info.hpp"
#include "config_yaml.hpp"
#include "run_sidecar.hpp"
#include <train_mode.hpp>

#include <filesystem>

namespace {

int64_t elapsed_ms(std::chrono::steady_clock::time_point start,
                   std::chrono::steady_clock::time_point end) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
      .count();
}

void add_model_config(TrackingEventBuilder &ev, const ModelConfig &model) {
  ev.i64("config.model.max_seq_len", model.max_seq_len)
      .i64("config.model.n_layers", model.n_layers)
      .i64("config.model.n_heads", model.n_heads)
      .i64("config.model.d_model", model.d_model)
      .i64("config.model.d_ff", model.d_ff)
      .i64("config.model.vocab_size", model.vocab_size);
}

void add_training_config(TrackingEventBuilder &ev,
                         const TrainingConfig &training) {
  ev.f64("config.training.learning_rate", training.learning_rate)
      .f64("config.training.beta1", training.beta1)
      .f64("config.training.beta2", training.beta2)
      .f64("config.training.eps", training.eps)
      .f64("config.training.weight_decay", training.weight_decay)
      .i64("config.training.num_epochs_train", training.num_epochs_train)
      .i64("config.training.num_epochs_dry_run", training.num_epochs_dry_run)
      .i64("config.training.save_interval_epochs",
           training.save_interval_epochs)
      .f64("config.training.grad_clip", training.grad_clip)
      .i64("config.training.train_seq_len", training.train_seq_len)
      .i64("config.training.window_stride", training.window_stride)
      .i64("config.training.batch_size", training.batch_size)
      .f64("config.training.target_loss", training.target_loss)
      .f64("config.training.min_delta", training.min_delta)
      .i64("config.training.patience_epochs", training.patience_epochs)
      .i64("config.training.min_epochs", training.min_epochs)
      .boolean("config.training.stop_on_nonfinite_loss",
               training.stop_on_nonfinite_loss);
}
void add_checkpoint_config(TrackingEventBuilder &ev, const CheckpointConfig &checkpoint) {
  ev.str("config.checkpoint.source", checkpoint.source)
      .str("config.checkpoint.latest", checkpoint.latest)
      .str("config.checkpoint.best", checkpoint.best);
}
// How the run started; with init_from, the source checkpoint and its sha256.
void add_start(TrackingEventBuilder &ev, const TrainingSessionController &session) {
  using StartKind = TrainingSessionController::StartKind;
  switch (session.start_kind()) {
  case StartKind::Fresh:
    ev.str("start", "fresh");
    break;
  case StartKind::Resumed:
    ev.str("start", "resumed");
    break;
  case StartKind::InitFrom:
    ev.str("start", "init_from")
        .str("init_from", session.init_from_record().path)
        .str("init_from_sha256", session.init_from_record().sha256);
    break;
  }
}
} // namespace

TrackingObserver::TrackingObserver(
    const Config &cfg, const Command &cmd,
    const TrainingSessionController &session)
    : cfg_(cfg), configPath_(cmd.config_path), session_(session),
      tracking_(std::make_unique<ExperimentTrackingSink>(
          cfg, std::filesystem::path(cmd.config_path).stem().string())) {}

void TrackingObserver::init_topology_ready(
    const NamedLayout &param_layout, void *param_base, uint64_t param_size,
    void *grad_base, uint64_t grad_size, void *adam_base, uint64_t adam_size,
    void *temp_base, uint64_t temp_size) {
  (void)param_layout;
  (void)param_base;
  (void)grad_base;
  (void)grad_size;
  (void)adam_base;
  (void)adam_size;
  (void)temp_base;
  (void)temp_size;
  paramBytes_ = param_size;
}

void TrackingObserver::on_training_start(
    const TrainingPosition &training_position, uint64_t batches_per_epoch) {
  training_started_at_ = Clock::now();
  total_epoch_ms_ = 0;
  measured_epochs_ = 0;
  training_started_ = true;
  epoch_started_ = false;

  const bool estimate = session_.is_dry_run();
  TrackingEventBuilder ev(TRACKING_EVENT_RUN_START,
                          estimate ? "DRY_RUN" : "TRAIN_RUN");
  ev.step(training_position.optimizer_steps)
      .epoch(training_position.epoch)
      .str("mode", estimate ? "DRY_RUN" : "TRAIN")
      .str("config_path", configPath_)
      .str("git_commit", build_info::kGitCommit)
      .boolean("git_dirty", build_info::kGitDirty)
      .str("backend_library", cfg_.backend.library)
      .str("position_encoding", cfg_.model_algo.position_encoding)
      .i64("vocab_size", cfg_.model.vocab_size)
      .i64("param_bytes", static_cast<int64_t>(paramBytes_))
      .i64("batches_per_epoch", static_cast<int64_t>(batches_per_epoch))
      .i64("steps_per_epoch",
           static_cast<int64_t>(session_.steps_per_epoch(batches_per_epoch)))
      .boolean("resumed", !parentRunId_.empty());
  if (!parentRunId_.empty()) {
    ev.str("parent_run_id", parentRunId_);
  }
  add_start(ev, session_);
  ev.str("config_yaml", config_to_yaml(cfg_));
  add_model_config(ev, cfg_.model);
  add_training_config(ev, cfg_.training);
  ev.str("config.train_mode", train_mode::name(session_.train_mode()));
  add_checkpoint_config(ev, cfg_.checkpoint);
  tracking_->emit(ev);
}

void TrackingObserver::on_epoch_start(uint32_t epoch) {
  current_epoch_ = epoch;
  epoch_started_at_ = Clock::now();
  epoch_started_ = true;
}

ContinueTrainingDecision TrackingObserver::on_epoch_end(uint32_t epoch,
                                    const EpochMetrics &metrics,
                                    TrainingPosition &training_position,
                                    DeviceBackend &device_backend,
                                    const ArenaView &data_arena,
                                    const AdamStateView &adam_state) {
  (void)device_backend;
  (void)data_arena;
  (void)adam_state;
  int64_t epoch_ms = 0;
  if (epoch_started_) {
    epoch_ms = elapsed_ms(epoch_started_at_, Clock::now());
    total_epoch_ms_ += epoch_ms;
    measured_epochs_ += 1;
    epoch_started_ = false;
  }
  TrackingEventBuilder ev(TRACKING_EVENT_METRICS, "epoch");
  ev.step(training_position.optimizer_steps)
      .epoch(epoch)
      .f64("train_loss", metrics.train_loss)
      .i64("epoch_ms", epoch_ms);
  if (metrics.val_loss) {
    ev.f64("val_loss", *metrics.val_loss);
  }
  tracking_->emit(ev);
  return {};
}

// optimizer_steps is the index of the step that just finished; metrics use the
// completed-step count, like the per-epoch events.
void TrackingObserver::on_train_step_end(uint64_t optimizer_steps, double loss) {
  const uint32_t every = cfg_.tracking.metrics_every_n_steps;
  const uint64_t completed = optimizer_steps + 1;
  if (every == 0 || completed % every != 0) {
    return;
  }
  tracking_->emit(TrackingEventBuilder(TRACKING_EVENT_METRICS, "step")
                      .step(completed)
                      .epoch(current_epoch_)
                      .f64("train_loss", loss));
}

void TrackingObserver::on_checkpoint_save_start(uint64_t optimizer_steps,
                                                uint32_t epoch) {
  pending_save_step_ = optimizer_steps;
  pending_save_epoch_ = epoch;
}

// The checkpoint store writes the .run sidecar with every save.
void TrackingObserver::on_checkpoint_save_end(bool ok) {
  tracking_->emit(TrackingEventBuilder(TRACKING_EVENT_CHECKPOINT, "SAVE")
                      .step(pending_save_step_)
                      .epoch(pending_save_epoch_)
                      .boolean("ok", ok)
                      .str("path", cfg_.checkpoint.latest));
}

// Called while the session controller resumes, before this observer's
// on_training_start, so RUN_START can name the parent run.
void TrackingObserver::on_checkpoint_load_end(bool ok) {
  TrackingEventBuilder ev(TRACKING_EVENT_CHECKPOINT, "LOAD");
  ev.boolean("ok", ok).str("path", cfg_.checkpoint.latest);
  if (ok) {
    parentRunId_ = RunSidecar::read(cfg_.checkpoint.latest).record.run_id;
    if (!parentRunId_.empty()) {
      ev.str("parent_run_id", parentRunId_);
    }
  }
  tracking_->emit(ev);
}

void TrackingObserver::on_training_end(const TrainingPosition &training_position) {
  const bool estimate = session_.is_dry_run();
  const int64_t total_ms =
      training_started_ ? elapsed_ms(training_started_at_, Clock::now()) : 0;
  const int64_t avg_epoch_ms =
      measured_epochs_ == 0 ? 0 : total_epoch_ms_ / measured_epochs_;

  TrackingEventBuilder ev(TRACKING_EVENT_RUN_END,
                          estimate ? "DRY_RUN" : "TRAIN_RUN");
  ev.step(training_position.optimizer_steps)
      .epoch(training_position.epoch)
      .str("status", "SUCCESS")
      .str("mode", estimate ? "DRY_RUN" : "TRAIN")
      .str("input_corpus", cfg_.tokenization.input_corpus)
      .str("dataset", cfg_.tokenization.output_binary)
      .i64("time_total_ms", total_ms)
      .i64("avg_epoch_ms", avg_epoch_ms)
      .i64("measured_epochs", measured_epochs_)
      .i64("epochs_completed", training_position.epoch)
      .i64("global_step", static_cast<int64_t>(training_position.optimizer_steps));
  if (!estimate) {
    ev.str("checkpoint_latest", cfg_.checkpoint.latest)
        .str("checkpoint_best", session_.best_checkpoint_path());
  }
  if (session_.has_best()) {
    ev.f64("best_loss", session_.best_loss())
        .i64("best_epoch", session_.best_epoch());
  }
  if (session_.should_stop()) {
    ev.str("stop_reason", session_.early_stop_message());
  }
  add_model_config(ev, cfg_.model);
  add_training_config(ev, cfg_.training);
  ev.str("config.train_mode", train_mode::name(session_.train_mode()));
  add_checkpoint_config(ev, cfg_.checkpoint);
  tracking_->emit(ev);
  tracking_->flush();
}
