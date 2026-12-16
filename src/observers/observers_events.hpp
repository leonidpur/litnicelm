// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// Events logged by the observers component (src/observers): the session
// controller and the reporting, ETA and profiling observers. Names are
// "observers.<event>".

#include <litnicelm_utils/log.hpp>

namespace observers_events {

// TrainingSessionController
inline constexpr EventDef kTrainMode{
    "observers.train_mode",
    EventType::History,
    "[TrainingSessionController] Train mode",
    kAnsiCyan};
inline constexpr EventDef kRunFilesRemoved{
    "observers.run_files_removed",
    EventType::History,
    "[TrainingSessionController] Replacing this run's files; deleted:"};
inline constexpr EventDef kLineage{
    "observers.lineage",
    EventType::History,
    "[TrainingSessionController] Lineage:"};
inline constexpr EventDef kFreshInitialization{
    "observers.fresh_initialization",
    EventType::History,
    "[TrainingSessionController] Fresh initialization completed for parameters and optimizer state.",
    kAnsiCyan};
inline constexpr EventDef kResumeStart{
    "observers.resume_start",
    EventType::Info,
    "[TrainingSessionController] Resuming from",
    kAnsiCyan};
inline constexpr EventDef kResumeSucceeded{
    "observers.resume_succeeded",
    EventType::History,
    "  -> Success. Resumed at Step"};
inline constexpr EventDef kInitFromApplied{
    "observers.init_from_applied",
    EventType::History,
    "[TrainingSessionController] Initialized weights from init_from",
    kAnsiCyan};
inline constexpr EventDef kInitFromRefused{
    "observers.init_from_refused",
    EventType::Error,
    "[TrainingSessionController]"};
inline constexpr EventDef kTrainingStart{
    "observers.training_start",
    EventType::Info,
    "[TrainingSessionController]",
    kAnsiCyan};
inline constexpr EventDef kValidationComplete{
    "observers.validation_complete",
    EventType::History,
    "[TrainingSessionController] Validation",
    kAnsiCyan};
inline constexpr EventDef kTrainingEnd{
    "observers.training_end",
    EventType::Info,
    "[TrainingSessionController]",
    kAnsiCyan};
inline constexpr EventDef kNothingToTrain{
    "observers.nothing_to_train",
    EventType::Warning,
    "[TrainingSessionController] Nothing to train:"};

// ReportingObserver
inline constexpr EventDef kTrainingHyperparams{
    "observers.training_hyperparams",
    EventType::Info,
    "[ReportingObserver][Start]"};
inline constexpr EventDef kBatchShape{
    "observers.batch_shape",
    EventType::Info,
    "[ReportingObserver][Batch] Batch->Logit:"};
inline constexpr EventDef kProbeInitTensorsXY{
    "observers.probe_init_tensors_xy",
    EventType::Probe,
    "[ReportingObserver][Start] Input"};
inline constexpr EventDef kProbeTokEmbPreviewSkipped{
    "observers.probe_tok_emb_preview_skipped",
    EventType::Probe,
    "[ReportingObserver][Progress] init_tensors_X_Y: tok_emb preview requires CPU F32."};

// EtaObserver
inline constexpr EventDef kEpochProgress{
    "observers.epoch_progress",
    EventType::Info,
    "[EtaObserver][Epoch complete]"};
inline constexpr EventDef kEtaSummary{
    "observers.eta_summary",
    EventType::Info,
    "[EtaObserver][End]"};

// ProfilingObserver
inline constexpr EventDef kProfilingSummary{"observers.profiling_summary", EventType::Info, ""};

// SteadyStateObserver
inline constexpr EventDef kSteadyStateSummary{
    "observers.steady_state_summary", EventType::Info, "[SteadyState]"};

} // namespace observers_events
