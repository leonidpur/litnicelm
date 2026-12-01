// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include "i_ffn.hpp"
#include "training_observer.hpp"

class TrainingDiagnosticsController;

// What every FFN shares: the observer (on_ffn_start / on_ffn_end) and the
// diagnostics controller (bk_ffn_* gradients) set by the layer, and their
// setters.
class FfnBase : public IFFN {
public:
  void set_observer(ITrainingObserver *observer) final;
  void set_diagnostics(TrainingDiagnosticsController *diagnostics) final;

protected:
  ITrainingObserver *observer_ = &default_training_observer();
  TrainingDiagnosticsController *diagnostics_ = nullptr;
};
