// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "ffn_base.hpp"

void FfnBase::set_observer(ITrainingObserver *observer) {
  observer_ = observer;
}

void FfnBase::set_diagnostics(TrainingDiagnosticsController *diagnostics) {
  diagnostics_ = diagnostics;
}
