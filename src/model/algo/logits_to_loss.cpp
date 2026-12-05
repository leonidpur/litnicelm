// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "logits_to_loss.hpp"

#include "training_diagnostics_controller.hpp"

#include <cmath>
#include <stdexcept>

LogitsToLoss::LogitsToLoss(TensorStore &tensor_store, const Ops &ops,
                           bool probe_loss)
    : tensorStore_(tensor_store), ops_(ops), probe_loss_(probe_loss) {}

void LogitsToLoss::set_observer(ITrainingObserver *observer) {
  observer_ = observer;
}

void LogitsToLoss::set_diagnostics(TrainingDiagnosticsController *diagnostics) {
  diagnostics_ = diagnostics;
}

double LogitsToLoss::loss_and_dlogits(TensorView &logits,
                                      const TensorView &targets) {
  TensorView loss_scalar = tensorStore_.temp_tr_loss();
  double loss = 0.0;
  if (probe_loss_) {
    ops_.cross_entropy_mean(logits, targets, loss_scalar);
    diagnostics_->after_loss_scalar(loss_scalar);
    observer_->probe_loss_ready(loss_scalar, logits, targets);
    loss = ops_.read_scalar_f32(loss_scalar);
    ops_.backward_from_logits_targets(logits, targets);
    diagnostics_->after_logits_targets_backward(logits);
  } else {
    ops_.cross_entropy_mean_backward_inplace(logits, targets, loss_scalar);
    diagnostics_->after_loss_scalar(loss_scalar);
    diagnostics_->after_cross_entropy_backward(logits);
    loss = ops_.read_scalar_f32(loss_scalar);
  }
  if (!std::isfinite(loss)) {
    throw std::runtime_error("Trainer::forward_backward produced non-finite loss");
  }
  return loss;
}
