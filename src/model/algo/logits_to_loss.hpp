// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include "ops.hpp"
#include "tensor.hpp"
#include "tensor_store.hpp"
#include "training_observer.hpp"

class TrainingDiagnosticsController;

// Training loss head, peer of Transformer: from the logits of a forward pass
// and the targets, the mean cross-entropy loss and dlogits (written over the
// logits), ready for Transformer::backward.
//
// With probe_loss, the loss and the backward run as separate ops and the
// observer gets probe_loss_ready; otherwise one fused op does both.
class LogitsToLoss {
public:
  LogitsToLoss(TensorStore &tensor_store, const Ops &ops, bool probe_loss);
  void set_observer(ITrainingObserver *observer);
  void set_diagnostics(TrainingDiagnosticsController *diagnostics);

  // logits: [B, S, V], replaced by dlogits. targets: [B, S].
  // Returns the loss; throws when it is not finite.
  double loss_and_dlogits(TensorView &logits, const TensorView &targets);

private:
  TensorStore &tensorStore_;
  const Ops &ops_;
  bool probe_loss_ = false;
  TrainingDiagnosticsController *diagnostics_ = nullptr;
  ITrainingObserver *observer_ = &default_training_observer();
};
