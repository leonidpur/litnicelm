// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include "adam_state_store.hpp"
#include "backend/device_backend.hpp"
#include "checkpoint.hpp"
#include "dataset.hpp"
#include "gradient_accumulator.hpp"
#include "gradient_store.hpp"
#include "ops.hpp"
#include "tensor_store.hpp"
#include <config.hpp>

#include <cstdint>

class TrainingDiagnosticsController;
class TrainingMemoryManager;

// Turns the backward passes' gradients into a weight update. Peer of
// Transformer and LogitsToLoss: the trainer runs, per batch,
//   gradients.begin_batch -> transformer.forward -> loss.loss_and_dlogits
//   -> transformer.backward -> gradients.end_batch
// and at the end of a step gradients.apply.
//
// apply: mean gradient of the step's batches -> clip to training.grad_clip
// -> AdamW per decay zone -> refresh the compute weights (BF16 copies).
class GradientsToWeights {
public:
  GradientsToWeights(const TrainingConfig &tc, const Ops &ops,
                     DeviceBackend &backend, TensorStore &tensor_store,
                     GradientStore &gradient_store,
                     AdamStateStore &adam_state_store,
                     const ArenaView &grad_sum_arena,
                     TrainingMemoryManager &memory_manager);
  void set_diagnostics(TrainingDiagnosticsController *diagnostics);

  // Before a batch's backward pass: zeroes what that pass writes.
  // first_of_step: the batch starts an optimizer step.
  void begin_batch(bool first_of_step);
  // After a batch's backward pass: folds its gradients into the step's sum.
  void end_batch();
  // Ends the step: step is the optimizer step's 1-based number. Throws
  // (from diagnostics) on a non-finite grad norm, before any weight changes;
  // batch, the step's last batch, is what the diagnostics replay.
  void apply(const TrainBatch &batch, uint64_t step, float learning_rate);

private:
  void clip();
  void zero_gradients();
  void adamw_zone(DecayZone zone, uint64_t step, float learning_rate);

  const TrainingConfig &tc_;
  const Ops &ops_;
  DeviceBackend &backend_;
  TensorStore &tensorStore_;
  GradientStore &gradientStore_;
  AdamStateStore &adamStateStore_;
  TrainingMemoryManager &memory_manager_;
  TrainingDiagnosticsController *diagnostics_ = nullptr;
  GradientAccumulator accumulator_;  // gradients only; the loss moves out
};
