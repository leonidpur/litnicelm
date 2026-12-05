// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "gradients_to_weights.hpp"

#include "memory/training_memory_manager.hpp"
#include "training_diagnostics_controller.hpp"

#include <optional>
#include <stdexcept>

GradientsToWeights::GradientsToWeights(
    const TrainingConfig &tc, const Ops &ops, DeviceBackend &backend,
    TensorStore &tensor_store, GradientStore &gradient_store,
    AdamStateStore &adam_state_store, const ArenaView &grad_sum_arena,
    TrainingMemoryManager &memory_manager)
    : tc_(tc),
      ops_(ops),
      backend_(backend),
      tensorStore_(tensor_store),
      gradientStore_(gradient_store),
      adamStateStore_(adam_state_store),
      memory_manager_(memory_manager),
      accumulator_(ops, tc.batches_per_step,
                   gradient_store.zone_view(DecayZone::Decay),
                   gradient_store.zone_view(DecayZone::NoDecay),
                   grad_sum_arena) {}

void GradientsToWeights::set_diagnostics(
    TrainingDiagnosticsController *diagnostics) {
  diagnostics_ = diagnostics;
}

void GradientsToWeights::begin_batch(bool first_of_step) {
  accumulator_.begin_batch(first_of_step);
}

void GradientsToWeights::end_batch() { accumulator_.add_batch(); }

void GradientsToWeights::apply(const TrainBatch &batch, uint64_t step,
                               float learning_rate) {
  accumulator_.finish_step();
  try {
    clip();
  } catch (const std::runtime_error &err) {
    TensorView logits =
        tensorStore_.temp_tr_logits(batch.batch_size(), batch.seq_len());
    diagnostics_->handle_nonfinite_grad_norm(
        batch, logits, err, [this]() { zero_gradients(); });
  }
  adamw_zone(DecayZone::Decay, step, learning_rate);
  adamw_zone(DecayZone::NoDecay, step, learning_rate);
  memory_manager_.sync_compute_weights();
}

void GradientsToWeights::clip() {
  if (tc_.grad_clip <= 0.0f) {
    return;
  }
  const double grad_norm = diagnostics_->compute_global_grad_norm();
  if (grad_norm <= 0.0) {
    return;
  }
  if (grad_norm <= static_cast<double>(tc_.grad_clip)) {
    return;
  }
  const float scale = static_cast<float>(
      static_cast<double>(tc_.grad_clip) / (grad_norm + 1e-12));
  TensorView grad_view = gradientStore_.full_gradient_view();
  ops_.mul_scalar(grad_view, scale, grad_view);
}

void GradientsToWeights::zero_gradients() {
  TensorView grad_view = gradientStore_.full_gradient_view();
  ops_.fill(grad_view, 0.0f);
}

void GradientsToWeights::adamw_zone(DecayZone zone, uint64_t step,
                                    float learning_rate) {
  std::optional<TensorView> params = tensorStore_.param_zone_view(zone);
  if (!params) {
    return;
  }
  std::optional<TensorView> grads = gradientStore_.zone_view(zone);
  std::optional<TensorView> m = adamStateStore_.m_zone_view(zone);
  std::optional<TensorView> v = adamStateStore_.v_zone_view(zone);
  if (!grads || !m || !v) {
    throw std::runtime_error("Trainer: decay zones of parameters and their state differ");
  }
  backend_.adamw_step(*params, *grads, *m, *v, step, learning_rate, tc_.beta1,
                      tc_.beta2, tc_.weight_decay,
                      /*apply_weight_decay=*/zone == DecayZone::Decay);
}
