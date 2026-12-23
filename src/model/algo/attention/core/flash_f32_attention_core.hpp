// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <config.hpp>
#include "attention/attention_dims.hpp"
#include "i_attention_core.hpp"
#include "ops.hpp"
#include "slice_request.hpp"

#include <vector>

class TrainingDiagnosticsController;

// The backend's fused causal attention in FP32
// (LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32), selected by
// model_algo.attention: flash_f32: no score or weight matrices, only each
// row's softmax log-sum-exp is kept for backward. Every tensor F32 (precision
// fp32); the factory checks precision and backend at setup. Writes no
// per-head diagnostics (there are no intermediate weights).
class FlashF32AttentionCore final : public IAttentionCore {
public:
  FlashF32AttentionCore(int layer_index, const Config &cfg, const Ops &ops,
                        NodeSlices slices);

  static std::vector<SliceRequest> slice_requests(const AttentionDims &dims);

  const char *name() const override { return "flash_f32"; }
  void set_diagnostics(TrainingDiagnosticsController *diagnostics) override;

  void forward(const TensorView &qkv, TensorView &context,
               int64_t first_position) override;
  void backward(const TensorView &dcontext, TensorView &dqkv) override;

private:
  float scale(int64_t d_model) const;

  int idx_;
  const Config &cfg_;
  const Ops &ops_;
  // Full extent; empty in an inference layout.
  struct Slices {
    TensorView stats;  // [B, H, S] F32
  };
  Slices slices_;
  TrainingDiagnosticsController *diagnostics_ = nullptr;
  TensorView cache_qkv_;
  TensorView cache_context_;
  TensorView cache_stats_;
};
