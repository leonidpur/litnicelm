// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "flash_f32_attention_core.hpp"
#include "slice_views.hpp"
#include <litnicelm_utils/checks.hpp>

#include <cmath>

FlashF32AttentionCore::FlashF32AttentionCore(int layer_index, const Config &cfg,
                                             const Ops &ops, NodeSlices slices)
    : idx_(layer_index),
      cfg_(cfg),
      ops_(ops),
      slices_{slices.find("attn.stats")} {}

std::vector<SliceRequest>
FlashF32AttentionCore::slice_requests(const AttentionDims &dims) {
  if (!dims.with_backward) {
    return {};
  }
  return {{"attn.stats", Shape{dims.batch_size, dims.n_heads, dims.seq_len},
           ItemType::Statistics, SliceRole::Saved, SliceLifetime::Step}};
}

void FlashF32AttentionCore::set_diagnostics(TrainingDiagnosticsController *diagnostics) {
  diagnostics_ = diagnostics;
}

float FlashF32AttentionCore::scale(int64_t d_model) const {
  const int64_t dh = d_model / static_cast<int64_t>(cfg_.model.n_heads);
  return 1.0f / std::sqrt(static_cast<float>(dh));
}

void FlashF32AttentionCore::forward(const TensorView &qkv, TensorView &context,
                                    int64_t first_position) {
  checker().check(CheckKind::Contract, first_position == 0, "FlashF32AttentionCore",
                  "attends within the call only: first_position must be 0");
  const int64_t H = static_cast<int64_t>(cfg_.model.n_heads);
  TensorView stats;
  if (slices_.stats.data() != nullptr) {
    stats = slice_views::batch_head_seq(slices_.stats, qkv.dim(0), qkv.dim(1),
                                        "FlashF32AttentionCore stats");
  }
  ops_.causal_attention_f32_forward(qkv, H, scale(context.dim(2)), context, stats);
  cache_qkv_ = qkv;
  cache_context_ = context;
  cache_stats_ = stats;
}

void FlashF32AttentionCore::backward(const TensorView &dcontext, TensorView &dqkv) {
  const int64_t H = static_cast<int64_t>(cfg_.model.n_heads);
  ops_.causal_attention_f32_backward(cache_qkv_, cache_context_, dcontext, cache_stats_,
                                     H, scale(dcontext.dim(2)), dqkv);
}
