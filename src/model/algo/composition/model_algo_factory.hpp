// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include "attention/attention_dims.hpp"
#include "attention/core/i_attention_core.hpp"
#include "ffn/i_ffn.hpp"
#include "output_head/i_output_head.hpp"
#include "attention/projection/i_output_projection.hpp"
#include "attention/projection/i_qkv_projection.hpp"
#include "linear_params.hpp"
#include "position_encoding/i_position_encoding.hpp"
#include "attention/i_self_attention.hpp"
#include "model_algo_config.hpp"
#include "residual.hpp"
#include "slice_request.hpp"

#include <memory>
#include <vector>

class Config;
class GradientStore;
class Ops;
class TensorStore;

class ModelAlgoFactory {
public:
  ModelAlgoFactory(ModelAlgoConfig cfg, ModelRole role);

  std::unique_ptr<ISelfAttention>
  create_attention(int layer_index, const Config &cfg, TensorStore &tensor_store,
                   GradientStore *gradient_store, const Ops &ops,
                   IPositionEncoding &position_encoding) const;

  std::unique_ptr<IFFN>
  create_ffn(int layer_index, const Config &cfg, TensorStore &tensor_store,
             GradientStore *gradient_store, const Ops &ops) const;

  // The layer's residual connections (model_algo.residual).
  std::unique_ptr<IResidual> create_residual(const Ops &ops) const;

  std::unique_ptr<IOutputHead>
  create_output_head(const Config &cfg, TensorStore &tensor_store,
                     GradientStore *gradient_store, const Ops &ops) const;

  // Position encodings are cheap and their queries depend only on the
  // config, so callers that only need an answer create one on demand.
  std::unique_ptr<IPositionEncoding>
  create_position_encoding(const Config &cfg) const;

  // Memory needs of the chosen implementations.
  // The slices one layer's attention requests: the composite's and its
  // core's, or multistream's; each followed by a guard slice under
  // model_algo.debug_guards.
  std::vector<SliceRequest> attention_slice_requests(const AttentionDims &dims) const;
  // Whether the FFN has its own activation buffer, ffn.a: only GELU in
  // training, which keeps the pre-activation in ffn.h for backward (GELU'
  // needs it). ReLU, and inference, keep the activation in ffn.h.
  bool ffn_needs_activation_buffer(ModelRole role) const;

private:
  std::vector<SliceRequest>
  unguarded_attention_slice_requests(const AttentionDims &dims) const;
  std::unique_ptr<IQkvProjection> make_qkv_projection(int layer_index,
                                                      const LinearParams &params,
                                                      const Ops &ops) const;
  std::unique_ptr<IOutputProjection>
  make_output_projection(int layer_index, const LinearParams &params,
                         const Ops &ops) const;
  // The configured core of a composed attention (not multistream).
  std::unique_ptr<IAttentionCore> make_core(int layer_index, const Config &cfg,
                                            const Ops &ops,
                                            const NodeSlices &slices) const;
  // The core as the role runs it: wrapped in KvCachedAttentionCore for
  // inference with inference.kv_cache.
  std::unique_ptr<IAttentionCore>
  for_role(std::unique_ptr<IAttentionCore> core, int layer_index,
           const Config &cfg, const Ops &ops, const NodeSlices &slices) const;

  ModelAlgoConfig cfg_;
  ModelRole role_;
};
