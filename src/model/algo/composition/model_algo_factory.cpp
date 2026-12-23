// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "model_algo_factory.hpp"

#include "attention/composed_self_attention.hpp"
#include <backend_plugin_api.h>
#include "attention/core/cudnn_flash_attention_core.hpp"
#include "attention/core/flash_f32_attention_core.hpp"
#include "ffn/feed_forward.hpp"
#include "attention/core/fused_inplace_attention_core.hpp"
#include "output_head/fp32_logits_output_head.hpp"
#include "attention/projection/fused_linear_output_projection.hpp"
#include "attention/projection/fused_linear_qkv_projection.hpp"
#include "attention/projection/gemm_output_projection.hpp"
#include "attention/projection/gemm_qkv_projection.hpp"
#include "attention/guarded_self_attention.hpp"
#include "attention/kv_cache_attention.hpp"
#include "attention/core/kv_cached_attention_core.hpp"
#include "linear_params.hpp"
#include "position_encoding/position_encoding.hpp"
#include "attention/core/unfused_attention_core.hpp"
#include "output_head/unfused_output_head.hpp"
#include "attention/self_attention_fused_inplace_multistream.hpp"

#include "backend/backend_features.hpp"
#include <litnicelm_utils/checks.hpp>

#include <stdexcept>
#include <string>
#include <utility>

namespace {

// The option that chose a fused group, for the setup message: the preset
// when one is set, else the group's own key and value.
std::string fused_option(const ModelAlgoConfig &cfg, const std::string &key_value) {
  return "ModelAlgoFactory: " +
         (cfg.preset.empty() ? key_value : "model_algo.preset " + cfg.preset);
}

// cudnn_flash runs only on BF16 activations and a backend with the fused op.
void check_fused_attention_supported(const ModelAlgoConfig &cfg, const Ops &ops,
                                     const NodeSlices &slices) {
  BackendFeatures(ops.backend())
      .require(BackendFeature::FusedCausalAttentionBf16Act,
               fused_option(cfg, "model_algo.attention cudnn_flash"),
               "load a backend or a backend.overlays library that sets it");
  if (slices.at("attn.qkv").dtype() != DType::BF16) {
    throw std::runtime_error(
        "ModelAlgoFactory: model_algo.attention cudnn_flash needs precision "
        "bf16_mixed");
  }
}

// flash_f32 runs only on FP32 tensors and a backend (or overlay) with the
// FP32 fused op. The precision comes first: no backend can lift it.
void check_flash_f32_supported(const Ops &ops, const NodeSlices &slices) {
  // ModelAlgoConfig refuses another precision; still true here.
  checker().check(CheckKind::Contract, slices.at("attn.qkv").dtype() == DType::F32,
                  "ModelAlgoFactory", "flash_f32 needs F32 tensors (precision fp32)");
  BackendFeatures(ops.backend())
      .require(BackendFeature::FusedCausalAttentionF32,
               "ModelAlgoFactory: model_algo.attention flash_f32",
               "load a backend or a backend.overlays library that sets it");
}

} // namespace

ModelAlgoFactory::ModelAlgoFactory(ModelAlgoConfig cfg, ModelRole role)
    : cfg_(cfg), role_(role) {}

std::unique_ptr<IResidual> ModelAlgoFactory::create_residual(const Ops &ops) const {
  if (cfg_.residual == ResidualKind::TestFused) {
    BackendFeatures(ops.backend())
        .require(BackendFeature::TestEntry, "ModelAlgoFactory: model_algo.residual test_fused");
    return std::make_unique<TestFusedResidual>(ops);
  }
  return std::make_unique<AddResidual>(ops);
}

std::unique_ptr<IAttentionCore>
ModelAlgoFactory::make_core(int layer_index, const Config &cfg, const Ops &ops,
                            const NodeSlices &slices) const {
  switch (cfg_.attention_impl) {
  case AttentionImplKind::Unfused:
    return std::make_unique<UnfusedAttentionCore>(layer_index, cfg, ops, slices);
  case AttentionImplKind::FusedInplace:
    return std::make_unique<FusedInplaceAttentionCore>(layer_index, cfg, ops,
                                                       slices);
  case AttentionImplKind::CudnnFlash:
    check_fused_attention_supported(cfg_, ops, slices);
    return std::make_unique<CudnnFlashAttentionCore>(layer_index, cfg, ops,
                                                     slices);
  case AttentionImplKind::FlashF32:
    check_flash_f32_supported(ops, slices);
    return std::make_unique<FlashF32AttentionCore>(layer_index, cfg, ops, slices);
  default:
    throw std::runtime_error("ModelAlgoFactory: no attention core for this "
                             "attention implementation");
  }
}

std::unique_ptr<IAttentionCore>
ModelAlgoFactory::for_role(std::unique_ptr<IAttentionCore> core, int layer_index,
                           const Config &cfg, const Ops &ops,
                           const NodeSlices &slices) const {
  if (role_ == ModelRole::Training || !cfg.inference.kv_cache) {
    return core;
  }
  return std::make_unique<KvCachedAttentionCore>(
      std::move(core),
      std::make_unique<KvCacheAttention>(layer_index, cfg, ops, slices));
}

std::unique_ptr<ISelfAttention> ModelAlgoFactory::create_attention(
    int layer_index, const Config &cfg, TensorStore &tensor_store,
    GradientStore *gradient_store, const Ops &ops,
    IPositionEncoding &position_encoding) const {
  const NodeSlices slices = tensor_store.attention_slices(layer_index);
  const AttentionParams params =
      attention_params(layer_index, tensor_store, gradient_store);
  std::unique_ptr<ISelfAttention> attention;
  if (cfg_.attention_impl == AttentionImplKind::FusedInplaceMultistream) {
    BackendFeatures(ops.backend())
        .require(BackendFeature::ExecContext,
                 "ModelAlgoFactory: model_algo.attention fused_inplace_multistream");
    attention = std::make_unique<SelfAttentionFusedInplaceMultistream>(
        layer_index, cfg, params, ops, position_encoding, slices);
  } else {
    attention = std::make_unique<ComposedSelfAttention>(
        layer_index, cfg, params, position_encoding, slices,
        make_qkv_projection(layer_index, params.qkv, ops),
        for_role(make_core(layer_index, cfg, ops, slices), layer_index, cfg,
                 ops, slices),
        make_output_projection(layer_index, params.out, ops));
  }
  if (!cfg_.debug_guards) {
    return attention;
  }
  return std::make_unique<GuardedSelfAttention>(
      layer_index, std::move(attention),
      unguarded_attention_slice_requests(role_ == ModelRole::Training
                                             ? training_attention_dims(cfg)
                                             : inference_attention_dims(cfg)),
      slices, ops.backend());
}

std::unique_ptr<IQkvProjection>
ModelAlgoFactory::make_qkv_projection(int layer_index, const LinearParams &params,
                                      const Ops &ops) const {
  if (cfg_.projections == ProjectionKind::FusedLinear) {
    BackendFeatures(ops.backend())
        .require(BackendFeature::FusedLinear,
                 fused_option(cfg_, "model_algo.projections fused_linear"),
                 "load a backend or a backend.overlays library that sets it");
    return std::make_unique<FusedLinearQkvProjection>(layer_index, params, ops);
  }
  return std::make_unique<GemmQkvProjection>(layer_index, params, ops);
}

std::unique_ptr<IOutputProjection>
ModelAlgoFactory::make_output_projection(int layer_index,
                                         const LinearParams &params,
                                         const Ops &ops) const {
  if (cfg_.projections == ProjectionKind::FusedLinear) {
    return std::make_unique<FusedLinearOutputProjection>(layer_index, params, ops);
  }
  return std::make_unique<GemmOutputProjection>(layer_index, params, ops);
}

std::unique_ptr<IFFN> ModelAlgoFactory::create_ffn(
    int layer_index, const Config &cfg, TensorStore &tensor_store,
    GradientStore *gradient_store, const Ops &ops) const {
  const bool gelu = cfg_.activation == ActivationKind::GeluTanh;
  LinearImpl linear = LinearImpl::Composed;
  if (cfg_.ffn_linear == ProjectionKind::FusedLinear) {
    const std::string option = fused_option(cfg_, "model_algo.ffn_linear fused_linear");
    const BackendFeatures features(ops.backend());
    features.require(BackendFeature::FusedLinear, option,
                     "load a backend or a backend.overlays library that sets it");
    if (gelu) {
      features.require(BackendFeature::FusedLinearGelu, option + " (model.activation gelu_tanh)",
                       "load a backend or a backend.overlays library that sets it");
    }
    linear = LinearImpl::Fused;
  }
  return std::make_unique<FeedForward>(
      layer_index, cfg, tensor_store,
      ffn_params(layer_index, tensor_store, gradient_store), ops, role_,
      gelu ? Epilogue::GeluTanh : Epilogue::Relu, linear);
}

std::unique_ptr<IOutputHead> ModelAlgoFactory::create_output_head(
    const Config &cfg, TensorStore &tensor_store, GradientStore *gradient_store,
    const Ops &ops) const {
  // Inference decodes from FP32 logits: under BF16 activations the head
  // casts the hidden states; under FP32 the configured head's logits are FP32.
  if (role_ == ModelRole::Inference &&
      tensor_store.compute_lm_head_w().dtype() == DType::BF16) {
    return std::make_unique<Fp32LogitsOutputHead>(cfg, tensor_store, ops);
  }
  switch (cfg_.output_head) {
  case OutputHeadKind::Unfused:
    return std::make_unique<UnfusedOutputHead>(cfg, tensor_store,
                                               gradient_store, ops);
  }
  throw std::runtime_error("ModelAlgoFactory: unknown output head");
}

std::unique_ptr<IPositionEncoding>
ModelAlgoFactory::create_position_encoding(const Config &cfg) const {
  switch (cfg_.position_encoding) {
  case PositionEncodingKind::Learned:
    return std::make_unique<LearnedPositionEncoding>(cfg);
  case PositionEncodingKind::None:
    return std::make_unique<NoPositionEncoding>();
  case PositionEncodingKind::Rope:
    return std::make_unique<RopePositionEncoding>(cfg);
  }
  throw std::runtime_error(
      "ModelAlgoFactory: unknown position encoding implementation");
}

std::vector<SliceRequest>
ModelAlgoFactory::attention_slice_requests(const AttentionDims &dims) const {
  std::vector<SliceRequest> requests = unguarded_attention_slice_requests(dims);
  return cfg_.debug_guards ? GuardedSelfAttention::with_guards(requests) : requests;
}

std::vector<SliceRequest> ModelAlgoFactory::unguarded_attention_slice_requests(
    const AttentionDims &dims) const {
  std::vector<SliceRequest> requests;
  switch (cfg_.attention_impl) {
  case AttentionImplKind::Unfused:
    requests = ComposedSelfAttention::slice_requests(dims);
    for (SliceRequest &request : UnfusedAttentionCore::slice_requests(dims)) {
      requests.push_back(std::move(request));
    }
    break;
  case AttentionImplKind::FusedInplace:
    requests = ComposedSelfAttention::slice_requests(dims);
    for (SliceRequest &request : FusedInplaceAttentionCore::slice_requests(dims)) {
      requests.push_back(std::move(request));
    }
    break;
  case AttentionImplKind::CudnnFlash:
    requests = ComposedSelfAttention::slice_requests(dims);
    for (SliceRequest &request : CudnnFlashAttentionCore::slice_requests(dims)) {
      requests.push_back(std::move(request));
    }
    break;
  case AttentionImplKind::FlashF32:
    requests = ComposedSelfAttention::slice_requests(dims);
    for (SliceRequest &request : FlashF32AttentionCore::slice_requests(dims)) {
      requests.push_back(std::move(request));
    }
    break;
  case AttentionImplKind::FusedInplaceMultistream:
    if (dims.with_kv_cache) {
      throw std::runtime_error(
          "ModelAlgoFactory: inference.kv_cache needs a composed attention "
          "(not fused_inplace_multistream); set inference.kv_cache: false");
    }
    return SelfAttentionFusedInplaceMultistream::slice_requests(dims);
  default:
    throw std::runtime_error("ModelAlgoFactory: unknown attention implementation");
  }
  for (SliceRequest &request : KvCacheAttention::slice_requests(dims)) {
    requests.push_back(std::move(request));
  }
  return requests;
}

bool ModelAlgoFactory::ffn_needs_activation_buffer(ModelRole role) const {
  return cfg_.activation == ActivationKind::GeluTanh &&
         role == ModelRole::Training;
}
