// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <config.hpp>

#include <string>
#include <vector>

enum class AttentionImplKind {
  Unfused,
  FusedInplace,
  FusedInplaceMultistream,
  CudnnFlash,
  FlashF32,  // the backend's FP32 fused causal attention (precision fp32)
};

// The variant of a group of linear layers: both attention projection slots
// (QKV and output; model_algo.projections), or the FFN's two layers
// (model_algo.ffn_linear).
enum class ProjectionKind {
  Gemm,         // GEMM, then the bias (and activation) as their own ops
  FusedLinear,  // the backend's fused linear ops (LITNICE_BACKEND_FUSED_LINEAR,
                // and LITNICE_BACKEND_FUSED_LINEAR_GELU for a GELU FFN)
};

// The variant in the output-head slot (final norm and LM head).
enum class OutputHeadKind {
  Unfused,  // LayerNorm, then the LM-head GEMM, as separate ops
};

// The FFN's activation (model.activation): ReLU, or GELU in tanh form
// (Hugging Face gelu_new).
// model_algo.residual: Add (the default); TestFused only in builds with
// LITNICELM_TEST_ALGOS (residual.hpp).
enum class ResidualKind {
  Add,
  TestFused,
};

enum class ActivationKind {
  Relu,
  GeluTanh,
};

enum class PositionEncodingKind {
  Learned,
  None,
  Rope,
};

enum class AttentionCoreKind;

// What the model is built for. Training: forward and backward over the
// training batch. Inference: forward only, decoding from FP32 logits, with a
// KV cache under inference.kv_cache.
enum class ModelRole {
  Training,
  Inference,
};

struct ModelAlgoConfig {
  AttentionImplKind attention_impl = AttentionImplKind::Unfused;
  PositionEncodingKind position_encoding = PositionEncodingKind::Learned;
  ProjectionKind projections = ProjectionKind::Gemm;
  ProjectionKind ffn_linear = ProjectionKind::Gemm;
  OutputHeadKind output_head = OutputHeadKind::Unfused;
  ActivationKind activation = ActivationKind::Relu;
  ResidualKind residual = ResidualKind::Add;
  // Wrap attention in GuardedSelfAttention (model_algo.debug_guards).
  bool debug_guards = false;

  // model_algo.preset ("" when none).
  std::string preset;

  // model_algo.preset, when set, chooses attention, projections, ffn_linear
  // and output head; it then requires model_algo.attention,
  // model_algo.projections, model_algo.ffn_linear and model_algo.output_head
  // at their defaults. The FFN's activation is model.activation.
  static ModelAlgoConfig from_config(const Config &cfg);

  // The config names, in listing order; parsing accepts exactly these.
  static const std::vector<std::string> &attention_names();
  // Attention names outside the presets and tier-1 tests.
  static bool attention_is_experimental(const std::string &name);
  // The precision an attention name is restricted to ("bf16_mixed"), or ""
  // when it runs in every precision.
  static std::string attention_precision(const std::string &name);
  static const std::vector<std::string> &position_encoding_names();
  static const std::vector<std::string> &projection_names();
  static const std::vector<std::string> &output_head_names();
  static const std::string &attention_name(AttentionImplKind kind);
  static const std::vector<std::string> &activation_names();
  static const std::string &activation_name(ActivationKind kind);
  static const std::string &projection_name(ProjectionKind kind);
  static const std::string &output_head_name(OutputHeadKind kind);
  // The attention a composition's core corresponds to.
  static AttentionImplKind attention_of(AttentionCoreKind core);

private:
  // Every name parsed to its kind; combinations not yet checked.
  static ModelAlgoConfig parse_kinds(const Config &cfg);
};
