// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include "model_algo_config.hpp"

#include <string>
#include <vector>

// Variants per attention slot. One flat level: a variant never derives from
// another.
enum class AttentionCoreKind {
  Unfused,       // per-head GEMMs; scale, mask, softmax and weight copy apart
  FusedInplace,  // per-head GEMMs; fused scaled causal softmax into the cache
  CudnnFlash,    // the backend's fused causal attention; bf16_mixed
};

// The variant in every slot of the model (each transformer layer's and the
// output head), chosen by the factory from config. The named presets are the tested combinations.
struct LayerComposition {
  ProjectionKind projections = ProjectionKind::Gemm;  // QKV and output
  ProjectionKind ffn_linear = ProjectionKind::Gemm;   // the FFN's linear layers
  AttentionCoreKind core = AttentionCoreKind::Unfused;
  OutputHeadKind output_head = OutputHeadKind::Unfused;

  // "unfused", "portable_fused" or "max_fused"; throws on any other name.
  // portable_fused and max_fused use fused_linear projections and FFN, so
  // they need LITNICE_BACKEND_FUSED_LINEAR (and LITNICE_BACKEND_FUSED_LINEAR_GELU
  // with a GELU FFN). max_fused also uses the backend's fused attention, so
  // it needs bf16_mixed and LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT.
  static LayerComposition preset(const std::string &name);
  static const std::vector<std::string> &preset_names();
};
