// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "layer_composition.hpp"

#include <stdexcept>

LayerComposition LayerComposition::preset(const std::string &name) {
  if (name == "unfused") {
    return LayerComposition{ProjectionKind::Gemm, ProjectionKind::Gemm,
                            AttentionCoreKind::Unfused,
                            OutputHeadKind::Unfused};
  }
  if (name == "portable_fused") {
    return LayerComposition{ProjectionKind::FusedLinear, ProjectionKind::FusedLinear,
                            AttentionCoreKind::FusedInplace,
                            OutputHeadKind::Unfused};
  }
  if (name == "max_fused") {
    return LayerComposition{ProjectionKind::FusedLinear, ProjectionKind::FusedLinear,
                            AttentionCoreKind::CudnnFlash,
                            OutputHeadKind::Unfused};
  }
  throw std::runtime_error("LayerComposition: unknown preset " + name +
                           " (unfused, portable_fused, max_fused)");
}

const std::vector<std::string> &LayerComposition::preset_names() {
  static const std::vector<std::string> names{"unfused", "portable_fused",
                                              "max_fused"};
  return names;
}
