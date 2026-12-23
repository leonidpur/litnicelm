// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "backend_features.hpp"

#include <backend_plugin_api.h>

#include <stdexcept>

bool BackendFeatures::has(BackendFeature feature) const {
  switch (feature) {
  case BackendFeature::Training:
    return backend_.supports_training();
  case BackendFeature::ExecContext:
    return backend_.supports_exec_context_iteration();
  case BackendFeature::FusedCausalAttentionBf16Act:
    return (backend_.fused_ops() & LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT) != 0u;
  case BackendFeature::TestEntry:
    return backend_.supports_test_entry();
  case BackendFeature::FusedCausalAttentionF32:
    return (backend_.fused_ops() & LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32) != 0u;
  case BackendFeature::FusedLinear:
    return (backend_.fused_ops() & LITNICE_BACKEND_FUSED_LINEAR) != 0u;
  case BackendFeature::FusedLinearGelu:
    return (backend_.fused_ops() & LITNICE_BACKEND_FUSED_LINEAR_GELU) != 0u;
  }
  return false;
}

const char *BackendFeatures::bit_name(BackendFeature feature) {
  switch (feature) {
  case BackendFeature::Training:
    return "LITNICE_BACKEND_CAP_TRAINING";
  case BackendFeature::ExecContext:
    return "LITNICE_BACKEND_CAP_EXEC_CONTEXT";
  case BackendFeature::FusedCausalAttentionBf16Act:
    return "LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT";
  case BackendFeature::TestEntry:
    return "LITNICE_BACKEND_CAP_TEST_ENTRY";
  case BackendFeature::FusedCausalAttentionF32:
    return "LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32";
  case BackendFeature::FusedLinear:
    return "LITNICE_BACKEND_FUSED_LINEAR";
  case BackendFeature::FusedLinearGelu:
    return "LITNICE_BACKEND_FUSED_LINEAR_GELU";
  }
  return "an unknown bit";
}

void BackendFeatures::require(BackendFeature feature, const std::string &option,
                              const std::string &hint) const {
  if (has(feature)) return;
  const BackendComposition c = backend_.composition();
  std::string overlays;
  for (const std::string &o : c.overlays) overlays += (overlays.empty() ? "" : ", ") + o;
  throw std::runtime_error(option + " needs " + bit_name(feature) +
                           "; no loaded backend or overlay provides it (backend " +
                           c.base + "; overlays: " +
                           (overlays.empty() ? "none" : overlays) + ")" +
                           (hint.empty() ? "" : ": " + hint));
}
