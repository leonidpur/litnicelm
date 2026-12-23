// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// The setup check behind every explicitly selected backend feature
// (include/backend_plugin_api.h, "Selection"): the algo class or command that
// an option selects asks for its bit once, before it runs, and gets one kind
// of message naming the option, the bit and what is loaded. A set bit alone
// never selects anything.

#include "device_backend.hpp"

#include <string>

enum class BackendFeature {
  Training,                     // LITNICE_BACKEND_CAP_TRAINING
  ExecContext,                  // LITNICE_BACKEND_CAP_EXEC_CONTEXT
  FusedCausalAttentionBf16Act,  // LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT
  TestEntry,                    // LITNICE_BACKEND_CAP_TEST_ENTRY
  FusedCausalAttentionF32,      // LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32
  FusedLinear,                  // LITNICE_BACKEND_FUSED_LINEAR
  FusedLinearGelu,              // LITNICE_BACKEND_FUSED_LINEAR_GELU
};

class BackendFeatures {
public:
  explicit BackendFeatures(const DeviceBackend &backend) : backend_(backend) {}

  bool has(BackendFeature feature) const;
  // Throws unless the backend, with its overlays, provides feature:
  //   "<option> needs <bit>; no loaded backend or overlay provides it
  //    (backend <library>; overlays: <libraries or none>)[: <hint>]"
  void require(BackendFeature feature, const std::string &option,
               const std::string &hint = "") const;
  static const char *bit_name(BackendFeature feature);

private:
  const DeviceBackend &backend_;
};
