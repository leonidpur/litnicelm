// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include "tensor.hpp"

// Called by Transformer::forward on the residual stream, for inference only
// (docs/HOOKS.md). Point 0: after the token embedding and apply_to_input
// (learned positions added; rope acts inside attention, so it is not in X).
// Point l+1: after block l. Every point comes before the final LayerNorm.
// x: [B, S, D] in the activation dtype, writable; valid only during the
// call (the layout may reuse that memory afterwards).
class IForwardHooks {
public:
  virtual ~IForwardHooks() = default;
  virtual void after_residual(int point, TensorView &x) = 0;
};
