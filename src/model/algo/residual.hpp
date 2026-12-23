// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// The residual connections of a transformer layer's forward pass: out = x +
// branch (the attention and the FFN output). model_algo.residual chooses the
// implementation: "add" (the default, the backend's add) or, in builds with
// LITNICELM_TEST_ALGOS, "test_fused" (TestFusedResidual, the backend's test
// entry; it exists to test explicitly selected backend features).

#include "tensor.hpp"

class Ops;

class IResidual {
public:
  virtual ~IResidual() = default;
  // out = x + branch; all [B, S, D].
  virtual void add(const TensorView &x, const TensorView &branch,
                   TensorView &out) const = 0;
};

class AddResidual final : public IResidual {
public:
  explicit AddResidual(const Ops &ops) : ops_(ops) {}
  void add(const TensorView &x, const TensorView &branch,
           TensorView &out) const override;

private:
  const Ops &ops_;
};

// out = x + 1 * branch through LITNICE_BACKEND_TEST_OP_SCALED_ADD: equal to
// AddResidual bit for bit when the test op computes x + alpha * y.
class TestFusedResidual final : public IResidual {
public:
  explicit TestFusedResidual(const Ops &ops) : ops_(ops) {}
  void add(const TensorView &x, const TensorView &branch,
           TensorView &out) const override;

private:
  const Ops &ops_;
};
