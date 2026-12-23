// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "residual.hpp"

#include "ops.hpp"

#include <backend_plugin_api.h>

void AddResidual::add(const TensorView &x, const TensorView &branch,
                      TensorView &out) const {
  ops_.add(x, branch, out);
}

void TestFusedResidual::add(const TensorView &x, const TensorView &branch,
                            TensorView &out) const {
  ops_.test_entry(LITNICE_BACKEND_TEST_OP_SCALED_ADD, {&x, &branch, &out}, {1.0f});
}
