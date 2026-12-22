// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include "hook_spec.hpp"
#include "hooks_plugin_api.h"

#include <cstdint>
#include <string>
#include <vector>

// Residual-stream capture through the core gateway (docs/HOOKS.md):
// the captured positions of each point are copied, or cast BF16 -> F32
// under bf16_mixed, into a dedicated F32 device buffer as each point runs
// (one gateway call per run of consecutive positions); one device-to-host
// read per prompt (read). Read-only: the stream is never
// written. The same calls on every backend: no device-specific code.
// Throws std::runtime_error on a gateway error.
class ResidualCapture {
public:
  // activation_dtype: the dtype of the residuals (a DType value). Refuses,
  // before any prompt, ops the gateway does not accept for it. The buffer
  // holds max_prompt_rows positions of every point.
  ResidualCapture(const LitniceCoreGatewayV1 &gateway, uint32_t activation_dtype,
                  int64_t d_model, std::vector<int> points,
                  hook_spec::PositionSpec positions, uint64_t max_prompt_rows);
  ~ResidualCapture();
  ResidualCapture(const ResidualCapture &) = delete;
  ResidualCapture &operator=(const ResidualCapture &) = delete;

  // Before a prompt's forward pass: resolves the positions for seq_len
  // tokens (throws, naming `what`, when one is out of range).
  void begin_prompt(int64_t seq_len, const std::string &what);
  // x: [1, seq_len, d_model] on the device, F32 or BF16.
  void after_residual(int point, const TensorViewStruct &x);
  // [n_positions, n_points, d_model] F32 on the host: one row of all
  // points per captured position.
  std::vector<float> read();

  const std::vector<int64_t> &resolved_positions() const { return resolved_; }

private:
  // Runs one gateway op; throws with the gateway's message.
  void invoke(uint32_t op, const TensorViewStruct *in, uint32_t n_in,
              TensorViewStruct *out, uint32_t n_out) const;
  void require(uint32_t op, uint32_t in_dtype, uint32_t out_dtype) const;

  const LitniceCoreGatewayV1 gateway_;
  const int64_t d_model_;
  const std::vector<int> points_;
  const hook_spec::PositionSpec positions_;
  const int64_t max_rows_;
  // Index of each point in points_, -1 when not captured.
  std::vector<int> slot_of_point_;
  // [n_points * max_rows, D] F32; for a prompt of n positions, point slot s
  // holds rows s*n .. s*n+n-1.
  TensorViewStruct buffer_{};
  int64_t seq_len_ = 0;
  std::vector<int64_t> resolved_;
};
