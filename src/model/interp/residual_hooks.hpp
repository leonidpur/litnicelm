// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include "arena.hpp"
#include "hook_spec.hpp"
#include "i_forward_hooks.hpp"
#include "ops.hpp"

#include <cstdint>
#include <memory>
#include <vector>

class DeviceBackend;

// Capture and override on the residual stream (docs/HOOKS.md).
//
// Capture: the rows (point, position) are copied, or cast BF16 -> F32 under
// bf16_mixed, into a dedicated F32 device buffer as each point runs; one
// device-to-host read after the forward pass (read_capture).
// Override: per prompt, F32 vectors are uploaded once (begin_prompt) and
// written, cast to the activation dtype, into the residual stream at their
// point, after that point's capture.
class ResidualHooks final : public IForwardHooks {
public:
  // points and positions as from hook_spec; max_overrides: the most
  // override entries any one prompt has (0: none).
  ResidualHooks(DeviceBackend &backend, const Ops &ops, int64_t d_model,
                std::vector<int> points, std::vector<int64_t> positions,
                size_t max_overrides);

  // Before each forward pass: resolves the positions for a prompt of
  // seq_len tokens (throws, naming `what`, when one is out of range) and
  // uploads that prompt's override vectors.
  void begin_prompt(int64_t seq_len,
                    const std::vector<const OverrideEntry *> &overrides,
                    const std::string &what);

  void after_residual(int point, TensorView &x) override;

  // After the forward pass: [n_points, n_positions, D] F32 on the host.
  std::vector<float> read_capture();

  // The positions of the current prompt, resolved (absolute).
  const std::vector<int64_t> &resolved_positions() const { return resolved_; }

private:
  // A row of the residual stream and a row of a hooks buffer.
  struct RowLink {
    int64_t row = 0;
    int64_t slot = 0;
  };

  TensorView slot_row(TensorView &buffer, int64_t slot) const;

  DeviceBackend &backend_;
  const Ops &ops_;
  const int64_t d_model_;
  const std::vector<int> points_;
  const std::vector<int64_t> positions_;
  const size_t max_overrides_;
  std::unique_ptr<Arena> capture_arena_;
  std::unique_ptr<Arena> override_arena_;
  TensorView capture_;   // [n_points * n_positions, D] F32
  TensorView overrides_; // [max_overrides, D] F32
  std::vector<int64_t> resolved_;
  // Per point index (0..max point): what to capture, then what to override.
  std::vector<std::vector<RowLink>> capture_at_;
  std::vector<std::vector<RowLink>> override_at_;
};
