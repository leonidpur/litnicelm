// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "residual_hooks.hpp"

#include "backend/device_backend.hpp"
#include "host_tensor_stage.hpp"
#include <litnicelm_utils/checks.hpp>

#include <algorithm>
#include <cstring>
#include <set>
#include <stdexcept>
#include <utility>

namespace {
constexpr uint32_t kAlignment = 256;

uint64_t f32_rows_bytes(size_t rows, int64_t d_model) {
  return static_cast<uint64_t>(std::max<size_t>(rows, 1)) *
         static_cast<uint64_t>(d_model) * sizeof(float);
}
} // namespace

ResidualHooks::ResidualHooks(DeviceBackend &backend, const Ops &ops,
                             int64_t d_model, std::vector<int> points,
                             std::vector<int64_t> positions,
                             size_t max_overrides)
    : backend_(backend),
      ops_(ops),
      d_model_(d_model),
      points_(std::move(points)),
      positions_(std::move(positions)),
      max_overrides_(max_overrides) {
  const size_t capture_rows = points_.size() * positions_.size();
  capture_arena_ = std::make_unique<Arena>(backend_, backend_.device(),
                                           f32_rows_bytes(capture_rows, d_model_),
                                           kAlignment);
  override_arena_ = std::make_unique<Arena>(
      backend_, backend_.device(), f32_rows_bytes(max_overrides_, d_model_),
      kAlignment);
  capture_ = TensorView(backend_.device(), DType::F32, capture_arena_->ptr(),
                        Shape{static_cast<int64_t>(std::max<size_t>(capture_rows, 1)),
                              d_model_});
  overrides_ = TensorView(backend_.device(), DType::F32, override_arena_->ptr(),
                          Shape{static_cast<int64_t>(std::max<size_t>(max_overrides_, 1)),
                                d_model_});
}

TensorView ResidualHooks::slot_row(TensorView &buffer, int64_t slot) const {
  return buffer.subrows(slot, 1);
}

void ResidualHooks::begin_prompt(int64_t seq_len,
                                 const std::vector<const OverrideEntry *> &overrides,
                                 const std::string &what) {
  checker().check(CheckKind::Contract, overrides.size() <= max_overrides_,
                  "ResidualHooks", "more overrides than reserved");
  int max_point = 0;
  for (int p : points_) {
    max_point = std::max(max_point, p);
  }
  for (const OverrideEntry *e : overrides) {
    max_point = std::max(max_point, e->point);
  }
  capture_at_.assign(static_cast<size_t>(max_point) + 1, {});
  override_at_.assign(static_cast<size_t>(max_point) + 1, {});

  resolved_.clear();
  for (int64_t p : positions_) {
    resolved_.push_back(hook_spec::resolve_position(p, seq_len, what));
  }
  for (size_t i = 0; i < points_.size(); ++i) {
    for (size_t j = 0; j < resolved_.size(); ++j) {
      capture_at_[static_cast<size_t>(points_[i])].push_back(
          {resolved_[j], static_cast<int64_t>(i * resolved_.size() + j)});
    }
  }

  std::set<std::pair<int, int64_t>> seen;
  if (overrides.empty()) {
    return;
  }
  Tensor host = Tensor::make_cpu(
      DType::F32, Shape{static_cast<int64_t>(overrides.size()), d_model_});
  float *dst = reinterpret_cast<float *>(host.view().data());
  for (size_t k = 0; k < overrides.size(); ++k) {
    const OverrideEntry &e = *overrides[k];
    const int64_t row = hook_spec::resolve_position(e.position, seq_len,
                                                    what + " override");
    if (!seen.insert({e.point, row}).second) {
      throw std::runtime_error(what + ": two overrides at layer " +
                               std::to_string(e.point) + ", position " +
                               std::to_string(row));
    }
    std::memcpy(dst + k * static_cast<size_t>(d_model_), e.vector.data(),
                static_cast<size_t>(d_model_) * sizeof(float));
    override_at_[static_cast<size_t>(e.point)].push_back(
        {row, static_cast<int64_t>(k)});
  }
  TensorView device_rows = overrides_.subrows(0, static_cast<int64_t>(overrides.size()));
  host_tensor_stage::copy_from_cpu(backend_, host.view(), device_rows,
                                   "ResidualHooks(overrides)");
}

void ResidualHooks::after_residual(int point, TensorView &x) {
  if (point < 0 || static_cast<size_t>(point) >= capture_at_.size()) {
    return;
  }
  const Checker &c = checker();
  c.check_rank(x, 3, "ResidualHooks x");
  c.check(CheckKind::Contract, x.dim(0) == 1 && x.dim(2) == d_model_,
          "ResidualHooks", "x must be [1, S, d_model]");
  TensorView rows = x.select(0, 0);
  for (const RowLink &link : capture_at_[static_cast<size_t>(point)]) {
    const TensorView src = rows.subrows(link.row, 1);
    TensorView dst = slot_row(capture_, link.slot);
    if (src.dtype() == DType::F32) {
      ops_.copy(src, dst);
    } else {
      ops_.cast(src, dst);
    }
  }
  for (const RowLink &link : override_at_[static_cast<size_t>(point)]) {
    const TensorView src = slot_row(overrides_, link.slot);
    TensorView dst = rows.subrows(link.row, 1);
    if (dst.dtype() == DType::F32) {
      ops_.copy(src, dst);
    } else {
      ops_.cast(src, dst);
    }
  }
}

std::vector<float> ResidualHooks::read_capture() {
  const int64_t rows = static_cast<int64_t>(points_.size() * positions_.size());
  std::vector<float> out(static_cast<size_t>(rows * d_model_));
  if (rows == 0) {
    return out;
  }
  TensorView host(Device::CPU, DType::F32, out.data(), Shape{rows, d_model_});
  host_tensor_stage::copy_to_cpu(backend_, capture_.subrows(0, rows), host,
                                 "ResidualHooks(capture)");
  return out;
}
