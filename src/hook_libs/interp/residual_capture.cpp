// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "residual_capture.hpp"

#include "hook_spec.hpp"
#include <litnicelm_utils/dtype.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace {
constexpr uint32_t kErrLen = 512;

// Rows row .. row+n-1 of a [rows, D] or [1, S, D] tensor, as an [n, D] view.
TensorViewStruct rows_view(const TensorViewStruct &t, int64_t row, int64_t n) {
  const uint32_t r = t.ndim; // row axis r-2, element axis r-1
  TensorViewStruct v{};
  v.ptr = static_cast<uint8_t *>(t.ptr) + row * t.strides_bytes[r - 2];
  v.device_id = t.device_id;
  v.dtype_id = t.dtype_id;
  v.ndim = 2;
  v.dims[0] = n;
  v.dims[1] = t.dims[r - 1];
  v.strides_bytes[0] = t.strides_bytes[r - 2];
  v.strides_bytes[1] = t.strides_bytes[r - 1];
  return v;
}
} // namespace

ResidualCapture::ResidualCapture(const LitniceCoreGatewayV1 &gateway,
                                 uint32_t activation_dtype, int64_t d_model,
                                 std::vector<int> points,
                                 hook_spec::PositionSpec positions,
                                 uint64_t max_prompt_rows)
    : gateway_(gateway), d_model_(d_model), points_(std::move(points)),
      positions_(std::move(positions)),
      max_rows_(static_cast<int64_t>(std::max<uint64_t>(max_prompt_rows, 1))) {
  if (gateway_.abi_version != LITNICE_CORE_GATEWAY_ABI_VERSION) {
    throw std::runtime_error("capture: core gateway version " +
                             std::to_string(gateway_.abi_version) + ", want " +
                             std::to_string(LITNICE_CORE_GATEWAY_ABI_VERSION));
  }
  const uint32_t f32 = static_cast<uint32_t>(DType::F32);
  require(LITNICE_OP_ALLOC, f32, f32);
  require(activation_dtype == f32 ? LITNICE_OP_COPY : LITNICE_OP_CAST,
          activation_dtype, f32);
  require(LITNICE_OP_TO_HOST, f32, f32);
  int max_point = 0;
  for (int p : points_) {
    max_point = std::max(max_point, p);
  }
  slot_of_point_.assign(static_cast<size_t>(max_point) + 1, -1);
  for (size_t i = 0; i < points_.size(); ++i) {
    slot_of_point_[static_cast<size_t>(points_[i])] = static_cast<int>(i);
  }
  buffer_.dtype_id = f32;
  buffer_.ndim = 2;
  buffer_.dims[0] =
      static_cast<int64_t>(std::max<size_t>(points_.size(), 1)) * max_rows_;
  buffer_.dims[1] = d_model_;
  invoke(LITNICE_OP_ALLOC, nullptr, 0, &buffer_, 1);
}

ResidualCapture::~ResidualCapture() {
  if (buffer_.ptr != nullptr) {
    char err[kErrLen] = {};
    // Best effort: the gateway frees what is left when the plugin unloads.
    (void)gateway_.invoke(gateway_.ctx, LITNICE_OP_FREE, &buffer_, 1, nullptr, 0,
                          nullptr, 0, err, kErrLen);
  }
}

void ResidualCapture::invoke(uint32_t op, const TensorViewStruct *in, uint32_t n_in,
                             TensorViewStruct *out, uint32_t n_out) const {
  char err[kErrLen] = {};
  if (gateway_.invoke(gateway_.ctx, op, in, n_in, out, n_out, nullptr, 0, err,
                      kErrLen) != 0) {
    throw std::runtime_error(std::string("capture: ") + err);
  }
}

void ResidualCapture::require(uint32_t op, uint32_t in_dtype, uint32_t out_dtype) const {
  char err[kErrLen] = {};
  if (gateway_.supports(gateway_.ctx, op, in_dtype, out_dtype, err, kErrLen) != 1) {
    throw std::runtime_error(std::string("capture: ") + err);
  }
}

void ResidualCapture::begin_prompt(int64_t seq_len, const std::string &what) {
  seq_len_ = seq_len;
  resolved_ = hook_spec::resolve_positions(positions_, seq_len, what);
  if (static_cast<int64_t>(resolved_.size()) > max_rows_) {
    throw std::runtime_error("capture: " + what + ": " + std::to_string(resolved_.size()) +
                             " positions, more than the planned " +
                             std::to_string(max_rows_));
  }
}

void ResidualCapture::after_residual(int point, const TensorViewStruct &x) {
  if (point < 0 || static_cast<size_t>(point) >= slot_of_point_.size() ||
      slot_of_point_[static_cast<size_t>(point)] < 0) {
    return;
  }
  if (x.ndim != 3 || x.dims[0] != 1 || x.dims[1] != seq_len_ || x.dims[2] != d_model_) {
    throw std::runtime_error("capture: point " + std::to_string(point) +
                             ": expected a [1, " + std::to_string(seq_len_) + ", " +
                             std::to_string(d_model_) + "] residual");
  }
  const int64_t n = static_cast<int64_t>(resolved_.size());
  const int64_t slot0 = static_cast<int64_t>(slot_of_point_[static_cast<size_t>(point)]) * n;
  const uint32_t op = x.dtype_id == static_cast<uint32_t>(DType::F32)
                          ? LITNICE_OP_COPY
                          : LITNICE_OP_CAST;
  // One call per run of consecutive positions ("all" is a single run).
  for (int64_t j = 0; j < n;) {
    int64_t len = 1;
    while (j + len < n && resolved_[static_cast<size_t>(j + len)] ==
                              resolved_[static_cast<size_t>(j)] + len) {
      ++len;
    }
    const TensorViewStruct src = rows_view(x, resolved_[static_cast<size_t>(j)], len);
    TensorViewStruct dst = rows_view(buffer_, slot0 + j, len);
    invoke(op, &src, 1, &dst, 1);
    j += len;
  }
}

std::vector<float> ResidualCapture::read() {
  const size_t n_points = points_.size();
  const size_t n_pos = resolved_.size();
  const size_t d = static_cast<size_t>(d_model_);
  const size_t rows = n_points * n_pos;
  std::vector<float> staged(rows * d);
  if (rows == 0) {
    return staged;
  }
  TensorViewStruct used = buffer_;
  used.dims[0] = static_cast<int64_t>(rows);
  TensorViewStruct host = used;
  host.ptr = staged.data();
  host.device_id = 0; // CPU
  invoke(LITNICE_OP_TO_HOST, &used, 1, &host, 1);
  // [points, positions, D] -> [positions, points, D]
  std::vector<float> out(rows * d);
  for (size_t s = 0; s < n_points; ++s) {
    for (size_t j = 0; j < n_pos; ++j) {
      std::copy_n(staged.begin() + static_cast<std::ptrdiff_t>((s * n_pos + j) * d), d,
                  out.begin() + static_cast<std::ptrdiff_t>((j * n_points + s) * d));
    }
  }
  return out;
}
