// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "cuda_tensor_view.hpp"

#include <litnicelm_utils/view_geometry.hpp>
#include <litnicelm_utils/checks.hpp>

#include <array>
#include <string>

namespace cuda_cublas_plugin {

const TensorView &to_tensor_view(const TensorViewStruct &abi) {
  return as_tensor_view(abi, "cuda cublas plugin");
}

namespace {

// The byte distance between consecutive rows, rows running over all leading
// dims, if that distance is the same everywhere: the stride of the innermost
// leading axis longer than 1, with every outer such axis spanning exactly
// the rows inside it. Size-1 axes do not matter. Returns false otherwise.
bool uniform_row_stride(const TensorView &view, int64_t &stride) {
  stride = 0;
  int64_t span = -1;  // bytes covered by the rows of the axes seen so far
  for (size_t axis = view.rank() >= 2 ? view.rank() - 1 : 0; axis-- > 0;) {
    if (view.dim(axis) == 1) {
      continue;
    }
    if (span < 0) {
      stride = view.stride_bytes(axis);
    } else if (view.stride_bytes(axis) != span) {
      return false;
    }
    span = view.stride_bytes(axis) * view.dim(axis);
  }
  return true;
}

// The view's elements lie back to back in row-major order. Size-1 axes may
// have any stride, as when an [S] row of ids is sliced to its first n.
bool dense_ignoring_unit_axes(const TensorView &view) {
  int64_t expected = static_cast<int64_t>(dtype_size(view.dtype()));
  for (size_t axis = view.rank(); axis-- > 0;) {
    if (view.dim(axis) == 1) {
      continue;
    }
    if (view.stride_bytes(axis) != expected) {
      return false;
    }
    expected *= view.dim(axis);
  }
  return true;
}

} // namespace

KernelTensorView to_kernel_tensor_view(const TensorView &view) {
  int64_t row_stride = 0;
  checker().check(CheckKind::Capability, uniform_row_stride(view, row_stride),
                  "cuda_cublas_plugin",
                  "kernels need evenly spaced rows; this view's leading axes "
                  "are not");
  return {view.data(), tensor_rows(view), tensor_cols(view), row_stride};
}

KernelTensorView to_kernel_index_vector_view(const TensorView &view) {
  // Read as one column of numel ids, one per row.
  checker().check(CheckKind::Capability, dense_ignoring_unit_axes(view),
                  "cuda_cublas_plugin", "id tensors must be contiguous");
  return {view.data(), static_cast<int64_t>(view.numel()), 1,
          static_cast<int64_t>(dtype_size(view.dtype()))};
}

bool is_power_of_two(uint32_t x) { return x != 0 && (x & (x - 1)) == 0; }

int64_t tensor_cols(const TensorView &view) {
  return view.rank() == 0 ? 0 : view.dim(view.rank() - 1);
}

int64_t tensor_rows(const TensorView &view) {
  if (view.rank() == 0) {
    return 0;
  }
  if (view.rank() == 1) {
    return 1;
  }
  int64_t rows = 1;
  for (size_t i = 0; i + 1 < view.rank(); ++i) {
    rows *= view.dim(i);
  }
  return rows;
}

uint64_t row_bytes(const TensorView &view) {
  return static_cast<uint64_t>(tensor_cols(view)) * dtype_size(view.dtype());
}

bool has_storage(const TensorView &view) {
  return tensor_rows(view) == 0 || tensor_cols(view) == 0 || view.data() != nullptr;
}

bool is_cuda_row_major(const TensorView &view) {
  const int64_t elem_size = static_cast<int64_t>(dtype_size(view.dtype()));
  return view.device() == Device::GPU && has_storage(view) &&
         view.rank() >= 2 &&
         view.stride_bytes(view.rank() - 1) == elem_size &&
         view.stride_bytes(view.rank() - 2) >= tensor_cols(view) * elem_size;
}

bool is_cuda_f32_row_major(const TensorView &view) {
  return view.dtype() == DType::F32 && is_cuda_row_major(view);
}

bool is_cuda_f32_contiguous_row_major(const TensorView &view) {
  return is_cuda_f32_row_major(view) && view.is_contiguous_row_major();
}

void *prefix_matrix_ptr(TensorView &view, uint64_t prefix) {
  return static_cast<uint8_t *>(view.data()) +
         view_geometry::prefix_byte_offset(view, prefix, 2);
}

const void *prefix_matrix_ptr(const TensorView &view, uint64_t prefix) {
  return static_cast<const uint8_t *>(view.data()) +
         view_geometry::prefix_byte_offset(view, prefix, 2);
}

PrecisionVariant precision_variant_of(const TensorView &activation) {
  return activation.dtype() == DType::BF16 ? PrecisionVariant::Bf16Act : PrecisionVariant::F32;
}

DType activation_dtype(PrecisionVariant v) {
  return v == PrecisionVariant::Bf16Act ? DType::BF16 : DType::F32;
}

void check_cuda_row_major(const TensorView &view, const char *what) {
  checker().check(CheckKind::Capability, is_cuda_row_major(view),
                  "cuda_cublas_plugin", [&] {
                    return std::string(what) +
                           " requires a row-major GPU tensor";
                  });
}

void check_cuda_row_major(const TensorView &view,
                          std::initializer_list<DType> dtypes,
                          const char *what) {
  check_cuda_row_major(view, what);
  bool supported = false;
  for (DType dtype : dtypes) {
    supported = supported || view.dtype() == dtype;
  }
  checker().check(CheckKind::Capability, supported, "cuda_cublas_plugin", [&] {
    std::string allowed;
    for (DType dtype : dtypes) {
      allowed += (allowed.empty() ? "" : ", ") + std::string(dtype_name(dtype));
    }
    return std::string(what) + " requires dtype " + allowed + ", got " +
           dtype_name(view.dtype());
  });
}

int leading_dim(const TensorView &view) {
  return static_cast<int>(view.stride_bytes(view.rank() - 2) /
                          static_cast<int64_t>(dtype_size(view.dtype())));
}

void copy_tensor_2d(const TensorView &src, const TensorView &dst,
                    cudaMemcpyKind kind, const char *what) {
  checker().check(CheckKind::Contract,
                  tensor_rows(src) == tensor_rows(dst) &&
                      tensor_cols(src) == tensor_cols(dst) &&
                      src.dtype() == dst.dtype(),
                  "cuda_cublas_plugin", [&] {
                    return std::string(what) + " shape or dtype mismatch";
                  });
  if (tensor_rows(src) == 0 || tensor_cols(src) == 0) {
    return;
  }
  // One flat copy when both sides are dense: cudaMemcpy2D is slow on many
  // narrow rows, such as the [N,1] view of the whole gradient buffer.
  if (dense_ignoring_unit_axes(src) && dense_ignoring_unit_axes(dst)) {
    check_cuda(cudaMemcpy(dst.data(), src.data(),
                          static_cast<size_t>(src.numel() * dtype_size(src.dtype())),
                          kind),
               what);
    return;
  }
  const size_t width = static_cast<size_t>(row_bytes(src));
  // A pitch for cudaMemcpy2D: the row stride, or the row width when there
  // is only one row (its stride may then be anything, even 0).
  const auto pitch = [width](int64_t stride, int64_t rows) {
    return rows <= 1 ? width : static_cast<size_t>(stride);
  };
  // One 2D copy when the rows of each side are evenly spaced.
  int64_t src_stride = 0;
  int64_t dst_stride = 0;
  if (uniform_row_stride(src, src_stride) && uniform_row_stride(dst, dst_stride)) {
    const int64_t rows = tensor_rows(src);
    check_cuda(cudaMemcpy2D(dst.data(), pitch(dst_stride, rows), src.data(),
                            pitch(src_stride, rows), width,
                            static_cast<size_t>(rows), kind),
               what);
    return;
  }
  // Otherwise one 2D copy per matrix (last two dims), whose rows are evenly
  // spaced; this needs both sides to have the same shape.
  bool same_shape = src.rank() == dst.rank();
  for (size_t axis = 0; same_shape && axis < src.rank(); ++axis) {
    same_shape = src.dim(axis) == dst.dim(axis);
  }
  checker().check(CheckKind::Capability, same_shape, "cuda_cublas_plugin", [&] {
    return std::string(what) +
           " of unevenly spaced rows requires src and dst of the same shape";
  });
  const size_t rank = src.rank();
  const int64_t rows = src.dim(rank - 2);
  const uint64_t matrices = view_geometry::prefix_count(src, 2);
  for (uint64_t m = 0; m < matrices; ++m) {
    check_cuda(cudaMemcpy2D(const_cast<void *>(prefix_matrix_ptr(dst, m)),
                            pitch(dst.stride_bytes(rank - 2), rows),
                            prefix_matrix_ptr(src, m),
                            pitch(src.stride_bytes(rank - 2), rows), width,
                            static_cast<size_t>(rows), kind),
               what);
  }
}

} // namespace cuda_cublas_plugin
