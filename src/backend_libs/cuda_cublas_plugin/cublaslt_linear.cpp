// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "cublaslt_linear.hpp"
#include "cuda_checks.hpp"
#include "cuda_cublas_plugin_events.hpp"

#include <litnicelm_utils/view_geometry.hpp>

#include <sstream>
#include <stdexcept>
#include <string>

namespace cuda_cublas_plugin {

namespace {

constexpr size_t kWorkspaceBytes = 4u << 20;

void check_lt(cublasStatus_t status, const char *what) {
  check_cublas(status, what);
}

cudaDataType_t cuda_type(DType dtype) {
  return dtype == DType::BF16 ? CUDA_R_16BF : CUDA_R_32F;
}

// Rows of a [..., C] view.
int64_t rows_of(const TensorView &view) {
  return static_cast<int64_t>(view.numel()) / view.dim(view.rank() - 1);
}

template <typename T>
void set_attr(cublasLtMatmulDesc_t desc, cublasLtMatmulDescAttributes_t attr,
              const T &value) {
  check_lt(cublasLtMatmulDescSetAttribute(desc, attr, &value, sizeof(value)),
           "cublasLtMatmulDescSetAttribute");
}

const char *epilogue_name(cublasLtEpilogue_t epilogue) {
  switch (epilogue) {
  case CUBLASLT_EPILOGUE_BIAS: return "BIAS";
  case CUBLASLT_EPILOGUE_RELU_BIAS: return "RELU_BIAS";
  case CUBLASLT_EPILOGUE_GELU_BIAS: return "GELU_BIAS";
  case CUBLASLT_EPILOGUE_GELU_AUX_BIAS: return "GELU_AUX_BIAS";
  case CUBLASLT_EPILOGUE_DGELU: return "DGELU";
  case CUBLASLT_EPILOGUE_BGRADA: return "BGRADA";
  default: return "other";
  }
}

const char *type_name(cudaDataType_t type) {
  return type == CUDA_R_16BF ? "bf16" : type == CUDA_R_32F ? "f32" : "other";
}

// The largest power of two up to 256 that divides the address.
int64_t pointer_alignment(const void *ptr) {
  const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
  int64_t alignment = 1;
  while (alignment < 256 && address % static_cast<uintptr_t>(alignment * 2) == 0) {
    alignment *= 2;
  }
  return alignment;
}

} // namespace

CublasLtLinear::CublasLtLinear() {
  check_lt(cublasLtCreate(&handle_), "cublasLtCreate");
  check_cuda(cudaMalloc(&workspace_, kWorkspaceBytes),
             "cudaMalloc(cuBLASLt workspace)");
}

CublasLtLinear::~CublasLtLinear() {
  for (auto &entry : plans_) {
    Plan &p = entry.second;
    if (p.desc != nullptr) cublasLtMatmulDescDestroy(p.desc);
    if (p.a != nullptr) cublasLtMatrixLayoutDestroy(p.a);
    if (p.b != nullptr) cublasLtMatrixLayoutDestroy(p.b);
    if (p.d != nullptr) cublasLtMatrixLayoutDestroy(p.d);
  }
  if (workspace_ != nullptr) cudaFree(workspace_);
  if (handle_ != nullptr) cublasLtDestroy(handle_);
}

CublasLtLinear::Plan &CublasLtLinear::plan(cublasOperation_t op_a,
                                           cublasOperation_t op_b, int64_t m,
                                           int64_t n, int64_t k,
                                           cudaDataType_t ab_type,
                                           cudaDataType_t d_type,
                                           cublasLtEpilogue_t epilogue,
                                           const Aux &aux) {
  const std::vector<int64_t> key{op_a,    op_b,     m,      n,
                                 k,       ab_type,  d_type, epilogue,
                                 aux.type, aux.ld, aux.alignment};
  auto found = plans_.find(key);
  if (found != plans_.end()) {
    return found->second;
  }
  Plan &p = plans_[key];
  check_lt(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
           "cublasLtMatmulDescCreate");
  set_attr(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, op_a);
  set_attr(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, op_b);
  set_attr(p.desc, CUBLASLT_MATMUL_DESC_EPILOGUE, epilogue);
  // DGELU has no bias; with an F32 bias type set, CUDA 12.2's cuBLASLt has
  // no algorithm for BF16 DGELU.
  if (epilogue != CUBLASLT_EPILOGUE_DGELU) {
    const cudaDataType_t bias_type = CUDA_R_32F;
    set_attr(p.desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, bias_type);
  }
  if (aux.ld != 0) {
    // The heuristic reads the aux pointer only for its alignment: an
    // address with exactly the key's alignment stands in for the real one.
    const int32_t aux_type = aux.type;
    set_attr(p.desc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE, aux_type);
    set_attr(p.desc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, aux.ld);
    const void *aligned = reinterpret_cast<const void *>(
        static_cast<uintptr_t>(aux.alignment == 256 ? 256 * 1024 : aux.alignment * 3));
    set_attr(p.desc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, aligned);
  }
  // A is m x k (column-major, ld m), stored k x m when transposed; B is
  // k x n, stored n x k when transposed; D is m x n.
  if (op_a == CUBLAS_OP_N) {
    check_lt(cublasLtMatrixLayoutCreate(&p.a, ab_type, m, k, m), "layout A");
  } else {
    check_lt(cublasLtMatrixLayoutCreate(&p.a, ab_type, k, m, k), "layout A");
  }
  if (op_b == CUBLAS_OP_N) {
    check_lt(cublasLtMatrixLayoutCreate(&p.b, ab_type, k, n, k), "layout B");
  } else {
    check_lt(cublasLtMatrixLayoutCreate(&p.b, ab_type, n, k, n), "layout B");
  }
  check_lt(cublasLtMatrixLayoutCreate(&p.d, d_type, m, n, m), "layout D");

  cublasLtMatmulPreference_t preference = nullptr;
  check_lt(cublasLtMatmulPreferenceCreate(&preference), "preference");
  const uint64_t workspace = kWorkspaceBytes;
  check_lt(cublasLtMatmulPreferenceSetAttribute(
               preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace,
               sizeof(workspace)),
           "preference workspace");
  // Split-K partials reduced in FP32 (or not split), as the cuBLAS path's
  // CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION.
  const uint32_t schemes =
      CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
  check_lt(cublasLtMatmulPreferenceSetAttribute(
               preference, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &schemes,
               sizeof(schemes)),
           "preference reduction scheme");
  cublasLtMatmulHeuristicResult_t result{};
  int found_count = 0;
  const cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(
      handle_, p.desc, p.a, p.b, p.d, p.d, preference, 1, &result, &found_count);
  cublasLtMatmulPreferenceDestroy(preference);
  p.supported = status == CUBLAS_STATUS_SUCCESS && found_count > 0;
  if (p.supported) {
    p.algo = result.algo;
  }
  std::ostringstream line;
  line << epilogue_name(epilogue) << " ab=" << type_name(ab_type)
       << " d=" << type_name(d_type) << " m=" << m << " n=" << n << " k=" << k
       << (p.supported ? ": cuBLASLt" : ": no algorithm, GEMM + kernel fallback");
  plugin_log(cuda_cublas_plugin_events::kLtPlan, line.str());
  return p;
}

bool CublasLtLinear::try_forward(const TensorView &x, const TensorView &w,
                                 const TensorView &bias, bool relu,
                                 TensorView &out) {
  if (!x.is_contiguous() || !w.is_contiguous() || !out.is_contiguous() ||
      !bias.is_contiguous()) {
    return false;
  }
  // Row-major out [T, N] = x [T, K] w [K, N] is column-major
  // out^T (N x T) = w^T (N x K, ld N) x^T (K x T, ld K).
  const int64_t T = rows_of(x);
  const int64_t K = w.dim(0);
  const int64_t N = w.dim(1);
  Plan &p = plan(CUBLAS_OP_N, CUBLAS_OP_N, N, T, K, cuda_type(x.dtype()),
                 cuda_type(out.dtype()),
                 relu ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_BIAS,
                 Aux{});
  if (!p.supported) {
    return false;
  }
  const void *bias_ptr = bias.data();
  set_attr(p.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias_ptr);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  check_lt(cublasLtMatmul(handle_, p.desc, &alpha, w.data(), p.a, x.data(), p.b,
                          &beta, out.data(), p.d, out.data(), p.d, &p.algo,
                          workspace_, kWorkspaceBytes, nullptr),
           "cublasLtMatmul (linear_forward)");
  return true;
}

bool CublasLtLinear::try_forward_gelu(const TensorView &x, const TensorView &w,
                                      const TensorView &bias, TensorView &out,
                                      TensorView &aux) {
  const bool with_aux = aux.data() != nullptr;
  if (!x.is_contiguous() || !w.is_contiguous() || !out.is_contiguous() ||
      !bias.is_contiguous() || (with_aux && !aux.is_contiguous())) {
    return false;
  }
  // As try_forward; aux (row-major [T, N], like out) is column-major
  // N x T with ld N, which cuBLASLt needs divisible by 8.
  const int64_t T = rows_of(x);
  const int64_t K = w.dim(0);
  const int64_t N = w.dim(1);
  Aux aux_desc;
  if (with_aux) {
    if (N % 8 != 0) {
      return false;
    }
    aux_desc = Aux{cuda_type(aux.dtype()), N, pointer_alignment(aux.data())};
  }
  Plan &p = plan(CUBLAS_OP_N, CUBLAS_OP_N, N, T, K, cuda_type(x.dtype()),
                 cuda_type(out.dtype()),
                 with_aux ? CUBLASLT_EPILOGUE_GELU_AUX_BIAS
                          : CUBLASLT_EPILOGUE_GELU_BIAS,
                 aux_desc);
  if (!p.supported) {
    return false;
  }
  const void *bias_ptr = bias.data();
  set_attr(p.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias_ptr);
  if (with_aux) {
    void *aux_ptr = aux.data();
    set_attr(p.desc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, aux_ptr);
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  check_lt(cublasLtMatmul(handle_, p.desc, &alpha, w.data(), p.a, x.data(), p.b,
                          &beta, out.data(), p.d, out.data(), p.d, &p.algo,
                          workspace_, kWorkspaceBytes, nullptr),
           "cublasLtMatmul (linear_forward_gelu)");
  return true;
}

bool CublasLtLinear::try_backward_input_dgelu(const TensorView &dy,
                                              const TensorView &w,
                                              const TensorView &aux,
                                              TensorView &dx) {
  if (!dy.is_contiguous() || !w.is_contiguous() || !aux.is_contiguous() ||
      !dx.is_contiguous()) {
    return false;
  }
  // Row-major dx [T, K] = dy [T, N] w^T, w [K, N], is column-major
  // dx^T (K x T) = w' (K x N) dy^T (N x T): A = w, stored N x K (ld N) and
  // transposed; B = dy^T, N x T (ld N). aux, like dx, is K x T with ld K.
  const int64_t T = rows_of(dy);
  const int64_t K = w.dim(0);
  const int64_t N = w.dim(1);
  if (K % 8 != 0) {
    return false;
  }
  Plan &p = plan(CUBLAS_OP_T, CUBLAS_OP_N, K, T, N, cuda_type(dy.dtype()),
                 cuda_type(dx.dtype()), CUBLASLT_EPILOGUE_DGELU,
                 Aux{cuda_type(aux.dtype()), K, pointer_alignment(aux.data())});
  if (!p.supported) {
    return false;
  }
  const void *aux_ptr = aux.data();
  set_attr(p.desc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, aux_ptr);
  const float alpha = 1.0f;
  const float beta = 0.0f;
  check_lt(cublasLtMatmul(handle_, p.desc, &alpha, w.data(), p.a, dy.data(),
                          p.b, &beta, dx.data(), p.d, dx.data(), p.d, &p.algo,
                          workspace_, kWorkspaceBytes, nullptr),
           "cublasLtMatmul (linear_backward_input_dgelu)");
  return true;
}

bool CublasLtLinear::try_backward_params(const TensorView &x,
                                         const TensorView &dy, TensorView &dw,
                                         TensorView &dbias, bool accumulate) {
  if (!x.is_contiguous() || !dy.is_contiguous() || !dw.is_contiguous() ||
      !dbias.is_contiguous()) {
    return false;
  }
  // Row-major dw [K, N] = x^T [K, T] dy [T, N] is column-major
  // dw^T (N x K) = dy^T (N x T, ld N) (x^T)^T, x stored K x T (ld K).
  // BGRADA sums A = dy^T over T: the bias gradient, length N.
  const int64_t T = rows_of(x);
  const int64_t K = dw.dim(0);
  const int64_t N = dw.dim(1);
  Plan &p = plan(CUBLAS_OP_N, CUBLAS_OP_T, N, K, T, cuda_type(x.dtype()),
                 cuda_type(dw.dtype()), CUBLASLT_EPILOGUE_BGRADA, Aux{});
  if (!p.supported) {
    return false;
  }
  const void *dbias_ptr = dbias.data();
  set_attr(p.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, dbias_ptr);
  const float alpha = 1.0f;
  const float beta = accumulate ? 1.0f : 0.0f;
  check_lt(cublasLtMatmul(handle_, p.desc, &alpha, dy.data(), p.a, x.data(),
                          p.b, &beta, dw.data(), p.d, dw.data(), p.d, &p.algo,
                          workspace_, kWorkspaceBytes, nullptr),
           "cublasLtMatmul (linear_backward_params)");
  return true;
}

} // namespace cuda_cublas_plugin
