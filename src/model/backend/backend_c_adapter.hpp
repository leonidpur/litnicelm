// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// The backend ABI table (include/backend_plugin_api.h) over a DeviceBackend:
// how the program's own backend libraries (the CPU, OpenBLAS and CUDA
// plugins) export their C++ backends. Every entry catches what the backend
// throws and returns it through last_error, so nothing unwinds across the
// ABI. Every entry is set except test_entry (the program's own backends have
// no test ops), so each capability bit is the backend's own answer;
// native_handle works for a backend that is also a NativeHandleSource.
//
// Usage, in the one translation unit that exports the table:
//   struct Traits {
//     static constexpr const char *kName = "my backend";
//     static DeviceBackend *create(uint32_t device);  // throws on failure
//   };
//   extern "C" const LitniceBackendApiV1 *litnice_backend_get_api(void) {
//     return backend_c_adapter::api<Traits>();
//   }

#include <backend_plugin_api.h>

#include "device_backend.hpp"
#include "native_handle_source.hpp"
#include "tensor.hpp"

#include <cstdint>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <memory>
#include <string>

namespace backend_c_adapter {

// One instance as the ABI sees it: the backend and its last error.
struct Instance {
  std::unique_ptr<DeviceBackend> backend;
  std::string last_error;
};

inline void copy_message(const char *what, char *err, uint32_t err_len) {
  if (err == nullptr || err_len == 0) return;
  std::strncpy(err, what, err_len - 1);
  err[err_len - 1] = '\0';
}

// Runs f(backend); 0 on success, 1 with the message kept on failure.
template <class F> int guard(void *opaque, F &&f) noexcept {
  if (opaque == nullptr) return 1;
  Instance &in = *static_cast<Instance *>(opaque);
  try {
    f(*in.backend);
    return 0;
  } catch (const std::exception &e) {
    try { in.last_error = e.what(); } catch (...) {}
  } catch (...) {
    try { in.last_error = "unknown error"; } catch (...) {}
  }
  return 1;
}

template <class Traits> const TensorView &in(const LitniceTensor *t) {
  return as_tensor_view(*t, Traits::kName);
}
// An output view: a copy the backend may write through.
template <class Traits> TensorView out(const LitniceTensor *t) {
  return as_tensor_view(*t, Traits::kName);
}

template <class Traits> LitniceBackendApiV1 make_api() {
  using T = LitniceTensor;
  LitniceBackendApiV1 a{};
  a.abi_version = LITNICE_BACKEND_ABI_VERSION;
  a.struct_size = sizeof(LitniceBackendApiV1);

  a.create = [](uint32_t device, char *err, uint32_t err_len) noexcept -> void * {
    try {
      std::unique_ptr<Instance> inst(new Instance());
      inst->backend.reset(Traits::create(device));
      if (!inst->backend) {
        copy_message("create returned no backend", err, err_len);
        return nullptr;
      }
      return inst.release();
    } catch (const std::exception &e) {
      copy_message(e.what(), err, err_len);
    } catch (...) {
      copy_message("unknown error", err, err_len);
    }
    return nullptr;
  };
  a.destroy = [](void *b) noexcept {
    try { delete static_cast<Instance *>(b); } catch (...) {}
  };
  a.last_error = [](void *b) noexcept -> const char * {
    if (b == nullptr) return "null backend instance";
    return static_cast<Instance *>(b)->last_error.c_str();
  };
  a.device = [](void *b, uint32_t *o) noexcept {
    return guard(b, [&](DeviceBackend &d) { *o = static_cast<uint32_t>(d.device()); });
  };
  a.precision_variants = [](void *b, uint32_t *o) noexcept {
    return guard(b, [&](DeviceBackend &d) { *o = d.precision_variants(); });
  };
  a.fused_ops = [](void *b, uint32_t *o) noexcept {
    return guard(b, [&](DeviceBackend &d) { *o = d.fused_ops(); });
  };
  a.capabilities = [](void *b, uint32_t *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      *o = (d.supports_training() ? LITNICE_BACKEND_CAP_TRAINING : 0u) |
           (d.supports_exec_context_iteration() ? LITNICE_BACKEND_CAP_EXEC_CONTEXT : 0u) |
           (d.is_file2device_read_supported() ? LITNICE_BACKEND_CAP_FILE_TO_DEVICE : 0u) |
           (dynamic_cast<const NativeHandleSource *>(&d) != nullptr
                ? LITNICE_BACKEND_CAP_NATIVE_HANDLE
                : 0u);
    });
  };
  a.memory_info = [](void *b, LitniceBackendMemoryInfo *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      const DeviceMemoryInfo info = d.memory_info();
      *o = LitniceBackendMemoryInfo{info.available ? 1u : 0u, 0u, info.free_bytes,
                                    info.total_bytes};
    });
  };

  a.alloc = [](void *b, uint64_t bytes, uint32_t alignment, void **o) noexcept {
    return guard(b, [&](DeviceBackend &d) { *o = d.alloc(bytes, alignment); });
  };
  a.free = [](void *b, void *p) noexcept {
    return guard(b, [&](DeviceBackend &d) { d.free(p); });
  };
  a.copy_host2device = [](void *b, void *dst, const void *src, uint64_t n) noexcept {
    return guard(b, [&](DeviceBackend &d) { d.copy_host2device(dst, src, n); });
  };
  a.copy_device2host = [](void *b, void *dst, const void *src, uint64_t n) noexcept {
    return guard(b, [&](DeviceBackend &d) { d.copy_device2host(dst, src, n); });
  };
  a.copy = [](void *b, const T *src, const T *dst) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView o = out<Traits>(dst);
      d.copy(in<Traits>(src), o);
    });
  };
  a.cast = [](void *b, const T *src, const T *dst) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView o = out<Traits>(dst);
      d.cast(in<Traits>(src), o);
    });
  };
  a.fill = [](void *b, const T *t, float v) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView o = out<Traits>(t);
      d.fill(o, v);
    });
  };

  a.add = [](void *b, const T *x, const T *y, const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.add(in<Traits>(x), in<Traits>(y), ov);
    });
  };
  a.add_bias_rowwise = [](void *b, const T *x, const T *bias, const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.add_bias_rowwise(in<Traits>(x), in<Traits>(bias), ov);
    });
  };
  a.add_bias_relu_rowwise_inplace = [](void *b, const T *x, const T *bias) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView xv = out<Traits>(x);
      d.add_bias_relu_rowwise_inplace(xv, in<Traits>(bias));
    });
  };
  a.add_bias_gelu_rowwise = [](void *b, const T *x, const T *bias, const T *pre,
                               const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView pv = out<Traits>(pre);
      TensorView ov = out<Traits>(o);
      d.add_bias_gelu_rowwise(in<Traits>(x), in<Traits>(bias), pv, ov);
    });
  };
  a.mul_scalar = [](void *b, const T *x, float s, const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.mul_scalar(in<Traits>(x), s, ov);
    });
  };
  a.gemm_ranked_matrix_rhs = [](void *b, const T *x, const T *y, const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.gemm_ranked_matrix_rhs(in<Traits>(x), in<Traits>(y), ov);
    });
  };
  a.gemm_batched = [](void *b, const T *x, const T *y, const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.gemm_batched(in<Traits>(x), in<Traits>(y), ov);
    });
  };
  a.gemm_batched_rhs_t = [](void *b, const T *x, const T *y, const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.gemm_batched_rhs_t(in<Traits>(x), in<Traits>(y), ov);
    });
  };
  a.layernorm_forward = [](void *b, const T *x, const T *g, const T *be,
                           const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.layernorm_forward(in<Traits>(x), in<Traits>(g), in<Traits>(be), ov);
    });
  };
  a.embedding_lookup = [](void *b, const T *table, const T *ids, const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.embedding_lookup(in<Traits>(table), in<Traits>(ids), ov);
    });
  };
  a.softmax_rows = [](void *b, const T *x, const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.softmax_rows(in<Traits>(x), ov);
    });
  };
  a.scaled_causal_softmax_rows = [](void *b, const T *s, float scale, const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.scaled_causal_softmax_rows(in<Traits>(s), scale, ov);
    });
  };
  a.apply_causal_mask_inplace = [](void *b, const T *s, float neg_inf) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView sv = out<Traits>(s);
      d.apply_causal_mask_inplace(sv, neg_inf);
    });
  };
  a.rotary_embedding_inplace = [](void *b, const T *x, int64_t n_heads, float base,
                                  uint32_t inverse, int64_t first_position) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView xv = out<Traits>(x);
      d.rotary_embedding_inplace(xv, n_heads, base, inverse != 0, first_position);
    });
  };

  a.add_inplace = [](void *b, const T *x, const T *y) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView xv = out<Traits>(x);
      d.add_inplace(xv, in<Traits>(y));
    });
  };
  a.sum_squares_f32 = [](void *b, const T *x, float *o) noexcept {
    return guard(b, [&](DeviceBackend &d) { *o = d.sum_squares_f32(in<Traits>(x)); });
  };
  a.read_scalar_f32 = [](void *b, const T *x, float *o) noexcept {
    return guard(b, [&](DeviceBackend &d) { *o = d.read_scalar_f32(in<Traits>(x)); });
  };
  a.relu = [](void *b, const T *x, const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.relu(in<Traits>(x), ov);
    });
  };
  a.relu_backward = [](void *b, const T *pre, const T *dout, const T *dx) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView dv = out<Traits>(dx);
      d.relu_backward(in<Traits>(pre), in<Traits>(dout), dv);
    });
  };
  a.relu_backward_inplace = [](void *b, const T *pre, const T *dout_dx) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView dv = out<Traits>(dout_dx);
      d.relu_backward_inplace(in<Traits>(pre), dv);
    });
  };
  a.gelu_backward = [](void *b, const T *pre, const T *dout, const T *dx) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView dv = out<Traits>(dx);
      d.gelu_backward(in<Traits>(pre), in<Traits>(dout), dv);
    });
  };
  a.row_sum = [](void *b, const T *x, const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.row_sum(in<Traits>(x), ov);
    });
  };
  a.gemm_ranked_matrix_rhs_t = [](void *b, const T *x, const T *y, const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.gemm_ranked_matrix_rhs_t(in<Traits>(x), in<Traits>(y), ov);
    });
  };
  a.gemm_ranked_reduce_lhs_t = [](void *b, const T *x, const T *y, const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.gemm_ranked_reduce_lhs_t(in<Traits>(x), in<Traits>(y), ov);
    });
  };
  a.gemm_ranked_reduce_lhs_t_accumulate = [](void *b, const T *x, const T *y,
                                             const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.gemm_ranked_reduce_lhs_t_accumulate(in<Traits>(x), in<Traits>(y), ov);
    });
  };
  a.gemm_batched_lhs_t = [](void *b, const T *x, const T *y, const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.gemm_batched_lhs_t(in<Traits>(x), in<Traits>(y), ov);
    });
  };
  a.layernorm_backward = [](void *b, const T *x, const T *g, const T *dout,
                            const T *dx, const T *dg, const T *db) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView dxv = out<Traits>(dx);
      TensorView dgv = out<Traits>(dg);
      TensorView dbv = out<Traits>(db);
      d.layernorm_backward(in<Traits>(x), in<Traits>(g), in<Traits>(dout), dxv, dgv, dbv);
    });
  };
  a.accumulate_embedding_grads = [](void *b, const T *ids, const T *d_cur,
                                    const T *d_tok) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView tv = out<Traits>(d_tok);
      d.accumulate_embedding_grads(in<Traits>(ids), in<Traits>(d_cur), tv);
    });
  };
  a.cross_entropy_mean = [](void *b, const T *logits, const T *targets,
                            const T *loss) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView lv = out<Traits>(loss);
      d.cross_entropy_mean(in<Traits>(logits), in<Traits>(targets), lv);
    });
  };
  a.cross_entropy_mean_backward_inplace = [](void *b, const T *logits,
                                             const T *targets, const T *loss) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView gv = out<Traits>(logits);
      TensorView lv = out<Traits>(loss);
      d.cross_entropy_mean_backward_inplace(gv, in<Traits>(targets), lv);
    });
  };
  a.backward_from_logits_targets = [](void *b, const T *logits, const T *targets) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView gv = out<Traits>(logits);
      d.backward_from_logits_targets(gv, in<Traits>(targets));
    });
  };
  a.softmax_backward_rows = [](void *b, const T *s, const T *dout, const T *dx) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView dv = out<Traits>(dx);
      d.softmax_backward_rows(in<Traits>(s), in<Traits>(dout), dv);
    });
  };
  a.softmax_backward_causal_rows = [](void *b, const T *s, const T *dout,
                                      const T *dx) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView dv = out<Traits>(dx);
      d.softmax_backward_causal_rows(in<Traits>(s), in<Traits>(dout), dv);
    });
  };
  a.adamw_step = [](void *b, const T *params, const T *grads, const T *m, const T *v,
                    uint64_t step, float lr, float beta1, float beta2, float wd,
                    uint32_t apply_wd) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView pv = out<Traits>(params);
      TensorView mv = out<Traits>(m);
      TensorView vv = out<Traits>(v);
      d.adamw_step(pv, in<Traits>(grads), mv, vv, step, lr, beta1, beta2, wd,
                   apply_wd != 0);
    });
  };
  a.gemm = [](void *b, const T *x, const T *y, const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.gemm(in<Traits>(x), in<Traits>(y), ov);
    });
  };
  a.transpose = [](void *b, const T *x, const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.transpose(in<Traits>(x), ov);
    });
  };
  a.add_bias_relu_rowwise = [](void *b, const T *x, const T *bias, const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.add_bias_relu_rowwise(in<Traits>(x), in<Traits>(bias), ov);
    });
  };

  a.start_exec_context_iteration = [](void *b) noexcept {
    return guard(b, [&](DeviceBackend &d) { d.start_exec_context_iteration(); });
  };
  a.finish_exec_context_iteration = [](void *b) noexcept {
    return guard(b, [&](DeviceBackend &d) { d.finish_exec_context_iteration(); });
  };
  a.start_exec_context_group = [](void *b) noexcept {
    return guard(b, [&](DeviceBackend &d) { d.start_exec_context_group(); });
  };
  a.finish_exec_context_group = [](void *b) noexcept {
    return guard(b, [&](DeviceBackend &d) { d.finish_exec_context_group(); });
  };
  a.gemm_batched_exec_context = [](void *b, const T *x, const T *y, const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.gemm_batched_exec_context(in<Traits>(x), in<Traits>(y), ov);
    });
  };
  a.gemm_batched_rhs_t_exec_context = [](void *b, const T *x, const T *y,
                                         const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.gemm_batched_rhs_t_exec_context(in<Traits>(x), in<Traits>(y), ov);
    });
  };
  a.scaled_causal_softmax_rows_exec_context = [](void *b, const T *s, float scale,
                                                 const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.scaled_causal_softmax_rows_exec_context(in<Traits>(s), scale, ov);
    });
  };
  a.gemm_batched_lhs_t_exec_context = [](void *b, const T *x, const T *y,
                                         const T *o) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView ov = out<Traits>(o);
      d.gemm_batched_lhs_t_exec_context(in<Traits>(x), in<Traits>(y), ov);
    });
  };
  a.softmax_backward_causal_rows_exec_context = [](void *b, const T *s, const T *dout,
                                                   const T *dx) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      TensorView dv = out<Traits>(dx);
      d.softmax_backward_causal_rows_exec_context(in<Traits>(s), in<Traits>(dout), dv);
    });
  };

  a.read_file2device = [](void *b, const char *path, void *dst, uint64_t size,
                          uint64_t offset) noexcept {
    return guard(b, [&](DeviceBackend &d) { d.read_file2device(path, dst, size, offset); });
  };

  a.timing_prepare = [](void *b, uint64_t max_marks) noexcept {
    return guard(b, [&](DeviceBackend &d) { d.timing_prepare(max_marks); });
  };
  a.timing_mark_begin = [](void *b, uint32_t op_id) noexcept {
    return guard(b, [&](DeviceBackend &d) { d.timing_mark_begin(op_id); });
  };
  a.timing_mark_end = [](void *b) noexcept {
    return guard(b, [&](DeviceBackend &d) { d.timing_mark_end(); });
  };
  a.timing_report = [](void *b, LitniceBackendTimingReport *o) noexcept {
    return guard(b, [&](DeviceBackend &d) { *o = d.timing_report(); });
  };
  a.native_handle = [](void *b, uint32_t kind, void *o, uint32_t size) noexcept {
    return guard(b, [&](DeviceBackend &d) {
      const auto *source = dynamic_cast<const NativeHandleSource *>(&d);
      if (source == nullptr) {
        throw std::runtime_error(std::string(Traits::kName) +
                                 ": no native handles");
      }
      if (!source->native_handle(kind, o, size)) {
        throw std::runtime_error(std::string(Traits::kName) +
                                 ": no native handle of kind " +
                                 std::to_string(kind) + " with out_size " +
                                 std::to_string(size));
      }
    });
  };
  a.test_entry = nullptr;
  // In-tree backends set no fused ops; optional fused ops can be added by
  // backend overlays.
  a.causal_attention_forward = nullptr;
  a.causal_attention_backward = nullptr;
  a.linear_forward = nullptr;
  a.linear_backward_params = nullptr;
  a.linear_backward_params_accumulate = nullptr;
  a.linear_forward_gelu = nullptr;
  a.linear_forward_gelu_aux = nullptr;
  a.linear_backward_input_dgelu = nullptr;
  a.causal_attention_f32_forward = nullptr;
  a.causal_attention_f32_backward = nullptr;
  return a;
}

// The table, built once.
template <class Traits> const LitniceBackendApiV1 *api() {
  static const LitniceBackendApiV1 table = make_api<Traits>();
  return &table;
}

} // namespace backend_c_adapter
