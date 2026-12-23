// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// The entries of LitniceBackendApiV1 (include/backend_plugin_api.h) as the
// program checks them: each with its group and what makes it required.

#include <backend_plugin_api.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace backend_entries {

// The table's entries with what makes each one required: kCore always;
// otherwise the group's bit (in capabilities or fused_ops) and, for a
// training entry, LITNICE_BACKEND_CAP_TRAINING too.
enum class Group { Core, Training, ExecContext, FileToDevice, Fused, NativeHandle, TestEntry };
struct Entry {
  const char *name;
  size_t offset;
  Group group;
  uint32_t bit;   // the fused_ops bit for Group::Fused
  bool training;  // also needs LITNICE_BACKEND_CAP_TRAINING
};

inline const std::vector<Entry> &all() {
#define LITNICE_ENTRY(name, group, bit, training) \
  Entry{#name, offsetof(LitniceBackendApiV1, name), group, bit, training}
  static const std::vector<Entry> table{
      LITNICE_ENTRY(create, Group::Core, 0u, false),
      LITNICE_ENTRY(destroy, Group::Core, 0u, false),
      LITNICE_ENTRY(last_error, Group::Core, 0u, false),
      LITNICE_ENTRY(device, Group::Core, 0u, false),
      LITNICE_ENTRY(precision_variants, Group::Core, 0u, false),
      LITNICE_ENTRY(fused_ops, Group::Core, 0u, false),
      LITNICE_ENTRY(capabilities, Group::Core, 0u, false),
      LITNICE_ENTRY(memory_info, Group::Core, 0u, false),
      LITNICE_ENTRY(alloc, Group::Core, 0u, false),
      LITNICE_ENTRY(free, Group::Core, 0u, false),
      LITNICE_ENTRY(copy_host2device, Group::Core, 0u, false),
      LITNICE_ENTRY(copy_device2host, Group::Core, 0u, false),
      LITNICE_ENTRY(copy, Group::Core, 0u, false),
      LITNICE_ENTRY(cast, Group::Core, 0u, false),
      LITNICE_ENTRY(fill, Group::Core, 0u, false),
      LITNICE_ENTRY(add, Group::Core, 0u, false),
      LITNICE_ENTRY(add_bias_rowwise, Group::Core, 0u, false),
      LITNICE_ENTRY(add_bias_relu_rowwise_inplace, Group::Core, 0u, false),
      LITNICE_ENTRY(add_bias_gelu_rowwise, Group::Core, 0u, false),
      LITNICE_ENTRY(mul_scalar, Group::Core, 0u, false),
      LITNICE_ENTRY(gemm_ranked_matrix_rhs, Group::Core, 0u, false),
      LITNICE_ENTRY(gemm_batched, Group::Core, 0u, false),
      LITNICE_ENTRY(gemm_batched_rhs_t, Group::Core, 0u, false),
      LITNICE_ENTRY(layernorm_forward, Group::Core, 0u, false),
      LITNICE_ENTRY(embedding_lookup, Group::Core, 0u, false),
      LITNICE_ENTRY(softmax_rows, Group::Core, 0u, false),
      LITNICE_ENTRY(scaled_causal_softmax_rows, Group::Core, 0u, false),
      LITNICE_ENTRY(apply_causal_mask_inplace, Group::Core, 0u, false),
      LITNICE_ENTRY(rotary_embedding_inplace, Group::Core, 0u, false),
      LITNICE_ENTRY(timing_prepare, Group::Core, 0u, false),
      LITNICE_ENTRY(timing_mark_begin, Group::Core, 0u, false),
      LITNICE_ENTRY(timing_mark_end, Group::Core, 0u, false),
      LITNICE_ENTRY(timing_report, Group::Core, 0u, false),
      LITNICE_ENTRY(add_inplace, Group::Training, 0u, true),
      LITNICE_ENTRY(sum_squares_f32, Group::Training, 0u, true),
      LITNICE_ENTRY(read_scalar_f32, Group::Training, 0u, true),
      LITNICE_ENTRY(relu, Group::Training, 0u, true),
      LITNICE_ENTRY(relu_backward, Group::Training, 0u, true),
      LITNICE_ENTRY(relu_backward_inplace, Group::Training, 0u, true),
      LITNICE_ENTRY(gelu_backward, Group::Training, 0u, true),
      LITNICE_ENTRY(row_sum, Group::Training, 0u, true),
      LITNICE_ENTRY(gemm_ranked_matrix_rhs_t, Group::Training, 0u, true),
      LITNICE_ENTRY(gemm_ranked_reduce_lhs_t, Group::Training, 0u, true),
      LITNICE_ENTRY(gemm_ranked_reduce_lhs_t_accumulate, Group::Training, 0u, true),
      LITNICE_ENTRY(gemm_batched_lhs_t, Group::Training, 0u, true),
      LITNICE_ENTRY(layernorm_backward, Group::Training, 0u, true),
      LITNICE_ENTRY(accumulate_embedding_grads, Group::Training, 0u, true),
      LITNICE_ENTRY(cross_entropy_mean, Group::Training, 0u, true),
      LITNICE_ENTRY(cross_entropy_mean_backward_inplace, Group::Training, 0u, true),
      LITNICE_ENTRY(backward_from_logits_targets, Group::Training, 0u, true),
      LITNICE_ENTRY(softmax_backward_rows, Group::Training, 0u, true),
      LITNICE_ENTRY(softmax_backward_causal_rows, Group::Training, 0u, true),
      LITNICE_ENTRY(adamw_step, Group::Training, 0u, true),
      LITNICE_ENTRY(gemm, Group::Training, 0u, true),
      LITNICE_ENTRY(transpose, Group::Training, 0u, true),
      LITNICE_ENTRY(add_bias_relu_rowwise, Group::Training, 0u, true),
      LITNICE_ENTRY(start_exec_context_iteration, Group::ExecContext, 0u, false),
      LITNICE_ENTRY(finish_exec_context_iteration, Group::ExecContext, 0u, false),
      LITNICE_ENTRY(start_exec_context_group, Group::ExecContext, 0u, false),
      LITNICE_ENTRY(finish_exec_context_group, Group::ExecContext, 0u, false),
      LITNICE_ENTRY(gemm_batched_exec_context, Group::ExecContext, 0u, false),
      LITNICE_ENTRY(gemm_batched_rhs_t_exec_context, Group::ExecContext, 0u, false),
      LITNICE_ENTRY(scaled_causal_softmax_rows_exec_context, Group::ExecContext, 0u, false),
      LITNICE_ENTRY(gemm_batched_lhs_t_exec_context, Group::ExecContext, 0u, true),
      LITNICE_ENTRY(softmax_backward_causal_rows_exec_context, Group::ExecContext, 0u, true),
      LITNICE_ENTRY(causal_attention_forward, Group::Fused,
                    LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT, false),
      LITNICE_ENTRY(causal_attention_backward, Group::Fused,
                    LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT, true),
      LITNICE_ENTRY(linear_forward, Group::Fused, LITNICE_BACKEND_FUSED_LINEAR, false),
      LITNICE_ENTRY(linear_backward_params, Group::Fused, LITNICE_BACKEND_FUSED_LINEAR, true),
      LITNICE_ENTRY(linear_backward_params_accumulate, Group::Fused,
                    LITNICE_BACKEND_FUSED_LINEAR, true),
      LITNICE_ENTRY(linear_forward_gelu, Group::Fused, LITNICE_BACKEND_FUSED_LINEAR_GELU,
                    false),
      LITNICE_ENTRY(linear_forward_gelu_aux, Group::Fused,
                    LITNICE_BACKEND_FUSED_LINEAR_GELU, true),
      LITNICE_ENTRY(linear_backward_input_dgelu, Group::Fused,
                    LITNICE_BACKEND_FUSED_LINEAR_GELU, true),
      LITNICE_ENTRY(read_file2device, Group::FileToDevice, 0u, false),
      LITNICE_ENTRY(native_handle, Group::NativeHandle, 0u, false),
      LITNICE_ENTRY(test_entry, Group::TestEntry, 0u, false),
      LITNICE_ENTRY(causal_attention_f32_forward, Group::Fused,
                    LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32, false),
      LITNICE_ENTRY(causal_attention_f32_backward, Group::Fused,
                    LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32, true),
  };
#undef LITNICE_ENTRY
  return table;
}

inline bool is_set(const LitniceBackendApiV1 &table, const Entry &e) {
  void (*fn)() = nullptr;
  std::memcpy(&fn, reinterpret_cast<const char *>(&table) + e.offset, sizeof(fn));
  return fn != nullptr;
}

// Why e is required, or nullptr when it is not.
inline const char *required_by(const Entry &e, uint32_t capabilities,
                               uint32_t fused_ops) {
  const bool training = (capabilities & LITNICE_BACKEND_CAP_TRAINING) != 0u;
  if (e.training && !training) return nullptr;
  switch (e.group) {
  case Group::Core:
    return "the mandatory core";
  case Group::Training:
    return "LITNICE_BACKEND_CAP_TRAINING";
  case Group::ExecContext:
    if ((capabilities & LITNICE_BACKEND_CAP_EXEC_CONTEXT) == 0u) return nullptr;
    return e.training ? "LITNICE_BACKEND_CAP_EXEC_CONTEXT with LITNICE_BACKEND_CAP_TRAINING"
                      : "LITNICE_BACKEND_CAP_EXEC_CONTEXT";
  case Group::FileToDevice:
    return (capabilities & LITNICE_BACKEND_CAP_FILE_TO_DEVICE) != 0u
               ? "LITNICE_BACKEND_CAP_FILE_TO_DEVICE"
               : nullptr;
  case Group::Fused:
    if ((fused_ops & e.bit) == 0u) return nullptr;
    return e.training ? "its fused_ops bit with LITNICE_BACKEND_CAP_TRAINING"
                      : "its fused_ops bit";
  case Group::NativeHandle:
    return (capabilities & LITNICE_BACKEND_CAP_NATIVE_HANDLE) != 0u
               ? "LITNICE_BACKEND_CAP_NATIVE_HANDLE"
               : nullptr;
  case Group::TestEntry:
    return (capabilities & LITNICE_BACKEND_CAP_TEST_ENTRY) != 0u
               ? "LITNICE_BACKEND_CAP_TEST_ENTRY"
               : nullptr;
  }
  return nullptr;
}

} // namespace backend_entries
