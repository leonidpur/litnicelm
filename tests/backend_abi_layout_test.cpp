// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

// The layout of the backend C ABI (include/backend_plugin_api.h) is pinned:
// any change to the size or to an entry's offset fails to compile, so V1 can
// only grow by appending (and the version is bumped for anything else). Then,
// for every backend plugin given on the command line, the exported table is
// well formed (version, struct_size, the mandatory core) and a failing op
// returns nonzero with its message in last_error: no exception leaves it.
//
// Usage: backend_abi_layout_test <backend plugin .so>...

#include <backend_plugin_api.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>

static_assert(LITNICE_BACKEND_ABI_VERSION == 1u, "ABI version");
static_assert(sizeof(void (*)(void)) == 8, "the layout below assumes 64-bit pointers");
static_assert(offsetof(LitniceBackendApiV1, abi_version) == 0, "layout");
static_assert(offsetof(LitniceBackendApiV1, struct_size) == 4, "layout");
static_assert(sizeof(LitniceBackendApiV1) == 632, "LitniceBackendApiV1 size");
static_assert(LITNICE_BACKEND_API_V1_MIN_SIZE == 600u, "the minimum size is frozen");
#define ENTRY_AT(name, offset) \
  static_assert(offsetof(LitniceBackendApiV1, name) == (offset), "offset of " #name)
ENTRY_AT(create, 8);
ENTRY_AT(destroy, 16);
ENTRY_AT(last_error, 24);
ENTRY_AT(device, 32);
ENTRY_AT(precision_variants, 40);
ENTRY_AT(fused_ops, 48);
ENTRY_AT(capabilities, 56);
ENTRY_AT(memory_info, 64);
ENTRY_AT(alloc, 72);
ENTRY_AT(free, 80);
ENTRY_AT(copy_host2device, 88);
ENTRY_AT(copy_device2host, 96);
ENTRY_AT(copy, 104);
ENTRY_AT(cast, 112);
ENTRY_AT(fill, 120);
ENTRY_AT(add, 128);
ENTRY_AT(add_bias_rowwise, 136);
ENTRY_AT(add_bias_relu_rowwise_inplace, 144);
ENTRY_AT(add_bias_gelu_rowwise, 152);
ENTRY_AT(mul_scalar, 160);
ENTRY_AT(gemm_ranked_matrix_rhs, 168);
ENTRY_AT(gemm_batched, 176);
ENTRY_AT(gemm_batched_rhs_t, 184);
ENTRY_AT(layernorm_forward, 192);
ENTRY_AT(embedding_lookup, 200);
ENTRY_AT(softmax_rows, 208);
ENTRY_AT(scaled_causal_softmax_rows, 216);
ENTRY_AT(apply_causal_mask_inplace, 224);
ENTRY_AT(rotary_embedding_inplace, 232);
ENTRY_AT(add_inplace, 240);
ENTRY_AT(sum_squares_f32, 248);
ENTRY_AT(read_scalar_f32, 256);
ENTRY_AT(relu, 264);
ENTRY_AT(relu_backward, 272);
ENTRY_AT(relu_backward_inplace, 280);
ENTRY_AT(gelu_backward, 288);
ENTRY_AT(row_sum, 296);
ENTRY_AT(gemm_ranked_matrix_rhs_t, 304);
ENTRY_AT(gemm_ranked_reduce_lhs_t, 312);
ENTRY_AT(gemm_ranked_reduce_lhs_t_accumulate, 320);
ENTRY_AT(gemm_batched_lhs_t, 328);
ENTRY_AT(layernorm_backward, 336);
ENTRY_AT(accumulate_embedding_grads, 344);
ENTRY_AT(cross_entropy_mean, 352);
ENTRY_AT(cross_entropy_mean_backward_inplace, 360);
ENTRY_AT(backward_from_logits_targets, 368);
ENTRY_AT(softmax_backward_rows, 376);
ENTRY_AT(softmax_backward_causal_rows, 384);
ENTRY_AT(adamw_step, 392);
ENTRY_AT(gemm, 400);
ENTRY_AT(transpose, 408);
ENTRY_AT(add_bias_relu_rowwise, 416);
ENTRY_AT(start_exec_context_iteration, 424);
ENTRY_AT(finish_exec_context_iteration, 432);
ENTRY_AT(start_exec_context_group, 440);
ENTRY_AT(finish_exec_context_group, 448);
ENTRY_AT(gemm_batched_exec_context, 456);
ENTRY_AT(gemm_batched_rhs_t_exec_context, 464);
ENTRY_AT(scaled_causal_softmax_rows_exec_context, 472);
ENTRY_AT(gemm_batched_lhs_t_exec_context, 480);
ENTRY_AT(softmax_backward_causal_rows_exec_context, 488);
ENTRY_AT(causal_attention_forward, 496);
ENTRY_AT(causal_attention_backward, 504);
ENTRY_AT(linear_forward, 512);
ENTRY_AT(linear_backward_params, 520);
ENTRY_AT(linear_backward_params_accumulate, 528);
ENTRY_AT(linear_forward_gelu, 536);
ENTRY_AT(linear_forward_gelu_aux, 544);
ENTRY_AT(linear_backward_input_dgelu, 552);
ENTRY_AT(read_file2device, 560);
ENTRY_AT(timing_prepare, 568);
ENTRY_AT(timing_mark_begin, 576);
ENTRY_AT(timing_mark_end, 584);
ENTRY_AT(timing_report, 592);
// Appended after LITNICE_BACKEND_API_V1_MIN_SIZE: the first starts there.
ENTRY_AT(native_handle, 600);
ENTRY_AT(test_entry, 608);
ENTRY_AT(causal_attention_f32_forward, 616);
ENTRY_AT(causal_attention_f32_backward, 624);
#undef ENTRY_AT

static_assert(sizeof(LitniceBackendMemoryInfo) == 24, "LitniceBackendMemoryInfo");
static_assert(offsetof(LitniceBackendMemoryInfo, free_bytes) == 8, "layout");
static_assert(offsetof(LitniceBackendMemoryInfo, total_bytes) == 16, "layout");
static_assert(LITNICE_BACKEND_TIMING_MAX_OPS == 64u, "timing ops");
static_assert(sizeof(LitniceBackendTimingTotal) == 24, "LitniceBackendTimingTotal");
static_assert(offsetof(LitniceBackendTimingTotal, count) == 8, "layout");
static_assert(offsetof(LitniceBackendTimingTotal, total_nanoseconds) == 16, "layout");
static_assert(sizeof(LitniceBackendTimingReport) == 1560, "LitniceBackendTimingReport");
static_assert(offsetof(LitniceBackendTimingReport, total_count) == 1536, "layout");
static_assert(offsetof(LitniceBackendTimingReport, marked_span_nanoseconds) == 1544, "layout");
static_assert(offsetof(LitniceBackendTimingReport, dropped_marks) == 1552, "layout");

static_assert(LITNICE_BACKEND_CAP_TRAINING == 1u << 0, "capability bits");
static_assert(LITNICE_BACKEND_CAP_EXEC_CONTEXT == 1u << 1, "capability bits");
static_assert(LITNICE_BACKEND_CAP_FILE_TO_DEVICE == 1u << 2, "capability bits");
static_assert(LITNICE_BACKEND_CAP_NATIVE_HANDLE == 1u << 3, "capability bits");
static_assert(LITNICE_BACKEND_CAP_TEST_ENTRY == 1u << 4, "capability bits");
static_assert(LITNICE_NATIVE_HANDLE_CUDA_STREAM == 1u && LITNICE_NATIVE_HANDLE_CUDA_DEVICE == 2u,
              "native handle kinds");
static_assert(LITNICE_BACKEND_TEST_OP_SCALED_ADD == 1u, "test ops");

static_assert(sizeof(LitniceBackendBase) == 24, "LitniceBackendBase");
static_assert(offsetof(LitniceBackendBase, device) == 4, "layout");
static_assert(offsetof(LitniceBackendBase, api) == 8, "layout");
static_assert(offsetof(LitniceBackendBase, instance) == 16, "layout");
static_assert(sizeof(LitniceBackendOverlayV1) == 40, "LitniceBackendOverlayV1");
static_assert(LITNICE_BACKEND_OVERLAY_V1_MIN_SIZE == 40u, "the minimum size is frozen");
static_assert(offsetof(LitniceBackendOverlayV1, struct_size) == 4, "layout");
static_assert(offsetof(LitniceBackendOverlayV1, create) == 8, "layout");
static_assert(offsetof(LitniceBackendOverlayV1, destroy) == 16, "layout");
static_assert(offsetof(LitniceBackendOverlayV1, ops) == 24, "layout");
static_assert(offsetof(LitniceBackendOverlayV1, ops_struct_size) == 32, "layout");
static_assert(offsetof(LitniceBackendOverlayV1, reserved) == 36, "layout");
static_assert(LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT == 1u << 0, "fused bits");
static_assert(LITNICE_BACKEND_FUSED_LINEAR == 1u << 1, "fused bits");
static_assert(LITNICE_BACKEND_FUSED_LINEAR_GELU == 1u << 2, "fused bits");
static_assert(LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32 == 1u << 3, "fused bits");
static_assert(LITNICE_BACKEND_PRECISION_F32 == 1u << 0, "precision bits");
static_assert(LITNICE_BACKEND_PRECISION_BF16ACT == 1u << 1, "precision bits");

namespace {

int failures = 0;
void check(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  failures += ok ? 0 : 1;
}

LitniceTensor f32_vector(float *data, int64_t n) {
  LitniceTensor t;
  std::memset(&t, 0, sizeof(t));
  t.ptr = data;
  t.ndim = 1;
  t.dims[0] = n;
  t.strides_bytes[0] = static_cast<int64_t>(sizeof(float));
  t.dtype_id = LITNICE_DTYPE_F32;
  t.device_id = LITNICE_DEVICE_CPU;
  return t;
}

void check_plugin(const char *path) {
  void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  check(lib != nullptr, std::string("dlopen ") + path);
  if (lib == nullptr) return;
  auto get = reinterpret_cast<LitniceBackendGetApiFn>(dlsym(lib, "litnice_backend_get_api"));
  const LitniceBackendApiV1 *api = get ? get() : nullptr;
  check(api != nullptr, std::string(path) + " exports litnice_backend_get_api");
  if (api == nullptr) return;
  check(api->abi_version == LITNICE_BACKEND_ABI_VERSION &&
            api->struct_size == sizeof(LitniceBackendApiV1),
        std::string(path) + ": abi_version 1, struct_size " + std::to_string(api->struct_size));
  char err[256] = {0};
  void *b = api->create(LITNICE_DEVICE_CPU, err, sizeof(err));
  if (b == nullptr) {
    // A GPU-only plugin: create failed with a message, without throwing.
    check(err[0] != '\0', std::string(path) + ": cpu refused with a message: " + err);
    b = api->create(LITNICE_DEVICE_GPU, err, sizeof(err));
    if (b == nullptr) {
      std::printf("[SKIP] %s: no device: %s\n", path, err);
      return;
    }
  }
  uint32_t device = 99;
  check(api->device(b, &device) == 0 && device <= LITNICE_DEVICE_GPU,
        std::string(path) + ": device()");
  uint32_t caps = 0;
  check(api->capabilities(b, &caps) == 0, std::string(path) + ": capabilities()");
  if ((caps & LITNICE_BACKEND_CAP_NATIVE_HANDLE) != 0u) {
    // A CUDA stream handle (8 bytes; 0 is the legacy default stream) and the
    // device ordinal; a wrong out_size is refused with a message.
    void *stream = reinterpret_cast<void *>(1);
    int ordinal = -1;
    const int rc_stream =
        api->native_handle(b, LITNICE_NATIVE_HANDLE_CUDA_STREAM, &stream, sizeof(stream));
    const int rc_device =
        api->native_handle(b, LITNICE_NATIVE_HANDLE_CUDA_DEVICE, &ordinal, sizeof(ordinal));
    check(rc_stream == 0 && rc_device == 0 && ordinal >= 0,
          std::string(path) + ": native_handle stream and device (ordinal " +
              std::to_string(ordinal) + ")");
    const int rc = api->native_handle(b, LITNICE_NATIVE_HANDLE_CUDA_DEVICE, &ordinal, 1);
    const char *message = api->last_error(b);
    check(rc != 0 && message != nullptr && message[0] != '\0',
          std::string(path) + ": native_handle with a wrong out_size fails: \"" +
              (message ? message : "(null)") + "\"");
  } else {
    check(device == LITNICE_DEVICE_CPU,
          std::string(path) + ": a CPU backend has no native handles");
  }
  check(api->test_entry == nullptr && (caps & LITNICE_BACKEND_CAP_TEST_ENTRY) == 0u,
        std::string(path) + ": no test entry");
  {
    uint32_t fused = 0;
    check(api->fused_ops(b, &fused) == 0 && fused == 0u &&
              api->causal_attention_forward == nullptr &&
              api->causal_attention_backward == nullptr &&
              api->linear_forward == nullptr && api->linear_backward_params == nullptr &&
              api->linear_backward_params_accumulate == nullptr &&
              api->linear_forward_gelu == nullptr && api->linear_forward_gelu_aux == nullptr &&
              api->linear_backward_input_dgelu == nullptr &&
              api->causal_attention_f32_forward == nullptr &&
              api->causal_attention_f32_backward == nullptr,
          std::string(path) + ": in-tree backends set no fused ops and no fused entries");
  }
  if (device == LITNICE_DEVICE_CPU) {
    // add with a numel mismatch fails: nonzero, the reason in last_error.
    float x[3] = {1, 2, 3}, y[2] = {1, 2}, out[3] = {0, 0, 0};
    const LitniceTensor a = f32_vector(x, 3), c = f32_vector(y, 2), o = f32_vector(out, 3);
    const int rc = api->add(b, &a, &c, &o);
    const char *message = api->last_error(b);
    check(rc != 0 && message != nullptr && message[0] != '\0',
          std::string(path) + ": failing add returns " + std::to_string(rc) +
              ", last_error \"" + (message ? message : "(null)") + "\"");
    const LitniceTensor good = f32_vector(y, 2);
    float sum[2] = {0, 0};
    const LitniceTensor s = f32_vector(sum, 2);
    check(api->add(b, &good, &good, &s) == 0 && sum[0] == 2.0f && sum[1] == 4.0f,
          std::string(path) + ": add then works");
  }
  api->destroy(b);
}

}  // namespace

int main(int argc, char **argv) {
  check(true, "LitniceBackendApiV1 layout: 632 bytes, 78 entries at their offsets "
              "(600 frozen as the minimum); overlay structs pinned");
  for (int i = 1; i < argc; ++i) check_plugin(argv[i]);
  return failures == 0 ? 0 : 1;
}
