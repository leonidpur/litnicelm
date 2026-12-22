// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "core_gateway.hpp"

#include "arena.hpp"
#include "backend/device_backend.hpp"
#include "tensor.hpp"
#include <litnicelm_utils/dtype.hpp>

#include <cstdio>
#include <exception>
#include <stdexcept>
#include <utility>

namespace {

constexpr uint32_t kAlignment = 256;
// Largest tensor ALLOC hands out (64 TiB): keeps size arithmetic exact.
constexpr uint64_t kMaxBytes = uint64_t{1} << 46;

struct OpSpec {
  const char *name;
  uint32_t n_in;
  uint32_t n_out;
};

// Indexed by op id; entry 0 is the invalid id.
constexpr OpSpec kOps[] = {
    {nullptr, 0, 0},
    {"ALLOC", 0, 1},
    {"FREE", 1, 0},
    {"COPY", 1, 1},
    {"CAST", 1, 1},
    {"TO_HOST", 1, 1},
};
constexpr uint32_t kOpCount = sizeof(kOps) / sizeof(kOps[0]);

bool known_op(uint32_t op) { return op > 0 && op < kOpCount; }

std::string op_name(uint32_t op) {
  return known_op(op) ? kOps[op].name : "op " + std::to_string(op);
}

bool known_dtype(uint32_t d) {
  return d == static_cast<uint32_t>(DType::F32) ||
         d == static_cast<uint32_t>(DType::I32) ||
         d == static_cast<uint32_t>(DType::BF16);
}

std::string dtype_str(uint32_t d) {
  return known_dtype(d) ? dtype_name(static_cast<DType>(d))
                        : "dtype " + std::to_string(d);
}

void set_err(char *err, uint32_t err_len, const std::string &msg) {
  if (err != nullptr && err_len > 0) {
    std::snprintf(err, err_len, "%s", msg.c_str());
  }
}

[[noreturn]] void fail(const std::string &msg) { throw std::runtime_error(msg); }

uint64_t element_count(const TensorViewStruct &t) {
  uint64_t n = 1;
  for (uint32_t i = 0; i < t.ndim; ++i) {
    n *= static_cast<uint64_t>(t.dims[i]);
  }
  return n;
}

// Bytes from ptr to one past the last element the view reaches.
uint64_t extent_bytes(const TensorViewStruct &t) {
  uint64_t last = 0;
  for (uint32_t i = 0; i < t.ndim; ++i) {
    last += static_cast<uint64_t>(t.dims[i] - 1) *
            static_cast<uint64_t>(t.strides_bytes[i]);
  }
  return last + dtype_size(static_cast<DType>(t.dtype_id));
}

bool is_contiguous(const TensorViewStruct &t) {
  int64_t want = static_cast<int64_t>(dtype_size(static_cast<DType>(t.dtype_id)));
  for (uint32_t i = t.ndim; i-- > 0;) {
    if (t.dims[i] != 1 && t.strides_bytes[i] != want) {
      return false;
    }
    want *= t.dims[i];
  }
  return true;
}

void set_contiguous_strides(TensorViewStruct &t) {
  int64_t stride = static_cast<int64_t>(dtype_size(static_cast<DType>(t.dtype_id)));
  for (uint32_t i = t.ndim; i-- > 0;) {
    t.strides_bytes[i] = stride;
    stride *= t.dims[i];
  }
  for (uint32_t i = t.ndim; i < LITNICELM_MAX_TENSOR_RANK; ++i) {
    t.dims[i] = 0;
    t.strides_bytes[i] = 0;
  }
}

std::string shape_str(const TensorViewStruct &t) {
  std::string s = "[";
  for (uint32_t i = 0; i < t.ndim; ++i) {
    s += (i ? ", " : "") + std::to_string(t.dims[i]);
  }
  return s + "]";
}

bool same_shape(const TensorViewStruct &a, const TensorViewStruct &b) {
  if (a.ndim != b.ndim) {
    return false;
  }
  for (uint32_t i = 0; i < a.ndim; ++i) {
    if (a.dims[i] != b.dims[i]) {
      return false;
    }
  }
  return true;
}

// Rank, dims, dtype and strides of a tensor argument; `who` is
// "<OP>: in[0]" and the like. need_ptr: false only for ALLOC's out.
void check_descriptor(const TensorViewStruct &t, const std::string &who,
                      bool need_ptr) {
  if (t.ndim < 1 || t.ndim > LITNICELM_MAX_TENSOR_RANK) {
    fail(who + ": rank " + std::to_string(t.ndim) + " (want 1.." +
         std::to_string(LITNICELM_MAX_TENSOR_RANK) + ")");
  }
  if (!known_dtype(t.dtype_id)) {
    fail(who + ": unknown dtype " + std::to_string(t.dtype_id));
  }
  if (t.reserved != 0) {
    fail(who + ": reserved field must be 0");
  }
  uint64_t bytes = dtype_size(static_cast<DType>(t.dtype_id));
  for (uint32_t i = 0; i < t.ndim; ++i) {
    if (t.dims[i] <= 0) {
      fail(who + ": dims must be positive, got " + shape_str(t));
    }
    if (bytes > kMaxBytes / static_cast<uint64_t>(t.dims[i])) {
      fail(who + ": " + shape_str(t) + " is too large");
    }
    bytes *= static_cast<uint64_t>(t.dims[i]);
    if (need_ptr && t.strides_bytes[i] < 0) {
      fail(who + ": negative stride");
    }
  }
  if (need_ptr && t.ptr == nullptr) {
    fail(who + ": null data pointer");
  }
  if (need_ptr && extent_bytes(t) > kMaxBytes) {
    fail(who + ": strides reach past " + std::to_string(kMaxBytes) + " bytes");
  }
}

} // namespace

CoreGateway::CoreGateway(DeviceBackend &backend, std::string backend_name)
    : backend_(backend), ops_(backend), backend_name_(std::move(backend_name)) {
  api_.abi_version = LITNICE_CORE_GATEWAY_ABI_VERSION;
  api_.ctx = this;
  api_.invoke = &CoreGateway::invoke_c;
  api_.supports = &CoreGateway::supports_c;
}

CoreGateway::~CoreGateway() = default;

int CoreGateway::invoke_c(void *ctx, uint32_t op, const TensorViewStruct *in,
                          uint32_t n_in, TensorViewStruct *out, uint32_t n_out,
                          const LitniceGatewayParam *params, uint32_t n_params,
                          char *err, uint32_t err_len) {
  (void)params; // no op of version 1 takes params; validate() refuses any
  if (ctx == nullptr) {
    set_err(err, err_len, "gateway: null ctx");
    return 1;
  }
  try {
    static_cast<CoreGateway *>(ctx)->invoke(op, in, n_in, out, n_out, n_params);
    return 0;
  } catch (const std::exception &e) {
    set_err(err, err_len, e.what());
  } catch (...) {
    set_err(err, err_len, "gateway: " + op_name(op) + ": unknown error");
  }
  return 1;
}

int CoreGateway::supports_c(void *ctx, uint32_t op, uint32_t in_dtype,
                            uint32_t out_dtype, char *err, uint32_t err_len) {
  if (ctx == nullptr) {
    set_err(err, err_len, "gateway: null ctx");
    return 0;
  }
  const std::string why =
      static_cast<const CoreGateway *>(ctx)->unsupported(op, in_dtype, out_dtype);
  if (!why.empty()) {
    set_err(err, err_len, why);
    return 0;
  }
  return 1;
}

std::string CoreGateway::unsupported(uint32_t op, uint32_t in_dtype,
                                     uint32_t out_dtype) const {
  if (!known_op(op)) {
    return "gateway: unknown op " + std::to_string(op) + " (known: 1.." +
           std::to_string(kOpCount - 1) + ")";
  }
  const std::string head = "gateway: " + op_name(op) + " " + dtype_str(in_dtype) +
                           "->" + dtype_str(out_dtype) + ": ";
  if (!known_dtype(in_dtype) || !known_dtype(out_dtype)) {
    return head + "unknown dtype";
  }
  if (op == LITNICE_OP_CAST) {
    const bool to_bf16 = in_dtype == static_cast<uint32_t>(DType::F32) &&
                         out_dtype == static_cast<uint32_t>(DType::BF16);
    const bool to_f32 = in_dtype == static_cast<uint32_t>(DType::BF16) &&
                        out_dtype == static_cast<uint32_t>(DType::F32);
    return to_bf16 || to_f32 ? "" : head + "CAST converts f32<->bf16 only";
  }
  return in_dtype == out_dtype ? "" : head + op_name(op) + " keeps the dtype";
}

void CoreGateway::invoke(uint32_t op, const TensorViewStruct *in, uint32_t n_in,
                         TensorViewStruct *out, uint32_t n_out, uint32_t n_params) {
  validate(op, in, n_in, out, n_out, n_params);
  try {
    dispatch(op, in, out);
  } catch (const std::exception &e) {
    const uint32_t in_dtype = n_in > 0 ? in[0].dtype_id : out[0].dtype_id;
    const uint32_t out_dtype = n_out > 0 ? out[0].dtype_id : in_dtype;
    fail("gateway: " + op_name(op) + " " + dtype_str(in_dtype) + "->" +
         dtype_str(out_dtype) + " failed on backend " + backend_name_ + ": " +
         e.what());
  }
}

void CoreGateway::validate(uint32_t op, const TensorViewStruct *in, uint32_t n_in,
                           TensorViewStruct *out, uint32_t n_out,
                           uint32_t n_params) const {
  if (!known_op(op)) {
    fail(unsupported(op, 0, 0));
  }
  const OpSpec &spec = kOps[op];
  const std::string name = spec.name;
  if (n_in != spec.n_in || n_out != spec.n_out) {
    fail("gateway: " + name + ": takes " + std::to_string(spec.n_in) + " in and " +
         std::to_string(spec.n_out) + " out tensors, got " + std::to_string(n_in) +
         " and " + std::to_string(n_out));
  }
  if (n_params != 0) {
    fail("gateway: " + name + ": takes no params, got " + std::to_string(n_params));
  }
  if ((n_in > 0 && in == nullptr) || (n_out > 0 && out == nullptr)) {
    fail("gateway: " + name + ": null tensor array");
  }
  const std::string who_in = "gateway: " + name + ": in[0]";
  const std::string who_out = "gateway: " + name + ": out[0]";
  const uint32_t device = static_cast<uint32_t>(backend_.device());
  auto on_backend = [&](const TensorViewStruct &t, const std::string &who) {
    if (t.device_id != device) {
      fail(who + ": on " +
           std::string(device_name(static_cast<Device>(t.device_id))) +
           ", backend " + backend_name_ + " is on " +
           device_name(backend_.device()));
    }
  };

  switch (op) {
  case LITNICE_OP_ALLOC:
    if (out[0].ptr != nullptr) {
      fail(who_out + ": ptr must be NULL (ALLOC sets it)");
    }
    check_descriptor(out[0], who_out, false);
    return;
  case LITNICE_OP_FREE:
    if (allocations_.count(reinterpret_cast<uintptr_t>(in[0].ptr)) == 0) {
      fail(who_in + ": not a live allocation of this gateway");
    }
    return;
  default:
    break;
  }

  // COPY, CAST, TO_HOST: in[0] on the backend, out[0] of the same shape.
  check_descriptor(in[0], who_in, true);
  check_descriptor(out[0], who_out, true);
  on_backend(in[0], who_in);
  if (!same_shape(in[0], out[0])) {
    fail("gateway: " + name + ": shapes differ: in " + shape_str(in[0]) + ", out " +
         shape_str(out[0]));
  }
  const std::string why = unsupported(op, in[0].dtype_id, out[0].dtype_id);
  if (!why.empty()) {
    fail(why);
  }
  if (op == LITNICE_OP_TO_HOST) {
    if (out[0].device_id != static_cast<uint32_t>(Device::CPU)) {
      fail(who_out + ": must be on cpu");
    }
    if (!is_contiguous(in[0]) || !is_contiguous(out[0])) {
      fail("gateway: TO_HOST: in[0] and out[0] must be contiguous");
    }
    return;
  }
  on_backend(out[0], who_out);
  require_owned(out[0], who_out);
}

void CoreGateway::require_owned(const TensorViewStruct &t, const std::string &who) const {
  const auto start = reinterpret_cast<uintptr_t>(t.ptr);
  auto it = allocations_.upper_bound(start);
  if (it != allocations_.begin()) {
    --it;
    const uint64_t size = it->second->size_bytes();
    if (start >= it->first && start - it->first <= size &&
        extent_bytes(t) <= size - (start - it->first)) {
      return;
    }
  }
  fail(who + ": not inside memory from ALLOC (a plugin writes only its own tensors)");
}

void CoreGateway::dispatch(uint32_t op, const TensorViewStruct *in,
                           TensorViewStruct *out) {
  switch (op) {
  case LITNICE_OP_ALLOC: {
    TensorViewStruct &t = out[0];
    const uint64_t bytes = element_count(t) * dtype_size(static_cast<DType>(t.dtype_id));
    auto arena = std::make_unique<Arena>(backend_, backend_.device(), bytes, kAlignment);
    t.ptr = arena->ptr();
    t.device_id = static_cast<uint32_t>(backend_.device());
    set_contiguous_strides(t);
    allocations_.emplace(reinterpret_cast<uintptr_t>(t.ptr), std::move(arena));
    return;
  }
  case LITNICE_OP_FREE:
    allocations_.erase(reinterpret_cast<uintptr_t>(in[0].ptr));
    return;
  case LITNICE_OP_COPY:
    ops_.copy(as_tensor_view(in[0], "gateway COPY"), static_cast<TensorView &>(out[0]));
    return;
  case LITNICE_OP_CAST:
    ops_.cast(as_tensor_view(in[0], "gateway CAST"), static_cast<TensorView &>(out[0]));
    return;
  case LITNICE_OP_TO_HOST:
    backend_.copy_device2host(out[0].ptr, in[0].ptr,
                              element_count(in[0]) *
                                  dtype_size(static_cast<DType>(in[0].dtype_id)));
    return;
  default:
    fail(unsupported(op, 0, 0));
  }
}
