// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

// CoreGateway (include/litnice_core_gateway.h, docs/PLUGINS.md) on one
// backend: every op through the C table, every refusal with its message, a
// backend error surfacing through invoke(), and allocations a plugin left
// freed with the gateway. The backend is wrapped in ObservedBackend with a
// test observer that counts frees and can make the next CAST fail.
//
// Usage: litnice_core_gateway_test <backend plugin .so>

#include "backend/device_backend.hpp"
#include "backend/observed_backend.hpp"
#include "core_gateway.hpp"

#include <config.hpp>
#include <litnicelm_utils/bf16.hpp>
#include <litnicelm_utils/dtype.hpp>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void report(bool ok, const std::string &what, const std::string &detail = "") {
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << what;
  if (!ok && !detail.empty()) {
    std::cout << "\n       got: " << detail;
  }
  std::cout << "\n";
  failures += !ok;
}

class TestObserver final : public IBackendObserver {
public:
  void on_op_begin(OpId op) override {
    if (op == OpId::Free) {
      ++frees;
    }
    if (op == OpId::Cast && fail_next_cast) {
      fail_next_cast = false;
      throw std::runtime_error("injected cast failure");
    }
  }
  void on_op_end(OpId) override {}
  int frees = 0;
  bool fail_next_cast = false;
};

constexpr uint32_t F32 = static_cast<uint32_t>(DType::F32);
constexpr uint32_t I32 = static_cast<uint32_t>(DType::I32);
constexpr uint32_t BF16 = static_cast<uint32_t>(DType::BF16);

struct Result {
  int rc;
  std::string err;
};

Result call(const LitniceCoreGatewayV1 &g, uint32_t op, const TensorViewStruct *in,
            uint32_t n_in, TensorViewStruct *out, uint32_t n_out,
            const LitniceGatewayParam *params = nullptr, uint32_t n_params = 0) {
  char err[512] = {};
  const int rc = g.invoke(g.ctx, op, in, n_in, out, n_out, params, n_params, err,
                          sizeof(err));
  return {rc, err};
}

TensorViewStruct desc(uint32_t dtype, std::vector<int64_t> dims) {
  TensorViewStruct t{};
  t.dtype_id = dtype;
  t.ndim = static_cast<uint32_t>(dims.size());
  for (size_t i = 0; i < dims.size(); ++i) {
    t.dims[i] = dims[i];
  }
  return t;
}

TensorViewStruct alloc(const LitniceCoreGatewayV1 &g, uint32_t dtype,
                       std::vector<int64_t> dims) {
  TensorViewStruct t = desc(dtype, std::move(dims));
  const Result r = call(g, LITNICE_OP_ALLOC, nullptr, 0, &t, 1);
  if (r.rc != 0) {
    throw std::runtime_error("ALLOC failed: " + r.err);
  }
  return t;
}

TensorViewStruct host_view(void *data, const TensorViewStruct &like) {
  TensorViewStruct h = like;
  h.ptr = data;
  h.device_id = static_cast<uint32_t>(Device::CPU);
  return h;
}

std::vector<float> read_f32(const LitniceCoreGatewayV1 &g, const TensorViewStruct &t) {
  size_t n = 1;
  for (uint32_t i = 0; i < t.ndim; ++i) {
    n *= static_cast<size_t>(t.dims[i]);
  }
  std::vector<float> out(n);
  TensorViewStruct h = host_view(out.data(), t);
  const Result r = call(g, LITNICE_OP_TO_HOST, &t, 1, &h, 1);
  if (r.rc != 0) {
    throw std::runtime_error("TO_HOST failed: " + r.err);
  }
  return out;
}

// rc != 0 and err contains want.
void expect_refused(const Result &r, const std::string &want, const std::string &what) {
  report(r.rc != 0 && r.err.find(want) != std::string::npos,
         what + " -> \"" + want + "\"", "rc=" + std::to_string(r.rc) + " " + r.err);
}

void test_supports(const LitniceCoreGatewayV1 &g) {
  auto sup = [&](uint32_t op, uint32_t a, uint32_t b, std::string *why = nullptr) {
    char err[256] = {};
    const int ok = g.supports(g.ctx, op, a, b, err, sizeof(err));
    if (why != nullptr) {
      *why = err;
    }
    return ok;
  };
  report(sup(LITNICE_OP_ALLOC, F32, F32) == 1 && sup(LITNICE_OP_ALLOC, BF16, BF16) == 1 &&
             sup(LITNICE_OP_FREE, I32, I32) == 1 && sup(LITNICE_OP_COPY, BF16, BF16) == 1 &&
             sup(LITNICE_OP_TO_HOST, F32, F32) == 1,
         "supports: ALLOC, FREE, COPY, TO_HOST with one dtype");
  report(sup(LITNICE_OP_CAST, F32, BF16) == 1 && sup(LITNICE_OP_CAST, BF16, F32) == 1,
         "supports: CAST f32->bf16 and bf16->f32");
  std::string why;
  report(sup(LITNICE_OP_CAST, F32, I32, &why) == 0 &&
             why.find("CAST f32->i32") != std::string::npos,
         "supports: CAST f32->i32 refused, named", why);
  report(sup(LITNICE_OP_COPY, F32, BF16, &why) == 0 &&
             why.find("COPY keeps the dtype") != std::string::npos,
         "supports: COPY f32->bf16 refused", why);
  report(sup(99, F32, F32, &why) == 0 && why.find("unknown op 99") != std::string::npos &&
             sup(0, F32, F32) == 0,
         "supports: unknown op ids 0 and 99 give 0", why);
  report(sup(LITNICE_OP_ALLOC, 7, 7, &why) == 0 &&
             why.find("unknown dtype") != std::string::npos,
         "supports: unknown dtype gives 0", why);
}

void test_ops(const LitniceCoreGatewayV1 &g, DeviceBackend &backend,
              const CoreGateway &gateway) {
  TensorViewStruct a = alloc(g, F32, {3, 5});
  const bool strides_ok = a.strides_bytes[1] == 4 && a.strides_bytes[0] == 20 &&
                          a.dims[2] == 0;
  report(a.ptr != nullptr && a.device_id == static_cast<uint32_t>(backend.device()) &&
             strides_ok && gateway.live_allocations() == 1,
         "ALLOC [3, 5] f32: ptr, backend device, contiguous strides, owned");

  std::vector<float> values(15);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = 0.25f * static_cast<float>(i) - 1.5f; // exact in bf16
  }
  backend.copy_host2device(a.ptr, values.data(), values.size() * sizeof(float));
  report(read_f32(g, a) == values, "TO_HOST returns the tensor's values");

  TensorViewStruct b = alloc(g, F32, {3, 5});
  Result r = call(g, LITNICE_OP_COPY, &a, 1, &b, 1);
  report(r.rc == 0 && read_f32(g, b) == values, "COPY f32 into gateway memory", r.err);

  TensorViewStruct h = alloc(g, BF16, {3, 5});
  TensorViewStruct back = alloc(g, F32, {3, 5});
  const Result to_bf16 = call(g, LITNICE_OP_CAST, &a, 1, &h, 1);
  const Result to_f32 = call(g, LITNICE_OP_CAST, &h, 1, &back, 1);
  report(to_bf16.rc == 0 && to_f32.rc == 0 && read_f32(g, back) == values,
         "CAST f32->bf16->f32 through the backend's own cast (exact values)",
         to_bf16.err + to_f32.err);

  // A row view of a larger allocation: COPY one row into another.
  TensorViewStruct row_src = a, row_dst = b;
  row_src.dims[0] = 1;
  row_dst.dims[0] = 1;
  row_dst.ptr = static_cast<uint8_t *>(b.ptr) + 2 * b.strides_bytes[0];
  r = call(g, LITNICE_OP_COPY, &row_src, 1, &row_dst, 1);
  const std::vector<float> got = read_f32(g, b);
  report(r.rc == 0 && std::equal(values.begin(), values.begin() + 5, got.begin() + 10),
         "COPY into a row view inside an allocation", r.err);

  for (TensorViewStruct *t : {&a, &b, &h, &back}) {
    r = call(g, LITNICE_OP_FREE, t, 1, nullptr, 0);
    if (r.rc != 0) {
      report(false, "FREE", r.err);
    }
  }
  report(gateway.live_allocations() == 0, "FREE returns every allocation");
}

void test_refusals(const LitniceCoreGatewayV1 &g, DeviceBackend &backend) {
  TensorViewStruct a = alloc(g, F32, {2, 4});
  TensorViewStruct b = alloc(g, F32, {2, 4});
  TensorViewStruct t{};

  expect_refused(call(g, 99, &a, 1, &b, 1), "unknown op 99", "unknown op");
  expect_refused(call(g, 0, &a, 1, &b, 1), "unknown op 0", "op id 0");
  expect_refused(call(g, LITNICE_OP_COPY, &a, 0, &b, 1),
                 "COPY: takes 1 in and 1 out tensors, got 0 and 1", "wrong n_in");
  expect_refused(call(g, LITNICE_OP_ALLOC, nullptr, 0, nullptr, 0),
                 "ALLOC: takes 0 in and 1 out tensors", "wrong n_out");
  LitniceGatewayParam p{1, LITNICE_PARAM_I64, {}};
  expect_refused(call(g, LITNICE_OP_COPY, &a, 1, &b, 1, &p, 1),
                 "COPY: takes no params, got 1", "params on a v1 op");
  expect_refused(call(g, LITNICE_OP_COPY, nullptr, 1, &b, 1), "COPY: null tensor array",
                 "null in array");
  {
    char err[256] = {};
    const int rc = g.invoke(nullptr, LITNICE_OP_COPY, &a, 1, &b, 1, nullptr, 0, err,
                            sizeof(err));
    report(rc != 0 && std::string(err).find("null ctx") != std::string::npos,
           "null ctx -> \"null ctx\"", err);
  }

  t = desc(F32, {2, 4});
  t.ptr = a.ptr;
  expect_refused(call(g, LITNICE_OP_ALLOC, nullptr, 0, &t, 1), "ptr must be NULL",
                 "ALLOC with ptr set");
  t = desc(F32, {});
  expect_refused(call(g, LITNICE_OP_ALLOC, nullptr, 0, &t, 1), "rank 0", "ALLOC rank 0");
  t = desc(F32, {2, 0});
  expect_refused(call(g, LITNICE_OP_ALLOC, nullptr, 0, &t, 1), "dims must be positive",
                 "ALLOC zero dim");
  t = desc(7, {2, 4});
  expect_refused(call(g, LITNICE_OP_ALLOC, nullptr, 0, &t, 1), "unknown dtype 7",
                 "ALLOC unknown dtype");
  t = desc(F32, {2, 4});
  t.reserved = 1;
  expect_refused(call(g, LITNICE_OP_ALLOC, nullptr, 0, &t, 1), "reserved field must be 0",
                 "ALLOC reserved field set");
  t = desc(F32, {int64_t{1} << 30, int64_t{1} << 30});
  expect_refused(call(g, LITNICE_OP_ALLOC, nullptr, 0, &t, 1), "too large",
                 "ALLOC oversized");

  t = a;
  t.ptr = nullptr;
  expect_refused(call(g, LITNICE_OP_COPY, &t, 1, &b, 1), "in[0]: null data pointer",
                 "COPY null data");
  TensorViewStruct small = alloc(g, F32, {2, 3});
  expect_refused(call(g, LITNICE_OP_COPY, &a, 1, &small, 1),
                 "shapes differ: in [2, 4], out [2, 3]", "COPY shape mismatch");
  TensorViewStruct h = alloc(g, BF16, {2, 4});
  expect_refused(call(g, LITNICE_OP_COPY, &a, 1, &h, 1), "COPY f32->bf16",
                 "COPY dtype mismatch");
  TensorViewStruct i32 = alloc(g, I32, {2, 4});
  expect_refused(call(g, LITNICE_OP_CAST, &a, 1, &i32, 1),
                 "CAST f32->i32: CAST converts f32<->bf16 only", "CAST f32->i32");

  // Writes go only into gateway memory.
  void *foreign = backend.alloc(8 * sizeof(float), 256);
  t = a;
  t.ptr = foreign;
  expect_refused(call(g, LITNICE_OP_COPY, &a, 1, &t, 1), "out[0]: not inside memory from ALLOC",
                 "COPY into memory the gateway does not own");
  expect_refused(call(g, LITNICE_OP_CAST, &h, 1, &t, 1), "out[0]: not inside memory from ALLOC",
                 "CAST into memory the gateway does not own");
  t = b;
  t.ptr = static_cast<uint8_t *>(b.ptr) + 4;
  expect_refused(call(g, LITNICE_OP_COPY, &a, 1, &t, 1), "out[0]: not inside memory from ALLOC",
                 "COPY reaching past the end of an allocation");
  backend.free(foreign);

  const uint32_t other = backend.device() == Device::CPU
                             ? static_cast<uint32_t>(Device::GPU)
                             : static_cast<uint32_t>(Device::CPU);
  t = a;
  t.device_id = other;
  expect_refused(call(g, LITNICE_OP_COPY, &t, 1, &b, 1), "in[0]: on ",
                 "COPY from another device");
  std::vector<float> host(8);
  TensorViewStruct hv = host_view(host.data(), a);
  hv.device_id = static_cast<uint32_t>(Device::GPU);
  expect_refused(call(g, LITNICE_OP_TO_HOST, &a, 1, &hv, 1), "out[0]: must be on cpu",
                 "TO_HOST to a non-CPU destination");
  t = a;
  t.dims[1] = 2;
  t.strides_bytes[1] = 8; // every other element
  hv = host_view(host.data(), desc(F32, {2, 2}));
  hv.strides_bytes[1] = 4;
  hv.strides_bytes[0] = 8;
  expect_refused(call(g, LITNICE_OP_TO_HOST, &t, 1, &hv, 1), "must be contiguous",
                 "TO_HOST from a strided view");

  t = a;
  t.ptr = static_cast<uint8_t *>(a.ptr) + 4;
  expect_refused(call(g, LITNICE_OP_FREE, &t, 1, nullptr, 0),
                 "FREE: in[0]: not a live allocation", "FREE of a pointer ALLOC did not give");
  call(g, LITNICE_OP_FREE, &b, 1, nullptr, 0);
  expect_refused(call(g, LITNICE_OP_FREE, &b, 1, nullptr, 0),
                 "FREE: in[0]: not a live allocation", "double FREE");
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " <backend plugin .so>\n";
    return 2;
  }
  Config cfg{};
  cfg.backend.library = argv[1];
  TestObserver observer;
  ObservedBackend backend(DeviceBackend::create_instance(cfg), {&observer});
  const std::string name = std::filesystem::path(argv[1]).filename().string();
  std::cout << "backend " << name << " (" << device_name(backend.device()) << ")\n";

  try {
    {
      CoreGateway gateway(backend, name);
      const LitniceCoreGatewayV1 &g = *gateway.c_api();
      report(g.abi_version == LITNICE_CORE_GATEWAY_ABI_VERSION && g.ctx != nullptr,
             "C table: version 1, ctx set");
      test_supports(g);
      test_ops(g, backend, gateway);
      test_refusals(g, backend);

      // A backend error comes back through invoke(), naming op, dtypes, backend.
      TensorViewStruct a = alloc(g, F32, {2, 4});
      TensorViewStruct h = alloc(g, BF16, {2, 4});
      observer.fail_next_cast = true;
      const Result r = call(g, LITNICE_OP_CAST, &a, 1, &h, 1);
      const std::string want =
          "gateway: CAST f32->bf16 failed on backend " + name + ": injected cast failure";
      report(r.rc != 0 && r.err == want, "backend error surfaces: \"" + want + "\"",
             r.err);
    }

    // Allocations a plugin left are freed with the gateway.
    const int frees_before = observer.frees;
    {
      CoreGateway gateway(backend, name);
      alloc(*gateway.c_api(), F32, {4});
      alloc(*gateway.c_api(), BF16, {2, 2});
      report(gateway.live_allocations() == 2, "two allocations left unfreed");
    }
    report(observer.frees - frees_before == 2,
           "destroying the gateway frees what the plugin left",
           std::to_string(observer.frees - frees_before) + " frees");
  } catch (const std::exception &e) {
    report(false, "unexpected exception", e.what());
  }

  std::cout << (failures == 0 ? "All core gateway tests passed.\n"
                              : "Core gateway tests FAILED.\n");
  return failures == 0 ? 0 : 1;
}
