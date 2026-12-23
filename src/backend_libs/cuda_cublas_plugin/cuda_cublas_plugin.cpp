// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

// liblitnice_backend_cublas_plugin.so: the CUDA backend as a backend
// library, through the C backend ABI.

#include "cuda_backend.hpp"
#include "../../model/backend/backend_c_adapter.hpp"

namespace {

struct CudaPluginTraits {
  static constexpr const char *kName = "cuda cublas plugin";
  static DeviceBackend *create(uint32_t device) {
    return cuda_cublas_plugin::create_backend(device);
  }
};

} // namespace

extern "C" const LitniceBackendApiV1 *litnice_backend_get_api(void) {
  return backend_c_adapter::api<CudaPluginTraits>();
}
