// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

// liblitnice_backend_cpu.so: the in-process CPU backend (DefaultCpuBackend)
// as a backend library, through the C backend ABI.

#include "backend_c_adapter.hpp"
#include "device_backend.hpp"

#include <stdexcept>

namespace {

struct CpuPluginTraits {
  static constexpr const char *kName = "backend plugin cpu";
  static DeviceBackend *create(uint32_t device) {
    if (static_cast<Device>(device) != Device::CPU) {
      throw std::runtime_error("backend plugin: CPU plugin only supports cpu device");
    }
    return new DefaultCpuBackend();
  }
};

} // namespace

extern "C" const LitniceBackendApiV1 *litnice_backend_get_api(void) {
  return backend_c_adapter::api<CpuPluginTraits>();
}
