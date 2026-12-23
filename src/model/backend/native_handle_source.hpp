// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// A backend that hands out its native device handles
// (LITNICE_BACKEND_CAP_NATIVE_HANDLE, include/backend_plugin_api.h), so that
// overlays can launch work on the same device and stream. The C adapter
// (backend_c_adapter.hpp) exports the entry, and sets the bit, for a backend
// that also implements this interface.

#include <cstdint>

class NativeHandleSource {
public:
  virtual ~NativeHandleSource() = default;
  // Writes the handle of kind (LITNICE_NATIVE_HANDLE_*) into out (out_size
  // bytes); false for a kind it does not have or a wrong out_size.
  virtual bool native_handle(uint32_t kind, void *out, uint32_t out_size) const = 0;
};
