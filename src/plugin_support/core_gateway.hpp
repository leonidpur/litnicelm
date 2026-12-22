// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include "litnice_core_gateway.h"
#include "ops.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>

class Arena;
class DeviceBackend;
struct TensorViewStruct;

// The core side of LitniceCoreGatewayV1 (include/litnice_core_gateway.h,
// docs/PLUGINS.md): one per loaded plugin. It checks each call, then maps the
// op onto the backend's own Ops / DeviceBackend call; no fallbacks. It owns
// the plugin's allocations and frees any that are left when it is destroyed.
class CoreGateway {
public:
  // backend_name: how errors name the backend (e.g. its library file).
  CoreGateway(DeviceBackend &backend, std::string backend_name);
  ~CoreGateway();
  CoreGateway(const CoreGateway &) = delete;
  CoreGateway &operator=(const CoreGateway &) = delete;

  // The table to hand a plugin; valid while this object lives.
  const LitniceCoreGatewayV1 *c_api() const { return &api_; }
  size_t live_allocations() const { return allocations_.size(); }

private:
  static int invoke_c(void *ctx, uint32_t op, const TensorViewStruct *in,
                      uint32_t n_in, TensorViewStruct *out, uint32_t n_out,
                      const LitniceGatewayParam *params, uint32_t n_params,
                      char *err, uint32_t err_len);
  static int supports_c(void *ctx, uint32_t op, uint32_t in_dtype,
                        uint32_t out_dtype, char *err, uint32_t err_len);

  // Throws std::runtime_error with the message invoke() returns.
  void invoke(uint32_t op, const TensorViewStruct *in, uint32_t n_in,
              TensorViewStruct *out, uint32_t n_out, uint32_t n_params);
  // Empty when op accepts the dtypes, else why not.
  std::string unsupported(uint32_t op, uint32_t in_dtype, uint32_t out_dtype) const;
  void validate(uint32_t op, const TensorViewStruct *in, uint32_t n_in,
                TensorViewStruct *out, uint32_t n_out, uint32_t n_params) const;
  void dispatch(uint32_t op, const TensorViewStruct *in, TensorViewStruct *out);
  // Throws unless [ptr, ptr + bytes) lies inside one live allocation.
  void require_owned(const TensorViewStruct &t, const std::string &who) const;

  DeviceBackend &backend_;
  Ops ops_;
  std::string backend_name_;
  LitniceCoreGatewayV1 api_{};
  std::map<uintptr_t, std::unique_ptr<Arena>> allocations_; // by base address
};
