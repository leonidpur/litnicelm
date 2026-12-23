// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// The overlays of backend.overlays over a loaded base backend
// (include/backend_plugin_api.h, "Overlays"): loads each library, checks it,
// creates its instance on the base's device, and composes its entries into
// the backend's table under the additive rules. Every refusal names the
// entry or bit and the library. Destroys the overlays, in reverse order, and
// unloads them before the base goes.

#include <backend_plugin_api.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

class BackendOverlays {
public:
  // One slot per table entry after abi_version and struct_size.
  static constexpr size_t kSlots = (sizeof(LitniceBackendApiV1) - 8) / 8;
  static constexpr size_t slot_of(size_t offset) { return (offset - 8) / 8; }
  // Owner 0 is the base; overlay i (in list order) is owner i + 1.
  using Owners = std::array<uint8_t, kSlots>;

  // The base as loaded: its library, its table (the program's zeroed copy,
  // which overlays see), its instance and what it reported.
  struct Base {
    std::string library;
    // The base's own table, as loaded; the overlays see it as
    // LitniceBackendBase.api. Never the composed table: it must outlive the
    // overlays and stay unchanged.
    const LitniceBackendApiV1 *table = nullptr;
    void *instance = nullptr;
    uint32_t device = 0;
    uint32_t capabilities = 0;
    uint32_t fused_ops = 0;
  };

  // Loads, creates and composes the overlays: writes their entries into
  // table (the base's copy) and their owners into owners, and leaves the
  // composed bits in capabilities() and fused_ops(). Throws on any rule.
  BackendOverlays(const std::vector<std::string> &paths, const Base &base,
                  LitniceBackendApiV1 &table, Owners &owners);
  ~BackendOverlays();
  BackendOverlays(const BackendOverlays &) = delete;
  BackendOverlays &operator=(const BackendOverlays &) = delete;

  uint32_t capabilities() const { return capabilities_; }
  uint32_t fused_ops() const { return fused_ops_; }

  // The instance of owner (> 0).
  void *instance(uint8_t owner) const { return overlays_[owner - 1u]->instance; }
  // The message for a failed entry of owner (> 0): "backend <lib> (overlay
  // N): " and the overlay's last_error, or "<entry> failed" without one.
  std::string failure(uint8_t owner, const char *entry) const;

  const std::vector<std::string> &libraries() const { return libraries_; }
  // One line per overlay: "overlay N <lib>: adds <bits> (<entries>)".
  const std::vector<std::string> &composition() const { return composition_; }

private:
  struct Overlay {
    std::string library;
    void *handle = nullptr;
    const LitniceBackendOverlayV1 *exported = nullptr;
    LitniceBackendApiV1 ops{};  // zeroed copy of what the overlay declares
    void *instance = nullptr;
    uint32_t capabilities = 0;
    uint32_t fused_ops = 0;
  };

  void load(const std::string &path);
  void create(Overlay &overlay, size_t index);
  void check_bits(const Overlay &overlay, size_t index) const;
  uint8_t group_owner(size_t entry_index) const;
  void compose(LitniceBackendApiV1 &table, Owners &owners);
  void check_complete(const LitniceBackendApiV1 &table, const Owners &owners) const;
  std::string label(uint8_t owner) const;
  void release() noexcept;

  Base base_;
  LitniceBackendBase base_view_{};
  std::vector<std::unique_ptr<Overlay>> overlays_;
  std::vector<std::string> libraries_;
  std::vector<std::string> composition_;
  uint32_t capabilities_ = 0;
  uint32_t fused_ops_ = 0;
};
