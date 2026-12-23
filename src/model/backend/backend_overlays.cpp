// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "backend_overlays.hpp"

#include "backend_entries.hpp"
#include "backend_events.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace {

using backend_entries::Entry;
using backend_entries::Group;

constexpr uint8_t kNoOwner = 0xFF;

// The bits overlays may add: those selected explicitly (the header's marks).
constexpr uint32_t kOverlayCapabilities =
    LITNICE_BACKEND_CAP_TRAINING | LITNICE_BACKEND_CAP_EXEC_CONTEXT |
    LITNICE_BACKEND_CAP_FILE_TO_DEVICE | LITNICE_BACKEND_CAP_TEST_ENTRY;
constexpr uint32_t kOverlayFusedOps = LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT |
                                      LITNICE_BACKEND_FUSED_LINEAR |
                                      LITNICE_BACKEND_FUSED_LINEAR_GELU |
                                      LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32;
// Bits the program knows; others are ignored, as for a base.
constexpr uint32_t kKnownCapabilities =
    kOverlayCapabilities | LITNICE_BACKEND_CAP_NATIVE_HANDLE;
constexpr uint32_t kKnownFusedOps = LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT |
                                    LITNICE_BACKEND_FUSED_LINEAR |
                                    LITNICE_BACKEND_FUSED_LINEAR_GELU |
                                    LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32;

const char *capability_name(uint32_t bit) {
  switch (bit) {
  case LITNICE_BACKEND_CAP_TRAINING: return "LITNICE_BACKEND_CAP_TRAINING";
  case LITNICE_BACKEND_CAP_EXEC_CONTEXT: return "LITNICE_BACKEND_CAP_EXEC_CONTEXT";
  case LITNICE_BACKEND_CAP_FILE_TO_DEVICE: return "LITNICE_BACKEND_CAP_FILE_TO_DEVICE";
  case LITNICE_BACKEND_CAP_NATIVE_HANDLE: return "LITNICE_BACKEND_CAP_NATIVE_HANDLE";
  case LITNICE_BACKEND_CAP_TEST_ENTRY: return "LITNICE_BACKEND_CAP_TEST_ENTRY";
  default: return "an unknown capability";
  }
}

const char *fused_name(uint32_t bit) {
  switch (bit) {
  case LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT:
    return "LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT";
  case LITNICE_BACKEND_FUSED_LINEAR: return "LITNICE_BACKEND_FUSED_LINEAR";
  case LITNICE_BACKEND_FUSED_LINEAR_GELU: return "LITNICE_BACKEND_FUSED_LINEAR_GELU";
  case LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32:
    return "LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_F32";
  default: return "an unknown fused op";
  }
}

// The bit that enables e's group: {is a fused_ops bit, the bit}; {false, 0}
// for the core.
struct GroupBit {
  bool fused;
  uint32_t bit;
};
GroupBit group_bit(const Entry &e) {
  switch (e.group) {
  case Group::Core: return {false, 0u};
  case Group::Training: return {false, LITNICE_BACKEND_CAP_TRAINING};
  case Group::ExecContext: return {false, LITNICE_BACKEND_CAP_EXEC_CONTEXT};
  case Group::FileToDevice: return {false, LITNICE_BACKEND_CAP_FILE_TO_DEVICE};
  case Group::NativeHandle: return {false, LITNICE_BACKEND_CAP_NATIVE_HANDLE};
  case Group::TestEntry: return {false, LITNICE_BACKEND_CAP_TEST_ENTRY};
  case Group::Fused: return {true, e.bit};
  }
  return {false, 0u};
}
const char *group_bit_name(const Entry &e) {
  const GroupBit g = group_bit(e);
  return g.fused ? fused_name(g.bit) : capability_name(g.bit);
}

// Entries in an overlay's ops that are about the overlay itself.
bool is_own_query(const Entry &e) {
  return std::strcmp(e.name, "last_error") == 0 ||
         std::strcmp(e.name, "capabilities") == 0 ||
         std::strcmp(e.name, "fused_ops") == 0 || std::strcmp(e.name, "device") == 0;
}
bool must_be_null_in_ops(const Entry &e) {
  return std::strcmp(e.name, "create") == 0 || std::strcmp(e.name, "destroy") == 0 ||
         std::strcmp(e.name, "precision_variants") == 0;
}

const char *device_name(uint32_t device) {
  return device == LITNICE_DEVICE_GPU ? "gpu" : "cpu";
}

std::string bit_list(uint32_t capabilities, uint32_t fused_ops) {
  std::string out;
  for (uint32_t bit = 1u; bit != 0u; bit <<= 1) {
    if ((capabilities & bit) != 0u) out += std::string(out.empty() ? "" : ", ") + capability_name(bit);
  }
  for (uint32_t bit = 1u; bit != 0u; bit <<= 1) {
    if ((fused_ops & bit) != 0u) out += std::string(out.empty() ? "" : ", ") + fused_name(bit);
  }
  return out.empty() ? "no bits" : out;
}

} // namespace

BackendOverlays::BackendOverlays(const std::vector<std::string> &paths,
                                 const Base &base, LitniceBackendApiV1 &table,
                                 Owners &owners)
    : base_(base) {
  base_view_.struct_size = sizeof(LitniceBackendBase);
  base_view_.device = base.device;
  base_view_.api = base.table;
  base_view_.instance = base.instance;
  capabilities_ = base.capabilities;
  fused_ops_ = base.fused_ops;
  try {
    for (const std::string &path : paths) load(path);
    for (size_t i = 0; i < overlays_.size(); ++i) {
      create(*overlays_[i], i);
      check_bits(*overlays_[i], i);
      capabilities_ |= overlays_[i]->capabilities;
      fused_ops_ |= overlays_[i]->fused_ops;
    }
    compose(table, owners);
    check_complete(table, owners);
  } catch (...) {
    release();
    throw;
  }
}

BackendOverlays::~BackendOverlays() { release(); }

void BackendOverlays::release() noexcept {
  for (auto it = overlays_.rbegin(); it != overlays_.rend(); ++it) {
    Overlay &o = **it;
    if (o.instance != nullptr) o.exported->destroy(o.instance);
    o.instance = nullptr;
  }
  for (auto it = overlays_.rbegin(); it != overlays_.rend(); ++it) {
    if ((*it)->handle != nullptr) dlclose((*it)->handle);
    (*it)->handle = nullptr;
  }
  overlays_.clear();
}

void BackendOverlays::load(const std::string &path) {
  auto overlay = std::make_unique<Overlay>();
  Overlay &o = *overlay;
  o.library = path;
  const std::string who = "DynamicLibraryBackend: overlay " + path;
  o.handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (o.handle == nullptr) {
    const char *err = dlerror();
    throw std::runtime_error("DynamicLibraryBackend: failed to load overlay " + path +
                             ": " + (err != nullptr ? err : "unknown error"));
  }
  overlays_.push_back(std::move(overlay));
  logger().log(backend_events::kBackendOverlayLoaded, path);
  auto *get = reinterpret_cast<LitniceBackendOverlayGetApiFn>(
      dlsym(o.handle, "litnice_backend_overlay_get_api"));
  if (get == nullptr) {
    if (dlsym(o.handle, "litnice_backend_get_api") != nullptr) {
      throw std::runtime_error(who + " exports litnice_backend_get_api: it is a backend, "
                                     "not an overlay (name it in backend.library)");
    }
    throw std::runtime_error(who + " does not export litnice_backend_overlay_get_api");
  }
  o.exported = get();
  if (o.exported == nullptr) {
    throw std::runtime_error(who + ": litnice_backend_overlay_get_api returned NULL");
  }
  if (o.exported->abi_version != LITNICE_BACKEND_ABI_VERSION) {
    throw std::runtime_error(who + " has ABI version " +
                             std::to_string(o.exported->abi_version) +
                             "; this program supports version " +
                             std::to_string(LITNICE_BACKEND_ABI_VERSION) +
                             " (rebuild the overlay against this program's plugin SDK)");
  }
  if (o.exported->struct_size < LITNICE_BACKEND_OVERLAY_V1_MIN_SIZE) {
    throw std::runtime_error(who + " has struct_size " +
                             std::to_string(o.exported->struct_size) +
                             ", smaller than LITNICE_BACKEND_OVERLAY_V1_MIN_SIZE (" +
                             std::to_string(LITNICE_BACKEND_OVERLAY_V1_MIN_SIZE) + " bytes)");
  }
  if (o.exported->create == nullptr || o.exported->destroy == nullptr) {
    throw std::runtime_error(who + ": create and destroy must be set");
  }
  if (o.exported->ops == nullptr) {
    throw std::runtime_error(who + ": ops is NULL");
  }
  if (o.exported->ops_struct_size < LITNICE_BACKEND_API_V1_MIN_SIZE) {
    throw std::runtime_error(who + " has ops_struct_size " +
                             std::to_string(o.exported->ops_struct_size) +
                             ", smaller than LITNICE_BACKEND_API_V1_MIN_SIZE (" +
                             std::to_string(LITNICE_BACKEND_API_V1_MIN_SIZE) + " bytes)");
  }
  std::memset(&o.ops, 0, sizeof(o.ops));
  std::memcpy(&o.ops, o.exported->ops,
              std::min<size_t>(o.exported->ops_struct_size, sizeof(o.ops)));
  for (const Entry &e : backend_entries::all()) {
    if (must_be_null_in_ops(e) && backend_entries::is_set(o.ops, e)) {
      throw std::runtime_error(
          who + ": entry " + e.name + " must be NULL in ops" +
          (std::strcmp(e.name, "precision_variants") == 0
               ? " (overlays add no precision variants)"
               : " (the overlay's create and destroy are in LitniceBackendOverlayV1)"));
    }
  }
  if (o.ops.last_error == nullptr) {
    throw std::runtime_error(who + ": entry last_error is NULL, but every overlay requires it");
  }
}

void BackendOverlays::create(Overlay &o, size_t index) {
  const std::string who = label(static_cast<uint8_t>(index + 1));
  char err[512] = {0};
  o.instance = o.exported->create(base_.device, &base_view_, err, sizeof(err));
  if (o.instance == nullptr) {
    throw std::runtime_error(who + ": create on " + device_name(base_.device) +
                             " failed" + (err[0] != '\0' ? std::string(": ") + err : ""));
  }
  const auto query = [&](int rc, const char *entry) {
    if (rc != 0) throw std::runtime_error(failure(static_cast<uint8_t>(index + 1), entry));
  };
  if (o.ops.device != nullptr) {
    uint32_t device = 0;
    query(o.ops.device(o.instance, &device), "device");
    if (device != base_.device) {
      throw std::runtime_error(who + " reports device " + device_name(device) +
                               ", but the base " + base_.library + " runs on " +
                               device_name(base_.device));
    }
  }
  if (o.ops.capabilities != nullptr) {
    query(o.ops.capabilities(o.instance, &o.capabilities), "capabilities");
  }
  if (o.ops.fused_ops != nullptr) query(o.ops.fused_ops(o.instance, &o.fused_ops), "fused_ops");
  o.capabilities &= kKnownCapabilities;
  o.fused_ops &= kKnownFusedOps;
}

void BackendOverlays::check_bits(const Overlay &o, size_t index) const {
  const std::string who = "DynamicLibraryBackend: overlay " + o.library;
  const auto check_one = [&](bool fused, uint32_t bit) {
    const char *name = fused ? fused_name(bit) : capability_name(bit);
    const uint32_t allowed = fused ? kOverlayFusedOps : kOverlayCapabilities;
    if ((allowed & bit) == 0u) {
      throw std::runtime_error(who + ": bit " + name + " is base only; overlays may not set it");
    }
    if (((fused ? base_.fused_ops : base_.capabilities) & bit) != 0u) {
      throw std::runtime_error(who + ": bit " + name + " is set by the base " +
                               base_.library +
                               "; overlays may only add bits the base does not set");
    }
    for (size_t j = 0; j < index; ++j) {
      if (((fused ? overlays_[j]->fused_ops : overlays_[j]->capabilities) & bit) != 0u) {
        throw std::runtime_error(who + ": bit " + name + " is set by overlay " +
                                 std::to_string(j + 1) + " " + overlays_[j]->library +
                                 " too; two overlays may not provide the same bit");
      }
    }
  };
  for (uint32_t bit = 1u; bit != 0u; bit <<= 1) {
    if ((o.capabilities & bit) != 0u) check_one(false, bit);
    if ((o.fused_ops & bit) != 0u) check_one(true, bit);
  }
}

// Who provides entry i's group: 0 the base, k overlay k, kNoOwner nobody.
uint8_t BackendOverlays::group_owner(size_t entry_index) const {
  const Entry &e = backend_entries::all()[entry_index];
  const GroupBit g = group_bit(e);
  if (g.bit == 0u) return 0;  // the core: always the base's
  if (!g.fused && g.bit == LITNICE_BACKEND_CAP_NATIVE_HANDLE) return 0;
  if (((g.fused ? base_.fused_ops : base_.capabilities) & g.bit) != 0u) return 0;
  for (size_t j = 0; j < overlays_.size(); ++j) {
    if (((g.fused ? overlays_[j]->fused_ops : overlays_[j]->capabilities) & g.bit) != 0u) {
      return static_cast<uint8_t>(j + 1);
    }
  }
  return kNoOwner;
}

void BackendOverlays::compose(LitniceBackendApiV1 &table, Owners &owners) {
  const std::vector<Entry> &entries = backend_entries::all();
  for (size_t i = 0; i < overlays_.size(); ++i) {
    const Overlay &o = *overlays_[i];
    const std::string who = "DynamicLibraryBackend: overlay " + o.library;
    std::string added;
    for (size_t k = 0; k < entries.size(); ++k) {
      const Entry &e = entries[k];
      if (is_own_query(e) || must_be_null_in_ops(e) || !backend_entries::is_set(o.ops, e)) {
        continue;
      }
      const uint8_t owner = group_owner(k);
      if (owner == 0) {
        throw std::runtime_error(who + ": entry " + e.name + " is provided by the base " +
                                 base_.library +
                                 "; overlays may only add entries the base does not provide");
      }
      if (owner == kNoOwner) {
        throw std::runtime_error(who + ": entry " + e.name +
                                 " is set, but the overlay does not set its group's bit " +
                                 group_bit_name(e));
      }
      if (owner != i + 1) {
        throw std::runtime_error(who + ": entry " + e.name + " belongs to " +
                                 group_bit_name(e) + ", which overlay " +
                                 std::to_string(owner) + " " +
                                 overlays_[owner - 1u]->library + " provides");
      }
    }
    // Every entry of the overlay's groups is its own, set or NULL: base
    // entries of groups the base does not enable are never used.
    for (size_t k = 0; k < entries.size(); ++k) {
      const Entry &e = entries[k];
      if (group_owner(k) != i + 1) continue;
      std::memcpy(reinterpret_cast<char *>(&table) + e.offset,
                  reinterpret_cast<const char *>(&o.ops) + e.offset, sizeof(void (*)()));
      owners[slot_of(e.offset)] = static_cast<uint8_t>(i + 1);
      if (backend_entries::is_set(o.ops, e)) added += std::string(added.empty() ? "" : ", ") + e.name;
    }
    libraries_.push_back(o.library);
    composition_.push_back("overlay " + std::to_string(i + 1) + " " + o.library + ": adds " +
                           bit_list(o.capabilities, o.fused_ops) + " (" +
                           (added.empty() ? "no entries" : added) + ")");
  }
}

void BackendOverlays::check_complete(const LitniceBackendApiV1 &table,
                                     const Owners &owners) const {
  const std::vector<Entry> &entries = backend_entries::all();
  for (size_t k = 0; k < entries.size(); ++k) {
    const Entry &e = entries[k];
    const char *why = backend_entries::required_by(e, capabilities_, fused_ops_);
    if (why == nullptr || backend_entries::is_set(table, e)) continue;
    const uint8_t owner = owners[slot_of(e.offset)];
    if (owner != 0) {
      throw std::runtime_error("DynamicLibraryBackend: overlay " +
                               overlays_[owner - 1u]->library + ": entry " + e.name +
                               " is NULL, but " + why + " requires it");
    }
    // The base passed its own check: what it lacks is required only by a
    // bit an overlay added (training entries of a base group).
    std::string from;
    for (const auto &o : overlays_) {
      if ((o->capabilities & LITNICE_BACKEND_CAP_TRAINING) != 0u) from = o->library;
    }
    throw std::runtime_error("DynamicLibraryBackend: backend " + base_.library +
                             ": entry " + e.name + " is NULL, but " + why +
                             " requires it (LITNICE_BACKEND_CAP_TRAINING from overlay " +
                             from + ")");
  }
}

std::string BackendOverlays::label(uint8_t owner) const {
  return "backend " + overlays_[owner - 1u]->library + " (overlay " +
         std::to_string(owner) + ")";
}

std::string BackendOverlays::failure(uint8_t owner, const char *entry) const {
  const Overlay &o = *overlays_[owner - 1u];
  const char *message = o.ops.last_error(o.instance);
  if (message == nullptr || message[0] == '\0') {
    return label(owner) + ": " + entry + " failed";
  }
  return label(owner) + ": " + message;
}
