// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "shared_op_region.hpp"
#include "named_layout.hpp"

#include <litnicelm_utils/checks.hpp>

void SharedOpRegion::reserve(const std::string &name, uint64_t bytes,
                             DType dtype, uint64_t alignment,
                             uint64_t &cursor) {
  checker().check(CheckKind::Layout, !contains(name), "SharedOpRegion",
                  [&] { return "reserved twice: " + name; });
  cursor = NamedLayout::align_up(cursor, alignment);
  reserved_.push_back(LayoutSlice{name, cursor, bytes, dtype});
  cursor += bytes;
}

bool SharedOpRegion::contains(const std::string &name) const {
  for (const LayoutSlice &slice : reserved_) {
    if (slice.name == name) {
      return true;
    }
  }
  return false;
}

void SharedOpRegion::place(const std::string &name,
                           const std::string &slice_name,
                           std::vector<LayoutSlice> &slices) const {
  const LayoutSlice &shared = find(name);
  slices.push_back(
      LayoutSlice{slice_name, shared.offset, shared.bytes, shared.dtype});
}

const LayoutSlice &SharedOpRegion::find(const std::string &name) const {
  for (const LayoutSlice &slice : reserved_) {
    if (slice.name == name) {
      return slice;
    }
  }
  checker().check(CheckKind::Layout, false, "SharedOpRegion",
                  [&] { return "not reserved: " + name; });
  return reserved_.front();  // unreachable: the check throws
}
