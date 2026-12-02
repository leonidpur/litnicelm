// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <litnicelm_utils/layout_slice.hpp>
#include "tensor.hpp"

#include <cstdint>
#include <string>
#include <vector>

// One region of a temp layout that all layers share, for buffers that live
// only within one forward or backward call (SliceLifetime::Op). Layers run
// one at a time, so each buffer needs one copy, not one per layer.
//
// reserve() gives each buffer its own aligned offset in the region, because
// several are live at once within a layer. place() then appends a
// per-layer name (e.g. "layer3.dln2") pointing at that shared offset, so
// stores and nodes that find slices by name are unaffected.
class SharedOpRegion {
public:
  // Reserves `name` (layer-independent, e.g. "dln2") at the next aligned
  // offset from `cursor` and advances `cursor` past it. Names are unique.
  void reserve(const std::string &name, uint64_t bytes, DType dtype,
               uint64_t alignment, uint64_t &cursor);

  bool contains(const std::string &name) const;

  // Appends LayoutSlice{slice_name, offset of `name`, bytes, dtype}.
  // Throws (Layout check) when `name` was not reserved.
  void place(const std::string &name, const std::string &slice_name,
             std::vector<LayoutSlice> &slices) const;

private:
  const LayoutSlice &find(const std::string &name) const;

  std::vector<LayoutSlice> reserved_;
};
