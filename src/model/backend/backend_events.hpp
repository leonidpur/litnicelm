// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// Events logged by the backend component (src/model/backend): device backends
// and the plugin loader.
// Names are "backend.<event>".

#include <litnicelm_utils/log.hpp>

namespace backend_events {

// device_backend.cpp
inline constexpr EventDef kBackendLoaded{
    "backend.backend_loaded",
    EventType::Info,
    "[DeviceBackend] Loaded backend library:",
    kAnsiGreen};

// backend_overlays.cpp
inline constexpr EventDef kBackendOverlayLoaded{
    "backend.overlay_loaded",
    EventType::Info,
    "[DeviceBackend] Loaded backend overlay:",
    kAnsiGreen};
inline constexpr EventDef kBackendComposition{
    "backend.composition",
    EventType::Info,
    "[DeviceBackend] Backend composition:",
    kAnsiGreen};

} // namespace backend_events
