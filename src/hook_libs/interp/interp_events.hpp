// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// Events logged by the interp hooks plugin (src/hook_libs/interp), through
// plugin_log. Names are "interp.<event>".

#include <litnicelm_utils/log.hpp>

namespace interp_events {

inline constexpr EventDef kCaptureStart{"interp.capture_start", EventType::Info,
                                        "[Capture][Start]"};
inline constexpr EventDef kCaptureEnd{"interp.capture_end", EventType::Info,
                                      "[Capture][End]"};

} // namespace interp_events
