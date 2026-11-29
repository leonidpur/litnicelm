// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// Events logged by the logging set-up (src/logging_setup).
// Names are "logging_setup.<event>".

#include <litnicelm_utils/log.hpp>

namespace logging_setup_events {

inline constexpr EventDef kConfigured{
    "logging_setup.configured", EventType::Info, "[Logging] Configuration:"};
inline constexpr EventDef kLogFile{
    "logging_setup.log_file", EventType::Info, "[Logging] Log file:"};

} // namespace logging_setup_events
