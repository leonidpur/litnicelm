// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// Logging for plugins: one C function that logs through the program's logger
// (a single instance in liblitnicelm_utils.so), so no C++ types cross the
// plugin boundary. It never throws. The function is declared in
// plugin_log_c.h, the pure C form for plugins built outside this tree.

#include "litnicelm_utils/plugin_log_c.h"

#ifdef __cplusplus
#include "litnicelm_utils/log.hpp"

#include <string>

// For C++ plugins: logs one of the plugin's own events.
inline void plugin_log(const EventDef &event, const std::string &appendix) {
  litnicelm_log(static_cast<uint8_t>(event.type), event.name, event.prefix,
                event.color, appendix.c_str());
}
#endif
