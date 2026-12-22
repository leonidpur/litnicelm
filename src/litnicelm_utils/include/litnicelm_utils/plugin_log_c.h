// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

/* Logging for plugins, in plain C: one function that logs through the
 * program's logger. The host process exports it (it lives in
 * liblitnicelm_utils.so, which the litnicelm executable loads), so a plugin
 * calls it without linking anything: the dynamic loader resolves it when the
 * host loads the plugin. It never fails and never throws.
 * C++ plugins built in tree can use plugin_log.h instead. */

#include <stdint.h>

/* Values of `type`; they equal EventType in log.hpp (checked in log.cpp). */
#define LITNICELM_LOG_INFO 0u    /* what the plugin is doing */
#define LITNICELM_LOG_WARNING 1u
#define LITNICELM_LOG_ERROR 2u
#define LITNICELM_LOG_PROBE 3u   /* tensor and memory diagnostics */
#define LITNICELM_LOG_HISTORY 4u /* the run's record: metrics, decisions */

#ifdef __cplusplus
extern "C" {
#endif

/* type: a LITNICELM_LOG_* value (any other value is logged as an error). name: the event's stable machine name,
 * "<plugin>.<event>". prefix and appendix: text, written one after the other.
 * color: an ANSI color code, or NULL for the type's default. All strings are
 * NUL-terminated; NULL counts as "". */
void litnicelm_log(uint8_t type, const char *name, const char *prefix,
                   const char *color, const char *appendix);

#ifdef __cplusplus
}
#endif
