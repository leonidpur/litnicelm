// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// One identifier per process, "YYYYMMDD-HHMMSS-<4 hex>" (local start time
// plus a random suffix for processes started in the same second). The log
// file name and the experiment-tracking run ids start with it, so a log file,
// its runs/<run_id>/ directories and its journal entries match by prefix.
// A single instance in liblitnicelm_utils.so serves the program and plugins.

#include <string>

class ProcessRunId {
public:
  static const std::string &get();
};
