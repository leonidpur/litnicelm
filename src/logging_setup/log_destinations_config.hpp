// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// Where log events go, read from the logging configuration file
// (conf/logging.yaml; docs/FOLDERS.md). What a run reports and how often stays
// in the run config's logging.* keys.

#include <litnicelm_utils/log.hpp>

#include <string>
#include <vector>

struct LogDestinationsConfig {
  enum class Colors { Auto, Always, Never };

  struct Console {
    bool enabled = true;
    // Info, History and Probe go to stdout; Warning and Error to stderr.
    std::vector<EventType> types;
    Colors colors = Colors::Auto;  // Auto: only when the stream is a terminal
  };

  struct File {
    bool enabled = true;
    // Expanded; the log is <dir>/<YYYY-MM-DD>/<process run id>_<operation>.log
    std::string dir;
    std::vector<EventType> types;
  };

  std::string source_path;  // the file this configuration was read from
  Console console;
  File file;
};
