// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// Finds and reads the logging configuration. Lookup, first hit wins:
// --log-config <file>, the LITNICELM_LOG_CONFIG environment variable,
// ./conf/logging.yaml. None found is an error, like a missing --config.

#include "log_destinations_config.hpp"

#include <string>

class LoggingConfigLoader {
public:
  static constexpr const char *kVariable = "LITNICELM_LOG_CONFIG";
  static constexpr const char *kDefaultPath = "conf/logging.yaml";

  // The configuration file to use; throws when none is found.
  static std::string locate(const std::string &cli_path);
  // Reads and validates one file; ${LITNICELM_WORK_ROOT} in file.dir is
  // expanded.
  static LogDestinationsConfig read(const std::string &path);
  static LogDestinationsConfig load(const std::string &cli_path) {
    return read(locate(cli_path));
  }
};
