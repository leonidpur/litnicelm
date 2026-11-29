// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// Builds the program's logger from a LogDestinationsConfig and installs it for the
// lifetime of this object, then restores the previous logger: console
// destinations as configured, plus the log file
// <file.dir>/<YYYY-MM-DD>/<process run id>_<operation>.log.

#include "log_destinations_config.hpp"

#include <litnicelm_utils/log.hpp>

#include <string>

class LoggingSetup {
public:
  LoggingSetup(const LogDestinationsConfig &config, const std::string &operation);
  ~LoggingSetup();
  LoggingSetup(const LoggingSetup &) = delete;
  LoggingSetup &operator=(const LoggingSetup &) = delete;

  // Empty when the file destination is disabled.
  const std::string &log_file() const { return log_file_; }

private:
  Logger logger_;
  ILogger &previous_;
  std::string log_file_;
};
