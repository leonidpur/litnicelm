// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "logging_setup.hpp"

#include "logging_setup_events.hpp"

#include <litnicelm_utils/process_run_id.hpp>

#include <ctime>
#include <filesystem>
#include <iostream>
#include <memory>

#include <unistd.h>

namespace {

bool use_colors(LogDestinationsConfig::Colors colors, int fd) {
  switch (colors) {
  case LogDestinationsConfig::Colors::Always:
    return true;
  case LogDestinationsConfig::Colors::Never:
    return false;
  case LogDestinationsConfig::Colors::Auto:
  default:
    return isatty(fd) != 0;
  }
}

bool to_stderr(EventType type) {
  return type == EventType::Warning || type == EventType::Error;
}

std::string today() {
  const std::time_t now = std::time(nullptr);
  std::tm local{};
  localtime_r(&now, &local);
  char day[16];
  std::strftime(day, sizeof(day), "%Y-%m-%d", &local);
  return day;
}

} // namespace

LoggingSetup::LoggingSetup(const LogDestinationsConfig &config, const std::string &operation)
    : previous_(::logger()) {
  if (config.console.enabled) {
    ILogDestination &out = logger_.add_destination(std::make_unique<StreamDestination>(
        std::cout, use_colors(config.console.colors, STDOUT_FILENO)));
    ILogDestination &err = logger_.add_destination(std::make_unique<StreamDestination>(
        std::cerr, use_colors(config.console.colors, STDERR_FILENO)));
    for (EventType type : config.console.types) {
      logger_.route(type, to_stderr(type) ? err : out);
    }
  }
  if (config.file.enabled) {
    log_file_ = (std::filesystem::path(config.file.dir) / today() /
                 (ProcessRunId::get() + "_" + operation + ".log"))
                    .string();
    ILogDestination &file =
        logger_.add_destination(std::make_unique<FileDestination>(log_file_));
    for (EventType type : config.file.types) {
      logger_.route(type, file);
    }
  }
  set_logger(logger_);
  logger().log(logging_setup_events::kConfigured, config.source_path);
  if (!log_file_.empty()) {
    logger().log(logging_setup_events::kLogFile, log_file_);
  }
}

LoggingSetup::~LoggingSetup() { set_logger(previous_); }
