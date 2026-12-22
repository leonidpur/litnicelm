// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "litnicelm_utils/log.hpp"
#include "litnicelm_utils/plugin_log.h"

#include <ctime>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <type_traits>

#include <unistd.h>

namespace {

void write_value(std::ostream &out, const LogFields::Value &value) {
  std::visit(
      [&out](const auto &v) {
        if constexpr (std::is_same_v<std::decay_t<decltype(v)>, bool>) {
          out << (v ? "true" : "false");
        } else {
          out << v;
        }
      },
      value);
}

// An event's own color, or the default of its type.
const char *line_color(const EventDef &def) {
  if (def.color != nullptr) {
    return def.color;
  }
  switch (def.type) {
  case EventType::Warning:
    return kAnsiYellow;
  case EventType::Error:
    return kAnsiRed;
  default:
    return nullptr;
  }
}

ILogger *&installed_logger() {
  static Logger console = Logger::console();
  static ILogger *installed = &console;
  return installed;
}

} // namespace

void StreamDestination::write(const LogRecord &record) {
  const char *color = line_color(record.def);
  const bool colored = colors_ && color != nullptr;
  if (colored) {
    out_ << color;
  }
  std::string_view prefix = record.def.prefix;
  out_ << prefix;
  bool separate = !prefix.empty();
  if (!record.appendix.empty()) {
    // An appendix that starts on a new line is a block under the prefix.
    if (separate && record.appendix.front() != '\n') {
      out_ << " ";
    }
    out_ << record.appendix;
  } else {
    for (const auto &field : record.fields.items()) {
      out_ << (separate ? " " : "") << field.key << "=";
      write_value(out_, field.value);
      separate = true;
    }
  }
  if (colored) {
    out_ << kAnsiReset;
  }
  out_ << "\n";
}

FileDestination::FileDestination(const std::string &path)
    : path_(path), text_(file_, /*colors=*/false) {
  const std::filesystem::path parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(parent, ec);
    if (ec) {
      throw std::runtime_error("log file: cannot create " + parent.string() + ": " +
                               ec.message());
    }
  }
  file_.open(path, std::ios::app);
  if (!file_) {
    throw std::runtime_error("log file: cannot open " + path);
  }
}

void FileDestination::write(const LogRecord &record) {
  const std::time_t now = std::time(nullptr);
  std::tm local{};
  localtime_r(&now, &local);
  char stamp[32];
  std::strftime(stamp, sizeof(stamp), "%Y-%m-%dT%H:%M:%S", &local);
  file_ << stamp << " " << record.def.name << " ";
  text_.write(record);
  file_.flush();
}

ILogDestination &
Logger::add_destination(std::unique_ptr<ILogDestination> destination) {
  destinations_.push_back(std::move(destination));
  return *destinations_.back();
}

void Logger::route(EventType type, ILogDestination &destination) {
  routes_[static_cast<std::size_t>(type)].push_back(&destination);
}

void Logger::log(const EventDef &def, std::string_view appendix,
                 const LogFields &fields) {
  const LogRecord record{def, appendix, fields};
  for (ILogDestination *destination :
       routes_[static_cast<std::size_t>(def.type)]) {
    destination->write(record);
  }
}

Logger Logger::console() {
  Logger logger;
  // Colors only on a terminal; files and pipes get plain text.
  ILogDestination &out = logger.add_destination(std::make_unique<StreamDestination>(
      std::cout, /*colors=*/isatty(STDOUT_FILENO) != 0));
  ILogDestination &err = logger.add_destination(std::make_unique<StreamDestination>(
      std::cerr, /*colors=*/isatty(STDERR_FILENO) != 0));
  logger.route(EventType::Info, out);
  logger.route(EventType::History, out);
  logger.route(EventType::Probe, out);
  logger.route(EventType::Warning, err);
  logger.route(EventType::Error, err);
  return logger;
}

ILogger &logger() { return *installed_logger(); }

void set_logger(ILogger &logger) { installed_logger() = &logger; }

ScopedLogger::ScopedLogger(ILogger &logger) : previous_(::logger()) {
  set_logger(logger);
}

ScopedLogger::~ScopedLogger() { set_logger(previous_); }

// The C constants of plugin_log_c.h are the EventType values.
static_assert(LITNICELM_LOG_INFO == static_cast<unsigned>(EventType::Info));
static_assert(LITNICELM_LOG_WARNING == static_cast<unsigned>(EventType::Warning));
static_assert(LITNICELM_LOG_ERROR == static_cast<unsigned>(EventType::Error));
static_assert(LITNICELM_LOG_PROBE == static_cast<unsigned>(EventType::Probe));
static_assert(LITNICELM_LOG_HISTORY == static_cast<unsigned>(EventType::History));
static_assert(static_cast<unsigned>(EventType::Count) == 5u,
              "a new EventType needs a LITNICELM_LOG_* constant in plugin_log_c.h");

extern "C" void litnicelm_log(uint8_t type, const char *name, const char *prefix,
                              const char *color, const char *appendix) {
  try {
    // An unknown type is logged as an Error: it must never index past routes_.
    const EventType event_type = type < static_cast<uint8_t>(EventType::Count)
                                     ? static_cast<EventType>(type)
                                     : EventType::Error;
    const EventDef def{name != nullptr ? name : "", event_type,
                       prefix != nullptr ? prefix : "", color};
    logger().log(def, appendix != nullptr ? appendix : "");
  } catch (...) {
    // Logging must not throw across the plugin boundary.
  }
}
