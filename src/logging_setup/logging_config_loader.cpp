// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "logging_config_loader.hpp"

#include "yaml_parser.hpp"

#include <litnicelm_utils/parse_utils.hpp>
#include <litnicelm_utils/path_expander.hpp>
#include <litnicelm_utils/string_utils.hpp>

#include <cstdlib>
#include <filesystem>
#include <map>
#include <sstream>
#include <stdexcept>

namespace {

const char *const kWhat = "logging configuration";

EventType parse_type(const std::string &name, const std::string &where) {
  static const std::map<std::string, EventType> types = {
      {"info", EventType::Info},       {"warning", EventType::Warning},
      {"error", EventType::Error},     {"probe", EventType::Probe},
      {"history", EventType::History},
  };
  const auto it = types.find(name);
  if (it == types.end()) {
    throw std::runtime_error(std::string(kWhat) + ": " + where + ": unknown event type '" +
                             name + "' (info, warning, error, probe, history)");
  }
  return it->second;
}

// "[info, error]" or "info, error"; an empty list is allowed.
std::vector<EventType> parse_types(const std::string &value, const std::string &where) {
  std::string body = string_utils::trim_copy(value);
  if (body.size() >= 2 && body.front() == '[' && body.back() == ']') {
    body = body.substr(1, body.size() - 2);
  }
  std::vector<EventType> out;
  std::stringstream ss(body);
  std::string item;
  while (std::getline(ss, item, ',')) {
    item = string_utils::unquote_copy(string_utils::trim_copy(item));
    if (!item.empty()) {
      out.push_back(parse_type(item, where));
    }
  }
  return out;
}

LogDestinationsConfig::Colors parse_colors(const std::string &value, const std::string &where) {
  if (value == "auto") {
    return LogDestinationsConfig::Colors::Auto;
  }
  if (value == "always") {
    return LogDestinationsConfig::Colors::Always;
  }
  if (value == "never") {
    return LogDestinationsConfig::Colors::Never;
  }
  throw std::runtime_error(std::string(kWhat) + ": " + where + ": colors must be auto, " +
                           "always or never, got '" + value + "'");
}

} // namespace

std::string LoggingConfigLoader::locate(const std::string &cli_path) {
  if (!cli_path.empty()) {
    return cli_path;
  }
  const char *env = std::getenv(kVariable);
  if (env != nullptr && *env != '\0') {
    return env;
  }
  if (std::filesystem::exists(kDefaultPath)) {
    return kDefaultPath;
  }
  throw std::runtime_error(
      "logging configuration is required: --log-config <file>, LITNICELM_LOG_CONFIG, "
      "or conf/logging.yaml in the current directory (see docs/FOLDERS.md)");
}

LogDestinationsConfig LoggingConfigLoader::read(const std::string &path) {
  if (!std::filesystem::exists(path)) {
    throw std::runtime_error(std::string(kWhat) + ": file not found: " + path);
  }
  LogDestinationsConfig cfg;
  cfg.source_path = path;
  bool has_version = false, has_console_enabled = false, has_console_types = false;
  bool has_file_enabled = false, has_file_dir = false, has_file_types = false;
  for (const YamlEntry &e : parse_yaml_file_flat(path)) {
    const std::string where = path + ":" + std::to_string(e.lineno) + ": " + e.key;
    if (e.key == "logging_conf.version") {
      if (e.value != "1") {
        throw std::runtime_error(std::string(kWhat) + ": " + where +
                                 ": unsupported version '" + e.value + "' (1)");
      }
      has_version = true;
    } else if (e.key == "console.enabled") {
      cfg.console.enabled = parse_utils::parse_bool_or_throw(e.value, where);
      has_console_enabled = true;
    } else if (e.key == "console.types") {
      cfg.console.types = parse_types(e.value, where);
      has_console_types = true;
    } else if (e.key == "console.colors") {
      cfg.console.colors = parse_colors(e.value, where);
    } else if (e.key == "file.enabled") {
      cfg.file.enabled = parse_utils::parse_bool_or_throw(e.value, where);
      has_file_enabled = true;
    } else if (e.key == "file.dir") {
      try {
        cfg.file.dir = PathExpander::from_environment().expand(e.value);
      } catch (const std::exception &ex) {
        throw std::runtime_error(std::string(kWhat) + ": " + where + ": " + ex.what());
      }
      has_file_dir = true;
    } else if (e.key == "file.types") {
      cfg.file.types = parse_types(e.value, where);
      has_file_types = true;
    } else {
      throw std::runtime_error(std::string(kWhat) + ": " + where + ": unknown key");
    }
  }
  const auto require = [&](bool present, const char *key) {
    if (!present) {
      throw std::runtime_error(std::string(kWhat) + ": " + path +
                               ": required key missing: " + key);
    }
  };
  require(has_version, "logging_conf.version");
  require(has_console_enabled, "console.enabled");
  require(has_console_types, "console.types");
  require(has_file_enabled, "file.enabled");
  if (cfg.file.enabled) {
    require(has_file_dir, "file.dir");
    require(has_file_types, "file.types");
    if (cfg.file.dir.empty()) {
      throw std::runtime_error(std::string(kWhat) + ": " + path + ": file.dir is empty");
    }
  }
  return cfg;
}
