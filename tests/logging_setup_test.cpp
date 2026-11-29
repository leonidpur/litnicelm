// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

// Logging configuration and the log file.
//
// FileDestination: creates missing directories, writes
// "<ISO time> <event name> <console text>" without colors, flushes per record.
// LoggingConfigLoader: lookup order --log-config > LITNICELM_LOG_CONFIG >
// ./conf/logging.yaml, none found is an error; ${LITNICELM_WORK_ROOT} in
// file.dir is expanded; unknown keys, unknown types, bad version, bad colors
// and missing required keys are errors.
// LoggingSetup: the log file is <dir>/<YYYY-MM-DD>/<process run id>_<op>.log,
// receives only its configured types, and the previous logger is restored.
// The checked-in conf/logging.yaml loads.
//
// Usage: litnice_logging_setup_test <tmp dir> <repo root>

#include "log_destinations_config.hpp"
#include "logging_config_loader.hpp"
#include "logging_setup.hpp"

#include <litnicelm_utils/log.hpp>
#include <litnicelm_utils/path_expander.hpp>
#include <litnicelm_utils/process_run_id.hpp>

#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

int failures = 0;

void expect(bool ok, const std::string &what) {
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << what << "\n";
  failures += !ok;
}

std::string read_file(const fs::path &path) {
  std::ifstream in(path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string error_of(const std::function<void()> &fn) {
  try {
    fn();
  } catch (const std::exception &e) {
    return e.what();
  }
  return "";
}

bool contains(const std::string &s, const std::string &part) {
  return s.find(part) != std::string::npos;
}

void write(const fs::path &path, const std::string &text) {
  fs::create_directories(path.parent_path());
  std::ofstream(path) << text;
}

std::string config_text(const std::string &file_types = "[info, error]",
                        const std::string &extra = "") {
  return "logging_conf:\n  version: \"1\"\n"
         "console:\n  enabled: false\n  types: [info]\n"
         "file:\n  enabled: true\n  dir: \"${LITNICELM_WORK_ROOT}/logs\"\n"
         "  types: " + file_types + "\n" + extra;
}

constexpr EventDef kInfo{"test.info", EventType::Info, "[Test] info:"};
constexpr EventDef kProbe{"test.probe", EventType::Probe, "[Test] probe:"};
constexpr EventDef kError{"test.error", EventType::Error, "[Test] error:", kAnsiRed};

std::string today() {
  const std::time_t now = std::time(nullptr);
  std::tm local{};
  localtime_r(&now, &local);
  char day[16];
  std::strftime(day, sizeof(day), "%Y-%m-%d", &local);
  return day;
}

void file_destination_tests(const fs::path &tmp) {
  const fs::path path = tmp / "fd" / "a" / "b" / "x.log";
  fs::remove_all(tmp / "fd");
  {
    FileDestination file(path.string());
    LogFields fields;
    fields.u64("step", 7);
    file.write(LogRecord{kError, "boom", LogFields{}});
    file.write(LogRecord{kInfo, {}, fields});
    const std::string text = read_file(path);  // before the file is closed
    expect(fs::exists(path), "FileDestination: missing directories are created");
    expect(contains(text, " test.error [Test] error: boom\n") &&
               contains(text, " test.info [Test] info: step=7\n"),
           "FileDestination: '<time> <event name> <console text>' per record, flushed");
    expect(!contains(text, "\033["), "FileDestination: no ANSI colors");
    expect(text.size() > 20 && text[4] == '-' && text[10] == 'T',
           "FileDestination: lines start with a local ISO time");
  }
  expect(contains(error_of([&] { FileDestination bad("/proc/forbidden/x.log"); }),
                  "log file: cannot"),
         "FileDestination: an unwritable path is an error");
}

void loader_tests(const fs::path &tmp) {
  const fs::path cli = tmp / "cli.yaml";
  const fs::path env = tmp / "env.yaml";
  write(cli, config_text());
  write(env, config_text());
  setenv(LoggingConfigLoader::kVariable, env.c_str(), 1);
  expect(LoggingConfigLoader::locate(cli.string()) == cli.string(),
         "lookup: --log-config wins over LITNICELM_LOG_CONFIG");
  expect(LoggingConfigLoader::locate("") == env.string(),
         "lookup: LITNICELM_LOG_CONFIG wins over ./conf/logging.yaml");
  unsetenv(LoggingConfigLoader::kVariable);

  const fs::path cwd = fs::current_path();
  const fs::path empty_dir = tmp / "empty_cwd";
  const fs::path conf_dir = tmp / "conf_cwd";
  fs::create_directories(empty_dir);
  write(conf_dir / "conf" / "logging.yaml", config_text());
  fs::current_path(conf_dir);
  expect(LoggingConfigLoader::locate("") == "conf/logging.yaml",
         "lookup: ./conf/logging.yaml when nothing else is given");
  fs::current_path(empty_dir);
  expect(contains(error_of([] { LoggingConfigLoader::locate(""); }),
                  "logging configuration is required"),
         "lookup: none found is an error");
  fs::current_path(cwd);

  const LogDestinationsConfig cfg = LoggingConfigLoader::read(cli.string());
  expect(cfg.file.dir == PathExpander::require_root() + "/logs" && !cfg.console.enabled &&
             cfg.file.types.size() == 2,
         "read: values parsed, ${LITNICELM_WORK_ROOT} in file.dir expanded");

  const auto rejected = [&](const std::string &text, const std::string &message,
                            const std::string &what) {
    const fs::path bad = tmp / "bad.yaml";
    write(bad, text);
    expect(contains(error_of([&] { LoggingConfigLoader::read(bad.string()); }), message),
           "read: " + what);
  };
  rejected(config_text("[info]", "file.color: never\n"), "unknown key", "unknown key");
  rejected(config_text("[info, verbose]"), "unknown event type", "unknown event type");
  rejected(config_text("[info]", "console:\n  colors: rainbow\n"), "colors must be",
           "bad colors value");
  rejected("logging_conf:\n  version: \"2\"\n", "unsupported version", "bad version");
  rejected("logging_conf:\n  version: \"1\"\n", "required key missing", "missing keys");
  rejected(config_text("[info]", "  dir: \"${HOME}/x\"\n"), "unknown variable",
           "unknown variable in file.dir");
  expect(contains(error_of([&] { LoggingConfigLoader::read((tmp / "none.yaml").string()); }),
                  "file not found"),
         "read: a missing file is an error");
}

void setup_tests(const fs::path &tmp) {
  const fs::path path = tmp / "setup.yaml";
  write(path, config_text("[info, error]"));
  const LogDestinationsConfig cfg = LoggingConfigLoader::read(path.string());
  ILogger &before = logger();
  std::string file;
  {
    LoggingSetup setup(cfg, "unit");
    file = setup.log_file();
    logger().log(kInfo, "hello");
    logger().log(kProbe, "not in the file");
    logger().log(kError, "bad");
    expect(&logger() != &before, "LoggingSetup: installs its logger");
  }
  expect(&logger() == &before, "LoggingSetup: restores the previous logger");
  const fs::path expected = fs::path(cfg.file.dir) / today() /
                            (ProcessRunId::get() + "_unit.log");
  expect(file == expected.string(),
         "LoggingSetup: file is <dir>/<YYYY-MM-DD>/<process run id>_<operation>.log");
  const std::string text = read_file(file);
  expect(contains(text, "logging_setup.configured") && contains(text, "logging_setup.log_file"),
         "LoggingSetup: records its configuration and file");
  expect(contains(text, "test.info [Test] info: hello") &&
             contains(text, "test.error [Test] error: bad") &&
             !contains(text, "not in the file"),
         "LoggingSetup: the file receives only its configured types");
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "usage: " << argv[0] << " <tmp dir> <repo root>\n";
    return 2;
  }
  const fs::path tmp = fs::absolute(argv[1]);
  fs::create_directories(tmp);
  setenv(PathExpander::kVariable, (tmp / "work_root").c_str(), 1);

  file_destination_tests(tmp);
  loader_tests(tmp);
  setup_tests(tmp);
  const fs::path checked_in = fs::path(argv[2]) / "conf" / "logging.yaml";
  expect(error_of([&] { LoggingConfigLoader::read(checked_in.string()); }).empty(),
         "conf/logging.yaml loads");

  std::cout << (failures == 0 ? "All logging setup tests passed.\n"
                              : "Logging setup tests FAILED.\n");
  return failures == 0 ? 0 : 1;
}
