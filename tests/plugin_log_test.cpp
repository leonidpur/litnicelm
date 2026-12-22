// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

// Checks that a plugin's log calls reach the program's installed logger, i.e.
// that host and plugin share one logger instance in liblitnicelm_utils.so,
// and that litnicelm_log() logs a type it does not know as an Error.
//
// Usage: litnicelm_plugin_log_test <fake_log_plugin.so>

#include <litnicelm_utils/log.hpp>
#include <litnicelm_utils/plugin_log_c.h>

#include <dlfcn.h>

#include <iostream>
#include <memory>
#include <sstream>
#include <string>

namespace {

int g_failures = 0;

void check(bool ok, const std::string &what) {
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << what << "\n";
  if (!ok) {
    ++g_failures;
  }
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " <fake_log_plugin.so>\n";
    return 2;
  }
  void *handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    std::cerr << "dlopen failed: " << dlerror() << "\n";
    return 2;
  }
  using EmitFn = void (*)(const char *);
  auto emit = reinterpret_cast<EmitFn>(dlsym(handle, "fake_plugin_emit"));
  check(emit != nullptr, "plugin exports fake_plugin_emit");

  std::ostringstream captured;
  Logger host_logger;
  ILogDestination &out =
      host_logger.add_destination(std::make_unique<StreamDestination>(captured));
  host_logger.route(EventType::Warning, out);
  {
    ScopedLogger installed(host_logger);
    if (emit != nullptr) {
      emit("hello");
    }
  }
  check(captured.str() == "[FakePlugin] says: hello\n",
        "plugin event reaches the host's logger: '" + captured.str() + "'");

  dlclose(handle);

  // litnicelm_log() with a type outside LITNICELM_LOG_*: logged as an Error,
  // never an index past the logger's routes.
  std::ostringstream errors, others;
  Logger typed_logger;
  ILogDestination &err_out =
      typed_logger.add_destination(std::make_unique<StreamDestination>(errors));
  ILogDestination &other_out =
      typed_logger.add_destination(std::make_unique<StreamDestination>(others));
  typed_logger.route(EventType::Error, err_out);
  for (EventType t : {EventType::Info, EventType::Warning, EventType::Probe, EventType::History}) {
    typed_logger.route(t, other_out);
  }
  {
    ScopedLogger installed(typed_logger);
    litnicelm_log(LITNICELM_LOG_HISTORY + 1, "test.count", "[T]", nullptr, "five");
    litnicelm_log(255, "test.max", "[T]", nullptr, "max");
    litnicelm_log(LITNICELM_LOG_ERROR, "test.error", "[T]", nullptr, "error");
    litnicelm_log(LITNICELM_LOG_INFO, "test.info", "[T]", nullptr, "info");
  }
  check(errors.str() == "[T] five\n[T] max\n[T] error\n",
        "unknown types 5 and 255 logged as Error: '" + errors.str() + "'");
  check(others.str() == "[T] info\n", "known types routed as before: '" + others.str() + "'");
  std::cout << (g_failures == 0 ? "All plugin log tests passed.\n"
                                : "Plugin log tests FAILED.\n");
  return g_failures == 0 ? 0 : 1;
}
