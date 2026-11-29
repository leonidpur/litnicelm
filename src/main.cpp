// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include <config.hpp>
#include "cli_parser.hpp"
#include "command_executor.hpp"
#include <litnicelm_utils/log.hpp>
#include <litnicelm_utils/path_expander.hpp>
#include "logging_config_loader.hpp"
#include "logging_setup.hpp"
#include "main_events.hpp"
#include "program_terminal.hpp"
#include <cstdlib>
#include <exception>
#include <memory>
#include <stdexcept>

int main(int argc, char **argv) {
  // Outlives the try block, so a fatal error also reaches the log file.
  std::unique_ptr<LoggingSetup> logging;
  try {
    if (CliParser::wants_help(argc, argv)) {
      ProgramTerminal().usage(CliParser::usage_text());
      return 0;
    }

    // 1. Path from CLI
    const Command cmd = CliParser::parse(argc, argv);
    if (cmd.target == Command::Target::LIST_VARIANTS) {
      return CommandExecutor::run_without_config(cmd);
    }
    if (cmd.config_path.empty()) {
      throw std::runtime_error("--config <config.yaml> is required");
    }
    PathExpander::require_root();

    // Logging from the logging configuration, before the run config is read.
    logging = std::make_unique<LoggingSetup>(LoggingConfigLoader::load(cmd.log_config_path),
                                             CliParser::target_name(cmd.target));
    logger().log(main_events::kCliParsed, cmd.config_path);

    // 2. YAML Parse
    Config cfg = Config::load_from_file(cmd.config_path);
    logger().log(main_events::kConfigLoaded);

    // 3. ENV Overrides (Explicit check)
    if (const char *p = std::getenv("ENV_PREFIX")) {
      logger().log(main_events::kEnvOverridesApplied, p);
      cfg.apply_env_overrides(p);
    } else {
      logger().log(main_events::kEnvOverridesSkipped);
    }

    // 4. CLI Overrides
    logger().log(main_events::kCommandOverridesApplied,
                 cfg.apply_command_overrides(cmd));

    // 5. Basic Integrity only
    cfg.validate_base();

    // Hand over to the executor - expertise starts here
    return CommandExecutor::run(cmd, cfg);
  } catch (const std::exception &e) {
    logger().log(main_events::kFatalError, e.what());
    return 1;
  }
}
