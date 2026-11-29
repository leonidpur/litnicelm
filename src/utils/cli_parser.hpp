// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <types.hpp>

#include <string>

class CliParser final {
public:
  static bool wants_help(int argc, char **argv);
  static std::string usage_text();
  static Command parse(int argc, char **argv);
  // The operation's name as written on the command line ("train", "infer",
  // ...), used to name its log file.
  static std::string target_name(Command::Target target);
};
