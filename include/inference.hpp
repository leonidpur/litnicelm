// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <config.hpp>

class ProgramTerminal;
struct HookPluginOptions;

// hooks: a forward-hook plugin for the run (docs/HOOKS.md); null: none.
int run_infer_mode(const Config &cfg, ProgramTerminal &terminal,
                   const HookPluginOptions *hooks = nullptr);
int run_inspect_mode(const Config &cfg, ProgramTerminal &terminal);
int run_inferloop_mode(const Config &cfg, ProgramTerminal &terminal);
// Many prompts with one model load: see Command::batch_prompts_file.
int run_infer_batch_mode(const Config &cfg, const std::string &prompts_file,
                         const std::string &out_file, const std::string &stop,
                         const HookPluginOptions *hooks = nullptr);
