// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "hooked_next_token_logits.hpp"

#include "hook_plugin_host.hpp"

#include <stdexcept>
#include <string>
#include <utility>

HookedNextTokenLogits::HookedNextTokenLogits(HookPluginHost &host,
                                             std::unique_ptr<INextTokenLogits> inner)
    : host_(host), inner_(std::move(inner)), prompt_index_(host.next_prompt_index()) {}

std::vector<float> HookedNextTokenLogits::next_logits(const std::vector<int32_t> &ids) {
  if (pass_ == 0 && ids.size() > host_.trained_context()) {
    throw std::runtime_error(
        "prompt " + std::to_string(prompt_index_) + " has " +
        std::to_string(ids.size()) + " tokens, over the trained context of " +
        std::to_string(host_.trained_context()) + " (refused with --hooks)");
  }
  host_.begin_pass(prompt_index_, pass_, ids);
  std::vector<float> logits = inner_->next_logits(ids);
  host_.end_pass(logits);
  ++pass_;
  return logits;
}
