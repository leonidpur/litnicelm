// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include "next_token_logits.hpp"

#include <cstdint>
#include <memory>
#include <vector>

class HookPluginHost;

// One prompt's next-token logits with a forward-hook plugin attached
// (docs/HOOKS.md): brackets every forward pass of the wrapped
// INextTokenLogits with the plugin's on_pass_begin (the ids) and on_pass_end
// (the logits). Pass 0 is the full-prompt forward at position 0, as a fresh
// INextTokenLogits always runs it; a prompt longer than the trained context
// is refused there.
class HookedNextTokenLogits final : public INextTokenLogits {
public:
  HookedNextTokenLogits(HookPluginHost &host, std::unique_ptr<INextTokenLogits> inner);

  std::vector<float> next_logits(const std::vector<int32_t> &ids) override;

private:
  HookPluginHost &host_;
  std::unique_ptr<INextTokenLogits> inner_;
  uint32_t prompt_index_;
  uint32_t pass_ = 0;
};
