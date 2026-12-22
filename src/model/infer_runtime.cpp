// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "infer_runtime.hpp"

#include "checkpoint.hpp"
#include "dataset.hpp"
#include "hook_plugin_host.hpp"
#include "hooked_next_token_logits.hpp"
#include "runtime_config.hpp"
#include <tokenizer_factory.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void validate_vocab_contract_or_throw(const Config &cfg,
                                      const Tokenizer &tokenizer) {
  const uint32_t tok_vocab = static_cast<uint32_t>(tokenizer.vocab_size());
  const DatasetHeader header =
      TextDataset::read_header_or_throw(cfg.tokenization.output_binary);
  const uint32_t ds_vocab = header.vocab_size;
  if (tok_vocab != ds_vocab) {
    throw std::runtime_error("Mismatched Vocab: tokenizer(" +
                             std::to_string(tok_vocab) + ") != dataset header(" +
                             std::to_string(ds_vocab) + ")");
  }
}
} // namespace

InferRuntime::InferRuntime(const Config &base_cfg,
                           const HookPluginOptions *hook_options)
    : cfg(base_cfg),
      backend(DeviceBackend::create_instance(cfg)),
      precision(PrecisionPolicy::create(cfg, backend->precision_variants())),
      tokenizer(TokenizerFactory::create(cfg)),
      algo(ModelAlgoConfig::from_config(cfg), ModelRole::Inference),
      ops(*backend) {
  cfg = with_tokenizer_vocab_size(cfg, *tokenizer);
  validate_vocab_contract_or_throw(cfg, *tokenizer);
  memory_manager = std::make_unique<InferenceMemoryManager>(cfg, algo,
                                                            *backend, precision);
  model = std::make_unique<Transformer>(cfg, algo,
                                        memory_manager->tensor_store(),
                                        nullptr, ops);
  // Inference has no other observer: the host is attached directly. A
  // second inference observer would need a fan-out, not a replacement.
  if (hook_options != nullptr) {
    hooks = std::make_unique<HookPluginHost>(*this, *hook_options);
    model->set_observer(hooks.get());
  }
}

InferRuntime::~InferRuntime() {
  if (hooks != nullptr) {
    model->set_observer(&default_training_observer());
  }
}

std::unique_ptr<INextTokenLogits> InferRuntime::next_token_logits() {
  std::unique_ptr<INextTokenLogits> plain = make_next_token_logits(
      cfg, *model, memory_manager->tensor_store(), *backend, trained_context(*this));
  if (hooks == nullptr) {
    return plain;
  }
  return std::make_unique<HookedNextTokenLogits>(*hooks, std::move(plain));
}

void InferRuntime::finish_hooks() {
  if (hooks != nullptr) {
    hooks->finish();
  }
}

void load_weights_or_throw(InferRuntime &rt) {
  CheckpointIO(rt.cfg, rt.algo, *rt.backend, rt.memory_manager->data_arena(),
               rt.memory_manager->adam_state())
      .load(rt.cfg.checkpoint.best);
  rt.memory_manager->sync_compute_weights();
}

std::vector<int32_t> prompt_ids(const Tokenizer &tokenizer,
                                const std::string &prompt) {
  std::vector<int32_t> ids = tokenizer.encode(prompt);
  if (ids.empty()) {
    ids.push_back(0);
  }
  return ids;
}

uint32_t trained_context(const InferRuntime &rt) {
  return std::min(rt.cfg.model.max_seq_len, rt.cfg.training.train_seq_len);
}

std::string decode_token_safe(const Tokenizer &tokenizer, int32_t id) {
  try {
    return tokenizer.decode({id});
  } catch (...) {
    return "<invalid>";
  }
}

std::string unescape_line(const std::string &v) {
  std::string out;
  out.reserve(v.size());
  for (size_t i = 0; i < v.size(); ++i) {
    if (v[i] != '\\' || i + 1 >= v.size()) {
      out.push_back(v[i]);
      continue;
    }
    const char next = v[++i];
    switch (next) {
    case 'n':
      out.push_back('\n');
      break;
    case 'r':
      out.push_back('\r');
      break;
    case 't':
      out.push_back('\t');
      break;
    case '\\':
      out.push_back('\\');
      break;
    default:
      out.push_back('\\');
      out.push_back(next);
      break;
    }
  }
  return out;
}

std::string escape_line(const std::string &v) {
  std::string out;
  out.reserve(v.size());
  for (char ch : v) {
    switch (ch) {
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    case '\\':
      out += "\\\\";
      break;
    default:
      out.push_back(ch);
    }
  }
  return out;
}
