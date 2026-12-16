// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "sentencepiece_plugin.hpp"

#include <litnicelm_utils/log.hpp>
#include "tokenizer_artifacts.hpp"
#include "tokenizer_events.hpp"

#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if LITNICELM_HAVE_SENTENCEPIECE
#include <sentencepiece_processor.h>
#include <sentencepiece_trainer.h>
#endif

namespace fs = std::filesystem;

namespace SentencePiecePluginUtils {
#if LITNICELM_HAVE_SENTENCEPIECE
std::string model_path_for(const std::string &artifacts_dir) {
  return (fs::path(artifacts_dir) / tokenizer_artifacts::kSentencePieceModelFile).string();
}

std::string vocab_path_for(const std::string &artifacts_dir) {
  return (fs::path(artifacts_dir) / tokenizer_artifacts::kSentencePieceVocabFile).string();
}

#endif
} // namespace SentencePiecePluginUtils

struct SentencePiecePlugin::Impl {
#if LITNICELM_HAVE_SENTENCEPIECE
  sentencepiece::SentencePieceProcessor processor;
  bool loaded = false;
#endif
};

SentencePiecePlugin::SentencePiecePlugin() : impl_(std::make_unique<Impl>()) {}

SentencePiecePlugin::~SentencePiecePlugin() = default;

void SentencePiecePlugin::train(const std::string &corpus_path,
                                const std::string &artifacts_dir,
                                uint32_t target_vocab_size) {
  if (corpus_path.empty()) {
    throw std::runtime_error("SentencePiecePlugin: corpus_path is required");
  }
  if (artifacts_dir.empty()) {
    throw std::runtime_error("SentencePiecePlugin: artifacts_dir is required");
  }
  if (target_vocab_size == 0) {
    throw std::runtime_error(
        "SentencePiecePlugin: target_vocab_size must be > 0");
  }

#if LITNICELM_HAVE_SENTENCEPIECE
  fs::create_directories(artifacts_dir);
  const std::string model_prefix = (fs::path(artifacts_dir) / "spm").string();
  logger().log(
      tokenizer_events::kSentencePieceTrainingStart,
      "SentencePiece training started: corpus=" + corpus_path +
          ", artifacts=" + artifacts_dir + ", vocab_size=" +
          std::to_string(target_vocab_size));

  const std::string args = "--input=" + corpus_path +
                           " --model_prefix=" + model_prefix +
                           " --vocab_size=" +
                           std::to_string(target_vocab_size) +
                           " --model_type=bpe --character_coverage=1.0"
                           " --normalization_rule_name=identity"
                           " --remove_extra_whitespaces=false"
                           " --byte_fallback=true";
  const auto status = sentencepiece::SentencePieceTrainer::Train(args);
  if (!status.ok()) {
    const std::string message =
        "SentencePiece training failed: " + status.ToString();
    logger().log(tokenizer_events::kTokenizerError, message);
    throw std::runtime_error(message);
  }

  logger().log(
      tokenizer_events::kTokenizerTrainingEnd,
      "SentencePiece artifacts created: model=" +
          SentencePiecePluginUtils::model_path_for(artifacts_dir) + ", vocab=" +
          SentencePiecePluginUtils::vocab_path_for(artifacts_dir));
#else
  throw std::runtime_error(
      "SentencePiecePlugin: SentencePiece support is not available in this build");
#endif
}

bool SentencePiecePlugin::load(const std::string &artifacts_dir) {
#if LITNICELM_HAVE_SENTENCEPIECE
  if (artifacts_dir.empty()) {
    return false;
  }

  const auto status =
      impl_->processor.Load(SentencePiecePluginUtils::model_path_for(artifacts_dir));
  impl_->loaded = status.ok();
  return impl_->loaded;
#else
  (void)artifacts_dir;
  return false;
#endif
}

std::vector<int32_t> SentencePiecePlugin::encode(const std::string &text) const {
#if LITNICELM_HAVE_SENTENCEPIECE
  if (!impl_->loaded) {
    throw std::runtime_error("SentencePiecePlugin::encode: plugin not loaded");
  }

  std::vector<int> raw_ids;
  const auto status = impl_->processor.Encode(text, &raw_ids);
  if (!status.ok()) {
    throw std::runtime_error("SentencePiecePlugin::encode failed: " +
                             status.ToString());
  }

  return std::vector<int32_t>(raw_ids.begin(), raw_ids.end());
#else
  (void)text;
  throw std::runtime_error(
      "SentencePiecePlugin::encode: SentencePiece support is not available in this build");
#endif
}

std::string SentencePiecePlugin::decode(const std::vector<int32_t> &ids) const {
#if LITNICELM_HAVE_SENTENCEPIECE
  if (!impl_->loaded) {
    throw std::runtime_error("SentencePiecePlugin::decode: plugin not loaded");
  }

  std::vector<int> raw_ids(ids.begin(), ids.end());
  std::string text;
  const auto status = impl_->processor.Decode(raw_ids, &text);
  if (!status.ok()) {
    throw std::runtime_error("SentencePiecePlugin::decode failed: " +
                             status.ToString());
  }
  return text;
#else
  (void)ids;
  throw std::runtime_error(
      "SentencePiecePlugin::decode: SentencePiece support is not available in this build");
#endif
}

int32_t SentencePiecePlugin::vocab_size() const {
#if LITNICELM_HAVE_SENTENCEPIECE
  return static_cast<int32_t>(impl_->processor.GetPieceSize());
#else
  return 0;
#endif
}

const char *SentencePiecePlugin::name() const {
  return "SentencePiece(BPE)";
}
