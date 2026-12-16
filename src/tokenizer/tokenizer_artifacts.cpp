// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "tokenizer_artifacts.hpp"

#include <algorithm>
#include <cctype>

namespace tokenizer_artifacts {

std::vector<std::string> own_file_names(const std::string &tokenizer_type) {
  std::string type = tokenizer_type;
  std::transform(type.begin(), type.end(), type.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (type == "bpe" || type == "sentencepiece" || type == "spm") {
    return {kSentencePieceModelFile, kSentencePieceVocabFile};
  }
  if (type == "only_seen_chars" || type == "char_seen" || type == "seen_chars") {
    return {kOnlySeenCharsFile};
  }
  return {};
}

} // namespace tokenizer_artifacts
