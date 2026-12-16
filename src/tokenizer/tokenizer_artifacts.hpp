// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <string>
#include <vector>

// The files a tokenizer writes into, and loads from, tokenizer.artifacts_dir.
// Other files in that directory (journals, datasets, checkpoints) are not the
// tokenizer's.
namespace tokenizer_artifacts {

inline constexpr const char *kOnlySeenCharsFile = "char_seen.json";
inline constexpr const char *kSentencePieceModelFile = "spm.model";
inline constexpr const char *kSentencePieceVocabFile = "spm.vocab";

// The file names of a tokenizer.type (any spelling the factory accepts, any
// case); empty for tokenizers without artifacts (character) and unknown types.
std::vector<std::string> own_file_names(const std::string &tokenizer_type);

} // namespace tokenizer_artifacts
