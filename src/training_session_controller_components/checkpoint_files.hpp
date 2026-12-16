// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <string>

// File checks shared by the train-mode preconditions and init_from.
namespace checkpoint_files {

// Whether two paths name the same file: the same inode when both exist
// (symlinks, hard links), else the same normalized absolute path. false when
// b is empty.
bool same_file(const std::string &a, const std::string &b);

// The sha256 of the file's bytes, in hex; throws CheckpointError when it
// cannot be read.
std::string sha256(const std::string &path);

} // namespace checkpoint_files
