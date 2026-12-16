// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "checkpoint_files.hpp"

#include "checkpoint.hpp"
#include <litnicelm_utils/hash_utils.hpp>

#include <filesystem>
#include <fstream>
#include <vector>

namespace checkpoint_files {

bool same_file(const std::string &a, const std::string &b) {
  namespace fs = std::filesystem;
  if (b.empty()) {
    return false;
  }
  std::error_code ec;
  if (fs::exists(a, ec) && fs::exists(b, ec)) {
    return fs::equivalent(a, b, ec);
  }
  return fs::weakly_canonical(a, ec) == fs::weakly_canonical(b, ec);
}

std::string sha256(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw CheckpointError("cannot read " + path);
  }
  hash_utils::Sha256 sha;
  std::vector<char> buffer(1 << 20);
  while (in) {
    in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    sha.update(buffer.data(), static_cast<size_t>(in.gcount()));
  }
  if (in.bad()) {
    throw CheckpointError("error reading " + path);
  }
  return sha.hex();
}

} // namespace checkpoint_files
