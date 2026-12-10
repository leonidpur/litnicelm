// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "checkpoint_initializer.hpp"

#include "backend/device_backend.hpp"
#include "composition/model_algo_factory.hpp"
#include <litnicelm_utils/hash_utils.hpp>

#include <filesystem>
#include <fstream>
#include <vector>

namespace {

std::string sha256_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw CheckpointError("init_from: cannot read " + path);
  }
  hash_utils::Sha256 sha;
  std::vector<char> buffer(1 << 20);
  while (in) {
    in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    sha.update(buffer.data(), static_cast<size_t>(in.gcount()));
  }
  if (in.bad()) {
    throw CheckpointError("init_from: error reading " + path);
  }
  return sha.hex();
}

// Whether two paths name the same file: the same inode when both exist
// (symlinks, hard links), else the same normalized absolute path.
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

void zero_arena(DeviceBackend &device_backend, const AdamStateView &adam_state) {
  if (adam_state.base == nullptr || adam_state.bytes == 0) {
    return;
  }
  std::vector<uint8_t> zeros(static_cast<size_t>(adam_state.bytes), 0u);
  device_backend.copy_host2device(adam_state.base, zeros.data(), adam_state.bytes);
}

} // namespace

CheckpointInitializer::CheckpointInitializer(const Config &cfg, const ModelAlgoFactory &algo)
    : cfg_(cfg), algo_(algo) {}

const std::string &CheckpointInitializer::source() const {
  return cfg_.training.init_from;
}

void CheckpointInitializer::check_source() const {
  const std::string &src = source();
  if (same_file(src, cfg_.paths.model_file_latest)) {
    throw CheckpointError("init_from " + src +
                          " is this run's own latest checkpoint (paths.model_file_latest)");
  }
  if (same_file(src, cfg_.paths.model_file_best)) {
    throw CheckpointError("init_from " + src +
                          " is this run's own best checkpoint (paths.model_file_best)");
  }
  if (!std::filesystem::is_regular_file(src)) {
    throw CheckpointError("init_from " + src + ": no such checkpoint");
  }
  // CheckpointIO::load only warns without the sidecar; init_from requires it.
  if (!std::filesystem::is_regular_file(src + ".tokfp")) {
    throw CheckpointError("init_from " + src + ": no tokenizer fingerprint " + src +
                          ".tokfp, so the tokenizer cannot be checked");
  }
}

InitFromRecord CheckpointInitializer::apply(DeviceBackend &device_backend,
                                            const ArenaView &data_arena,
                                            const AdamStateView &adam_state) const {
  check_source();
  InitFromRecord record{source(), sha256_file(source())};
  try {
    CheckpointIO(cfg_, algo_, device_backend, data_arena, adam_state).load(source());
  } catch (const CheckpointError &e) {
    throw CheckpointError(std::string("init_from refused: ") + e.what());
  }
  zero_arena(device_backend, adam_state);
  return record;
}
