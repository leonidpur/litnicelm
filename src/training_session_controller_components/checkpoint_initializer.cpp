// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "checkpoint_initializer.hpp"

#include "backend/device_backend.hpp"
#include "checkpoint_files.hpp"
#include "composition/model_algo_factory.hpp"

#include <filesystem>
#include <vector>

namespace {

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
  return cfg_.checkpoint.source;
}

void CheckpointInitializer::check_source() const {
  const std::string &src = source();
  if (checkpoint_files::same_file(src, cfg_.checkpoint.latest)) {
    throw CheckpointError("init_from " + src +
                          " is this run's own latest checkpoint (checkpoint.latest)");
  }
  if (checkpoint_files::same_file(src, cfg_.checkpoint.best)) {
    throw CheckpointError("init_from " + src +
                          " is this run's own best checkpoint (checkpoint.best)");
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
  InitFromRecord record{source(), ""};
  try {
    record.sha256 = checkpoint_files::sha256(source());
  } catch (const CheckpointError &e) {
    throw CheckpointError(std::string("init_from: ") + e.what());
  }
  try {
    CheckpointIO(cfg_, algo_, device_backend, data_arena, adam_state).load(source());
  } catch (const CheckpointError &e) {
    throw CheckpointError(std::string("init_from refused: ") + e.what());
  }
  zero_arena(device_backend, adam_state);
  return record;
}
