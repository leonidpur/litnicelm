// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include "checkpoint.hpp"

#include <string>

class DeviceBackend;
class ModelAlgoFactory;

// checkpoint.source: the source checkpoint the run's weights start from.
struct InitFromRecord {
  std::string path;
  std::string sha256;  // of the source checkpoint file, as read
};

// Starts a run from another checkpoint's weights (checkpoint.source). The
// source is only read: CheckpointIO::load checks its header against the
// model (dimensions, activation, position encoding, arena sizes) and its
// .tokfp sidecar against the tokenizer, then fills the arenas; the AdamW
// arena is zeroed after, and the source's step, epoch and convergence state
// are discarded. cfg and algo must outlive it.
class CheckpointInitializer {
public:
  CheckpointInitializer(const Config &cfg, const ModelAlgoFactory &algo);

  bool enabled() const { return !source().empty(); }
  const std::string &source() const;

  // Throws CheckpointError, naming the source and the reason, when the
  // source is missing, has no tokenizer sidecar, is this run's own latest or
  // best checkpoint, or does not match the model or tokenizer.
  InitFromRecord apply(DeviceBackend &device_backend, const ArenaView &data_arena,
                       const AdamStateView &adam_state) const;
  // The refusals that need no loading (apply runs them too).
  void check_source() const;

private:
  const Config &cfg_;
  const ModelAlgoFactory &algo_;
};
