// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <string>
#include <vector>

// A run that a checkpoint descends from through init_from.
struct LineageEntry {
  std::string path;      // the source checkpoint, as configured
  std::string sha256;    // of the source file when the run started from it
  std::string run_name;  // the source's run name; empty when it had none
};

// Who wrote a checkpoint, kept in its `<checkpoint>.run` sidecar.
struct RunRecord {
  // <process run id>_<run name>: the tracking run that wrote it.
  std::string run_id;
  // The config file's stem: the run's identity, which owns the checkpoint.
  std::string run_name;
  // Direct parent first, then the parent's own lineage; empty for a run that
  // started from random weights.
  std::vector<LineageEntry> lineage;
};

struct RunSidecarRead {
  bool exists = false;
  bool ok = false;        // parsed; record is valid
  std::string error;      // why not, when !ok
  RunRecord record;
};

// Reads and writes the `.run` sidecar next to a checkpoint. The format is one
// key=value per line:
//   run_id=<process run id>_<run name>
//   run_name=<run name>
//   lineage.<i>.path=…  lineage.<i>.sha256=…  lineage.<i>.run_name=…
// A sidecar written before lineage was recorded holds one line, the run id;
// its run name is everything after the first '_' (the process run id,
// YYYYMMDD-HHMMSS-xxxx, has none).
class RunSidecar {
public:
  static std::string path_for(const std::string &checkpoint_path);
  // The run name of a config: its file stem.
  static std::string run_name_of_config(const std::string &config_path);
  // This process's record for run_name, with no lineage.
  static RunRecord for_this_process(const std::string &run_name);

  static RunSidecarRead read(const std::string &checkpoint_path);
  // Throws CheckpointError when the sidecar cannot be written.
  static void write(const std::string &checkpoint_path, const RunRecord &record);

  // "S (path, sha256 …) <- R (…)", or "none" for an empty lineage.
  static std::string lineage_text(const std::vector<LineageEntry> &lineage);
};
