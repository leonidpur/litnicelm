// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "run_sidecar.hpp"

#include "checkpoint.hpp"
#include <litnicelm_utils/process_run_id.hpp>

#include <filesystem>
#include <fstream>
#include <map>

namespace {

// Lines "lineage.<i>.<field>=value" into entries 0..n-1; false, with error
// set, when an index is missing or a field is unknown.
bool parse_lineage(const std::map<size_t, std::map<std::string, std::string>> &fields,
                   std::vector<LineageEntry> &lineage, std::string &error) {
  size_t expected = 0;
  for (const auto &[index, entry] : fields) {
    if (index != expected++) {
      error = "lineage entry " + std::to_string(expected - 1) + " is missing";
      return false;
    }
    LineageEntry out;
    for (const auto &[field, value] : entry) {
      if (field == "path") {
        out.path = value;
      } else if (field == "sha256") {
        out.sha256 = value;
      } else if (field == "run_name") {
        out.run_name = value;
      } else {
        error = "unknown field lineage." + std::to_string(index) + "." + field;
        return false;
      }
    }
    if (out.path.empty() || out.sha256.empty()) {
      error = "lineage entry " + std::to_string(index) + " has no path or sha256";
      return false;
    }
    lineage.push_back(out);
  }
  return true;
}

// The one-line sidecar written before lineage was recorded.
bool parse_legacy(const std::string &line, RunRecord &record, std::string &error) {
  const size_t underscore = line.find('_');
  if (underscore == std::string::npos || underscore + 1 >= line.size()) {
    error = "\"" + line + "\" is not <process run id>_<run name>";
    return false;
  }
  record.run_id = line;
  record.run_name = line.substr(underscore + 1);
  return true;
}

bool parse_lines(const std::vector<std::string> &lines, RunRecord &record,
                 std::string &error) {
  std::map<size_t, std::map<std::string, std::string>> lineage_fields;
  for (const std::string &line : lines) {
    const size_t eq = line.find('=');
    if (eq == std::string::npos) {
      error = "line \"" + line + "\" is not key=value";
      return false;
    }
    const std::string key = line.substr(0, eq);
    const std::string value = line.substr(eq + 1);
    if (key == "run_id") {
      record.run_id = value;
    } else if (key == "run_name") {
      record.run_name = value;
    } else if (key.rfind("lineage.", 0) == 0) {
      const std::string rest = key.substr(8);
      const size_t dot = rest.find('.');
      if (dot == std::string::npos || dot == 0 ||
          rest.find_first_not_of("0123456789") != dot) {
        error = "malformed key " + key;
        return false;
      }
      lineage_fields[std::stoul(rest.substr(0, dot))][rest.substr(dot + 1)] = value;
    } else {
      error = "unknown key " + key;
      return false;
    }
  }
  if (record.run_name.empty()) {
    error = "no run_name";
    return false;
  }
  return parse_lineage(lineage_fields, record.lineage, error);
}

} // namespace

std::string RunSidecar::path_for(const std::string &checkpoint_path) {
  return checkpoint_path + ".run";
}

std::string RunSidecar::run_name_of_config(const std::string &config_path) {
  return std::filesystem::path(config_path).stem().string();
}

RunRecord RunSidecar::for_this_process(const std::string &run_name) {
  RunRecord record;
  record.run_id = ProcessRunId::get() + "_" + run_name;
  record.run_name = run_name;
  return record;
}

RunSidecarRead RunSidecar::read(const std::string &checkpoint_path) {
  RunSidecarRead result;
  const std::string path = path_for(checkpoint_path);
  std::ifstream in(path);
  if (!in) {
    result.exists = std::filesystem::exists(path);
    result.error = result.exists ? "cannot read " + path : "no sidecar " + path;
    return result;
  }
  result.exists = true;
  std::vector<std::string> lines;
  for (std::string line; std::getline(in, line);) {
    if (!line.empty()) {
      lines.push_back(line);
    }
  }
  std::string error;
  bool ok = false;
  if (lines.empty()) {
    error = "empty";
  } else if (lines.size() == 1 && lines[0].find('=') == std::string::npos) {
    ok = parse_legacy(lines[0], result.record, error);
  } else {
    ok = parse_lines(lines, result.record, error);
  }
  result.ok = ok;
  if (!ok) {
    result.record = RunRecord{};
    result.error = path + ": " + error;
  }
  return result;
}

void RunSidecar::write(const std::string &checkpoint_path, const RunRecord &record) {
  const std::string path = path_for(checkpoint_path);
  std::ofstream out(path, std::ios::trunc);
  out << "run_id=" << record.run_id << "\n"
      << "run_name=" << record.run_name << "\n";
  for (size_t i = 0; i < record.lineage.size(); ++i) {
    const LineageEntry &entry = record.lineage[i];
    const std::string prefix = "lineage." + std::to_string(i) + ".";
    out << prefix << "path=" << entry.path << "\n"
        << prefix << "sha256=" << entry.sha256 << "\n"
        << prefix << "run_name=" << entry.run_name << "\n";
  }
  out.flush();
  if (!out) {
    throw CheckpointError("cannot write run sidecar " + path);
  }
}

std::string RunSidecar::lineage_text(const std::vector<LineageEntry> &lineage) {
  if (lineage.empty()) {
    return "none";
  }
  std::string text;
  for (const LineageEntry &entry : lineage) {
    if (!text.empty()) {
      text += " <- ";
    }
    text += (entry.run_name.empty() ? std::string("(no run name)") : entry.run_name) +
            " (" + entry.path + ", sha256 " + entry.sha256 + ")";
  }
  return text;
}
