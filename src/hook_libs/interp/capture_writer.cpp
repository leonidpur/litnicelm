// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "capture_writer.hpp"

#include <litnicelm_utils/json_utils.hpp>
#include <litnicelm_utils/text_io.hpp>

#include <cstdio>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace {
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
              "hook_run.f32 is written as little-endian host floats");

std::string float_json(double v) {
  char buf[40];
  std::snprintf(buf, sizeof(buf), "%.9g", v);
  return buf;
}

std::string hashed_json(const HashedFile &f) {
  return "{\"path\": " + json_utils::quoted(f.path) +
         ", \"sha256\": " + json_utils::quoted(f.sha256) + "}";
}

template <typename T> std::string int_list(const std::vector<T> &v) {
  std::string out = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    out += (i ? ", " : "") + std::to_string(v[i]);
  }
  return out + "]";
}
} // namespace
CaptureWriter::CaptureWriter(const std::string &out_dir)
    : out_dir_(out_dir), partial_dir_(out_dir + ".partial") {
  namespace fs = std::filesystem;
  const fs::path dir(out_dir);
  if (fs::exists(dir) && !(fs::is_directory(dir) && fs::is_empty(dir))) {
    throw std::runtime_error("out: " + out_dir + " exists and is not an empty directory");
  }
  if (fs::exists(partial_dir_)) {
    throw std::runtime_error("out: " + partial_dir_ +
                             " exists (left by an interrupted run?); remove it");
  }
  fs::create_directories(partial_dir_);
  data_.open(fs::path(partial_dir_) / "hook_run.f32", std::ios::binary | std::ios::trunc);
  if (!data_) {
    throw std::runtime_error("capture: cannot write " + partial_dir_ + "/hook_run.f32");
  }
}

CaptureWriter::~CaptureWriter() {
  if (!finished_) {
    data_.close();
    std::error_code ec;
    std::filesystem::remove_all(partial_dir_, ec);
  }
}

void CaptureWriter::add_prompt(const std::vector<float> &rows, CapturedPrompt prompt) {
  const uint64_t bytes = rows.size() * sizeof(float);
  data_.write(reinterpret_cast<const char *>(rows.data()),
              static_cast<std::streamsize>(bytes));
  if (!data_) {
    throw std::runtime_error("capture: write failed: " + partial_dir_ + "/hook_run.f32");
  }
  row_offsets_.push_back(rows_);
  rows_ += prompt.positions_abs.size();
  bytes_ += bytes;
  prompts_.push_back(std::move(prompt));
}

void CaptureWriter::finish(const HookRunRecord &record,
                           const std::vector<std::string> &vocab) {
  namespace fs = std::filesystem;
  data_.close();
  if (!data_) {
    throw std::runtime_error("capture: write failed: " + partial_dir_ + "/hook_run.f32");
  }
  std::string v = "[";
  for (size_t i = 0; i < vocab.size(); ++i) {
    v += (i ? ",\n " : "\n ") + json_utils::quoted(vocab[i], json_utils::NonAscii::Escape);
  }
  v += vocab.empty() ? "]\n" : "\n]\n";
  text_io::write_text_file(fs::path(partial_dir_) / "vocab.json", v);
  text_io::write_text_file(fs::path(partial_dir_) / "hook_run.json", hook_run_json(record));
  if (fs::exists(out_dir_)) {
    fs::remove(out_dir_); // empty, as checked at construction
  }
  fs::rename(partial_dir_, out_dir_);
  finished_ = true;
}

std::string CaptureWriter::hook_run_json(const HookRunRecord &r) const {
  std::ostringstream j;
  j << "{\n"
    << "  \"format\": \"litnicelm-hook-run-v2\",\n"
    << "  \"producer\": {\"kind\": \"hook_run_output\", \"plugin\": "
    << json_utils::quoted(r.plugin) << ", \"plugin_path\": "
    << json_utils::quoted(r.plugin_file.path)
    << ", \"plugin_sha256\": " << json_utils::quoted(r.plugin_file.sha256)
    << ", \"command\": " << json_utils::quoted(r.command) << ", \"options\": {";
  for (size_t i = 0; i < r.options.size(); ++i) {
    j << (i ? ", " : "") << json_utils::quoted(r.options[i].first) << ": "
      << json_utils::quoted(r.options[i].second);
  }
  j << "}, \"started\": " << json_utils::quoted(r.started_utc)
    << ", \"seconds\": " << float_json(r.seconds) << "},\n"
    << "  \"data\": {\"file\": \"hook_run.f32\", \"dtype\": \"float32\", "
       "\"byte_order\": \"little\", \"layout\": \"rows\", \"shape\": ["
    << rows_ << ", " << r.points.size() << ", " << r.d_model << "], \"bytes\": " << bytes_
    << "},\n"
    << "  \"vocab\": \"vocab.json\",\n"
    << "  \"points\": " << int_list(r.points) << ",\n"
    << "  \"positions\": " << json_utils::quoted(r.positions) << ",\n"
    << "  \"model\": {\"d_model\": " << r.d_model << ", \"n_layers\": " << r.n_layers
    << ", \"vocab_size\": " << r.vocab_size
    << ", \"position_encoding\": " << json_utils::quoted(r.position_encoding)
    << ", \"precision\": " << json_utils::quoted(r.precision)
    << ", \"activation_dtype\": " << json_utils::quoted(r.activation_dtype) << "},\n"
    << "  \"provenance\": {\"config\": " << hashed_json(r.config)
    << ", \"checkpoint\": " << hashed_json(r.checkpoint)
    << ", \"binary\": " << hashed_json(r.binary) << ", \"backend_plugin\": "
    << (r.backend_plugin ? hashed_json(*r.backend_plugin) : "null")
    << ", \"prompts_file\": " << json_utils::quoted(r.prompts_file) << "},\n"
    << "  \"prompts\": [";
  for (size_t i = 0; i < prompts_.size(); ++i) {
    const CapturedPrompt &p = prompts_[i];
    j << (i ? ",\n" : "\n") << "    {\"index\": " << i << ", \"n_tokens\": " << p.ids.size()
      << ", \"ids\": " << int_list(p.ids) << ", \"row_offset\": " << row_offsets_[i]
      << ", \"n_rows\": " << p.positions_abs.size()
      << ", \"positions_abs\": " << int_list(p.positions_abs)
      << ", \"top_k_position\": " << p.top_k_position << ", \"top_k\": [";
    for (size_t k = 0; k < p.top_k.size(); ++k) {
      const TopToken &t = p.top_k[k];
      j << (k ? ", " : "") << "{\"id\": " << t.id << ", \"token\": "
        << json_utils::quoted(t.token, json_utils::NonAscii::Escape)
        << ", \"logit\": " << float_json(t.logit) << ", \"prob\": "
        << float_json(t.prob) << "}";
    }
    j << "]}";
  }
  j << (prompts_.empty() ? "]\n" : "\n  ]\n") << "}\n";
  return j.str();
}
