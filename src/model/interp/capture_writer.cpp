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

namespace {
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
              "capture.f32 is written as little-endian host floats");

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

CaptureWriter::CaptureWriter(const std::string &out_dir) : out_dir_(out_dir) {
  namespace fs = std::filesystem;
  const fs::path dir(out_dir);
  if (fs::exists(dir) && !(fs::is_directory(dir) && fs::is_empty(dir))) {
    throw std::runtime_error("capture: --out " + out_dir +
                             " exists and is not an empty directory");
  }
  fs::create_directories(dir);
  capture_.open(dir / "capture.f32", std::ios::binary | std::ios::trunc);
  if (!capture_) {
    throw std::runtime_error("capture: cannot write " + (dir / "capture.f32").string());
  }
}

void CaptureWriter::add_prompt(const std::vector<float> &capture,
                               CapturedPrompt prompt) {
  capture_.write(reinterpret_cast<const char *>(capture.data()),
                 static_cast<std::streamsize>(capture.size() * sizeof(float)));
  if (!capture_) {
    throw std::runtime_error("capture: write failed: " + out_dir_ + "/capture.f32");
  }
  prompts_.push_back(std::move(prompt));
}

void CaptureWriter::finish(const CaptureManifest &manifest) {
  capture_.close();
  if (!capture_) {
    throw std::runtime_error("capture: write failed: " + out_dir_ + "/capture.f32");
  }
  text_io::write_text_file(std::filesystem::path(out_dir_) / "manifest.json",
                           manifest_json(manifest));
}

std::string CaptureWriter::manifest_json(const CaptureManifest &m) const {
  std::ostringstream j;
  j << "{\n"
    << "  \"format\": \"litnicelm-capture-v1\",\n"
    << "  \"data\": \"capture.f32\",\n"
    << "  \"dtype\": \"float32\",\n"
    << "  \"byte_order\": \"little\",\n"
    << "  \"shape\": [" << prompts_.size() << ", " << m.layers.size() << ", "
    << m.positions.size() << ", " << m.d_model << "],\n"
    << "  \"layers\": " << int_list(m.layers) << ",\n"
    << "  \"positions\": " << int_list(m.positions) << ",\n"
    << "  \"model\": {\"d_model\": " << m.d_model << ", \"n_layers\": " << m.n_layers
    << ", \"vocab_size\": " << m.vocab_size
    << ", \"position_encoding\": " << json_utils::quoted(m.position_encoding)
    << ", \"precision\": " << json_utils::quoted(m.precision) << "},\n"
    << "  \"config\": " << hashed_json(m.config) << ",\n"
    << "  \"checkpoint\": " << hashed_json(m.checkpoint) << ",\n"
    << "  \"binary\": " << hashed_json(m.binary) << ",\n"
    << "  \"backend_plugin\": "
    << (m.backend_plugin ? hashed_json(*m.backend_plugin) : "null") << ",\n"
    << "  \"override\": ";
  if (m.override_file) {
    j << "{\"path\": " << json_utils::quoted(m.override_file->path)
      << ", \"sha256\": " << json_utils::quoted(m.override_file->sha256)
      << ", \"entries\": " << m.override_entries << "}";
  } else {
    j << "null";
  }
  j << ",\n"
    << "  \"prompts_file\": " << json_utils::quoted(m.prompts_file) << ",\n"
    << "  \"prompts\": [";
  for (size_t i = 0; i < prompts_.size(); ++i) {
    const CapturedPrompt &p = prompts_[i];
    j << (i ? ",\n" : "\n") << "    {\"index\": " << i << ", \"n_tokens\": " << p.ids.size()
      << ", \"ids\": " << int_list(p.ids)
      << ", \"positions_abs\": " << int_list(p.positions_abs) << ", \"top_k\": [";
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
