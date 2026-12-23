// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "model_algo_config.hpp"
#include "layer_composition.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace {
const char *const kFlashF32NeedsFp32 =
    "ModelAlgoConfig: model_algo.attention flash_f32 needs precision fp32 (every "
    "tensor FP32); under bf16_mixed use cudnn_flash or another attention";

template <typename Kind>
using NameTable = std::vector<std::pair<std::string, Kind>>;

const NameTable<AttentionImplKind> &attention_table() {
  static const NameTable<AttentionImplKind> table{
      {"unfused", AttentionImplKind::Unfused},
      {"fused_inplace", AttentionImplKind::FusedInplace},
      {"fused_inplace_multistream", AttentionImplKind::FusedInplaceMultistream},
      {"cudnn_flash", AttentionImplKind::CudnnFlash},
      {"flash_f32", AttentionImplKind::FlashF32},
  };
  return table;
}

const NameTable<ProjectionKind> &projection_table() {
  static const NameTable<ProjectionKind> table{
      {"gemm", ProjectionKind::Gemm},
      {"fused_linear", ProjectionKind::FusedLinear},
  };
  return table;
}

const NameTable<OutputHeadKind> &output_head_table() {
  static const NameTable<OutputHeadKind> table{
      {"unfused", OutputHeadKind::Unfused},
  };
  return table;
}

const NameTable<ResidualKind> &residual_table() {
  static const NameTable<ResidualKind> table{
      {"add", ResidualKind::Add},
#ifdef LITNICELM_TEST_ALGOS
      {"test_fused", ResidualKind::TestFused},
#endif
  };
  return table;
}
const NameTable<ActivationKind> &activation_table() {
  static const NameTable<ActivationKind> table{
      {"relu", ActivationKind::Relu},
      {"gelu_tanh", ActivationKind::GeluTanh},
  };
  return table;
}

const NameTable<PositionEncodingKind> &position_encoding_table() {
  static const NameTable<PositionEncodingKind> table{
      {"learned", PositionEncodingKind::Learned},
      {"none", PositionEncodingKind::None},
      {"rope", PositionEncodingKind::Rope},
  };
  return table;
}

template <typename Kind>
Kind parse(const NameTable<Kind> &table, const std::string &value,
           const char *key) {
  for (const auto &[name, kind] : table) {
    if (name == value) {
      return kind;
    }
  }
  throw std::runtime_error(std::string("ModelAlgoConfig: unsupported ") + key +
                           ": " + value);
}

template <typename Kind>
std::vector<std::string> names_of(const NameTable<Kind> &table) {
  std::vector<std::string> names;
  for (const auto &entry : table) {
    names.push_back(entry.first);
  }
  return names;
}

template <typename Kind>
const std::string &name_of(const NameTable<Kind> &table, Kind kind) {
  for (const auto &[name, entry] : table) {
    if (entry == kind) {
      return name;
    }
  }
  throw std::runtime_error("ModelAlgoConfig: unnamed variant");
}
} // namespace

AttentionImplKind ModelAlgoConfig::attention_of(AttentionCoreKind core) {
  switch (core) {
  case AttentionCoreKind::Unfused:
    return AttentionImplKind::Unfused;
  case AttentionCoreKind::FusedInplace:
    return AttentionImplKind::FusedInplace;
  case AttentionCoreKind::CudnnFlash:
    return AttentionImplKind::CudnnFlash;
  }
  throw std::runtime_error("ModelAlgoConfig: unknown attention core");
}

ModelAlgoConfig ModelAlgoConfig::from_config(const Config &cfg) {
  ModelAlgoConfig out = parse_kinds(cfg);
  // A config error, refused before any backend is loaded.
  if (out.attention_impl == AttentionImplKind::FlashF32 && cfg.precision != Precision::Fp32) {
    throw std::runtime_error(kFlashF32NeedsFp32);
  }
  return out;
}

ModelAlgoConfig ModelAlgoConfig::parse_kinds(const Config &cfg) {
  ModelAlgoConfig out;
  out.position_encoding = parse(position_encoding_table(),
                                cfg.model_algo.position_encoding,
                                "model_algo.position_encoding");
  out.activation = parse(activation_table(), cfg.model.activation,
                         "model.activation");
  out.debug_guards = cfg.model_algo.debug_guards;
  out.residual = parse(residual_table(), cfg.model_algo.residual, "model_algo.residual");
  if (cfg.model_algo.preset.empty()) {
    out.attention_impl = parse(attention_table(), cfg.model_algo.attention,
                               "model_algo.attention");
    out.projections = parse(projection_table(), cfg.model_algo.projections,
                            "model_algo.projections");
    out.ffn_linear = parse(projection_table(), cfg.model_algo.ffn_linear,
                           "model_algo.ffn_linear");
    out.output_head = parse(output_head_table(), cfg.model_algo.output_head,
                            "model_algo.output_head");
    return out;
  }
  const ModelAlgoRuntimeConfig defaults;
  if (cfg.model_algo.attention != defaults.attention ||
      cfg.model_algo.projections != defaults.projections ||
      cfg.model_algo.ffn_linear != defaults.ffn_linear ||
      cfg.model_algo.output_head != defaults.output_head) {
    throw std::runtime_error(
        "ModelAlgoConfig: model_algo.preset " + cfg.model_algo.preset +
        " chooses attention, projections, ffn_linear and output_head; remove"
        " model_algo.attention (" +
        cfg.model_algo.attention + "), model_algo.projections (" +
        cfg.model_algo.projections + "), model_algo.ffn_linear (" +
        cfg.model_algo.ffn_linear + ") and model_algo.output_head (" +
        cfg.model_algo.output_head + ")");
  }
  const LayerComposition composition =
      LayerComposition::preset(cfg.model_algo.preset);
  out.preset = cfg.model_algo.preset;
  out.attention_impl = attention_of(composition.core);
  out.projections = composition.projections;
  out.ffn_linear = composition.ffn_linear;
  out.output_head = composition.output_head;
  return out;
}

const std::vector<std::string> &ModelAlgoConfig::attention_names() {
  static const std::vector<std::string> names = names_of(attention_table());
  return names;
}

bool ModelAlgoConfig::attention_is_experimental(const std::string &name) {
  return name == "fused_inplace_multistream";
}

std::string ModelAlgoConfig::attention_precision(const std::string &name) {
  if (name == "cudnn_flash") return "bf16_mixed";
  if (name == "flash_f32") return "fp32";
  return "";
}

const std::vector<std::string> &ModelAlgoConfig::position_encoding_names() {
  static const std::vector<std::string> names =
      names_of(position_encoding_table());
  return names;
}

const std::string &ModelAlgoConfig::attention_name(AttentionImplKind kind) {
  return name_of(attention_table(), kind);
}

const std::vector<std::string> &ModelAlgoConfig::activation_names() {
  static const std::vector<std::string> names = names_of(activation_table());
  return names;
}

const std::string &ModelAlgoConfig::activation_name(ActivationKind kind) {
  return name_of(activation_table(), kind);
}

const std::vector<std::string> &ModelAlgoConfig::projection_names() {
  static const std::vector<std::string> names = names_of(projection_table());
  return names;
}

const std::string &ModelAlgoConfig::projection_name(ProjectionKind kind) {
  return name_of(projection_table(), kind);
}

const std::vector<std::string> &ModelAlgoConfig::output_head_names() {
  static const std::vector<std::string> names = names_of(output_head_table());
  return names;
}

const std::string &ModelAlgoConfig::output_head_name(OutputHeadKind kind) {
  return name_of(output_head_table(), kind);
}
