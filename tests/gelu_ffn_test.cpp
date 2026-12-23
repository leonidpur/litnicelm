// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

// FeedForward (the only FFN; activation from model.activation) on one
// backend plugin:
//   - model_algo.ffn_linear fused_linear against gemm, where a loaded
//     library provides LITNICE_BACKEND_FUSED_LINEAR (and, for GELU,
//     LITNICE_BACKEND_FUSED_LINEAR_GELU): forward output, input gradient and
//     all four parameter gradients, and the inference forward (max_seq_len
//     tokens, and 13: a strided prefix of ffn.h); for ReLU and GELU (tanh),
//     in FP32 and, where the backend has the _bf16act variant, BF16
//     activations. Without the bits, fused_linear (and the presets that use
//     it) is refused at setup, naming the bit;
//   - config: model.activation defaults to relu, gelu_tanh is accepted, an
//     unknown activation is rejected; the deprecated keys model_algo.ffn
//     (every former variant name) and training.diagnostics.bk_ffn_da still
//     load; every preset builds FeedForward where the backend has its bits;
//   - the temp arena: training and inference layouts hold exactly the FFN
//     slices FeedForward uses (training ffn.h, ffn.da and, for GELU, ffn.a;
//     inference ffn.h only), TensorStore's views of them sit at the
//     layout's offsets, and the tensor-store report lists the same slices.
// The FFN's wiring against an independent implementation is
// tests/gelu_ffn_torch_check.py (PyTorch), through --io.
//
// Usage: litnice_gelu_ffn_test <config.yaml> <backend plugin .so>
//        litnice_gelu_ffn_test <config.yaml> <backend plugin .so> --io <dir>
//                              <fp32|bf16_mixed> [relu|gelu_tanh]
//   --io runs one FeedForward training forward and backward (default
//   activation gelu_tanh) on the inputs in <dir> (shape.txt: B S D F; x, w1,
//   b1, w2, b2, dout as raw little-endian F32) and writes out, dx, dw1, db1,
//   dw2, db2 there, for tests/gelu_ffn_torch_check.py; exits 77 when the
//   backend lacks the precision.

#include <backend_plugin_api.h>
#include "backend/device_backend.hpp"
#include "checkpoint.hpp"
#include "config_yaml.hpp"
#include "ffn/feed_forward.hpp"
#include "memory/compute_weight_sync.hpp"
#include "memory/gradient_store.hpp"
#include "memory/named_layout.hpp"
#include "memory/precision_policy.hpp"
#include "memory/tensor_store.hpp"
#include "composition/model_algo_config.hpp"
#include "composition/model_algo_factory.hpp"
#include "ops.hpp"
#include "report_renderer.hpp"
#include "training_diagnostics_controller.hpp"
#include "transformer.hpp"

#include <config.hpp>
#include <litnicelm_utils/bf16.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

int g_failures = 0;

void expect(bool ok, const std::string &what) {
  std::cout << (ok ? "[PASS] " : "[FAIL] ") << what << "\n";
  if (!ok) ++g_failures;
}

std::vector<float> random_values(uint64_t n, uint32_t seed, float scale) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(static_cast<size_t>(n));
  for (float &x : v) x = dist(rng);
  return v;
}

// Host values to and from a contiguous F32 or BF16 view.
void upload(DeviceBackend &backend, const TensorView &view,
            const std::vector<float> &values) {
  if (view.dtype() == DType::BF16) {
    std::vector<uint16_t> bits(values.size());
    for (size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16_bits(values[i]);
    backend.copy_host2device(view.data(), bits.data(), bits.size() * 2);
    return;
  }
  backend.copy_host2device(view.data(), values.data(), values.size() * 4);
}

std::vector<float> download(DeviceBackend &backend, const TensorView &view) {
  std::vector<float> out(view.numel());
  if (view.dtype() == DType::BF16) {
    std::vector<uint16_t> bits(view.numel());
    backend.copy_device2host(bits.data(), view.data(), bits.size() * 2);
    for (size_t i = 0; i < bits.size(); ++i) out[i] = bf16_bits_to_f32(bits[i]);
    return out;
  }
  backend.copy_device2host(out.data(), view.data(), out.size() * 4);
  return out;
}

// One backend allocation, zeroed.
class Buffer {
public:
  Buffer(DeviceBackend &backend, uint64_t bytes)
      : backend_(backend), bytes_(std::max<uint64_t>(bytes, 64)) {
    data_ = backend_.alloc(bytes_, 256);
    std::vector<uint8_t> zeros(static_cast<size_t>(bytes_), 0);
    backend_.copy_host2device(data_, zeros.data(), bytes_);
  }
  ~Buffer() { backend_.free(data_); }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  void *data() const { return data_; }
  uint64_t bytes() const { return bytes_; }

private:
  DeviceBackend &backend_;
  uint64_t bytes_;
  void *data_ = nullptr;
};

// A one-layer model's stores on a backend, as TrainingMemoryManager or
// InferenceMemoryManager lay them out, and the FFN the factory builds for
// layer 0.
class Rig {
public:
  Rig(const Config &cfg, DeviceBackend &backend, const ModelAlgoConfig &algo_cfg,
      ModelRole role)
      : backend_(backend),
        algo_(algo_cfg, role),
        precision_(PrecisionPolicy::create(cfg, backend.precision_variants())),
        param_layout_(NamedLayout::build_param_layout(
            cfg, algo_, precision_.dtype(ItemType::Parameter))),
        grad_layout_(NamedLayout::build_param_layout(
            cfg, algo_, precision_.dtype(ItemType::Gradient))),
        temp_layout_(role == ModelRole::Training
                         ? NamedLayout::build_training_temp_layout(cfg, algo_, precision_)
                         : NamedLayout::build_inference_temp_layout(cfg, algo_, precision_)),
        params_(backend, param_layout_.total_bytes()),
        grads_(backend, grad_layout_.total_bytes()),
        temps_(backend, temp_layout_.total_bytes()),
        ops_(backend) {
    if (!precision_.compute_weight_aliases_parameter()) {
      compute_layout_ = NamedLayout::build_compute_weight_layout(
          cfg, precision_.dtype(ItemType::ComputeWeight));
      compute_ = std::make_unique<Buffer>(backend, compute_layout_->total_bytes());
    }
    store_ = std::make_unique<TensorStore>(
        cfg, algo_, param_layout_, params_.data(), param_layout_.total_bytes(),
        backend.device(), temp_layout_, temps_.data(), temp_layout_.total_bytes(),
        role == ModelRole::Training ? TensorStore::TempLayoutKind::Training
                                    : TensorStore::TempLayoutKind::Inference,
        compute_layout_ ? &*compute_layout_ : nullptr,
        compute_ ? compute_->data() : nullptr, compute_ ? compute_->bytes() : 0);
    gradient_store_ = std::make_unique<GradientStore>(
        cfg, algo_, param_layout_, grad_layout_, params_.data(),
        param_layout_.total_bytes(),
        ArenaView{grads_.data(), grad_layout_.total_bytes(), backend.device()});
    model_ = std::make_unique<Transformer>(cfg, algo_, *store_,
                                           gradient_store_.get(), ops_);
    diagnostics_ = std::make_unique<TrainingDiagnosticsController>(
        *store_, ops_, *model_, *gradient_store_, backend, flags_, cfg);
    ffn_ = algo_.create_ffn(0, cfg, *store_, gradient_store_.get(), ops_);
    ffn_->set_diagnostics(diagnostics_.get());
  }

  // Sets layer 0's FFN parameters (F32) and their compute weights.
  void set_ffn_params(const Config &cfg, const std::vector<float> &w1,
                      const std::vector<float> &b1, const std::vector<float> &w2,
                      const std::vector<float> &b2) {
    upload(backend_, store_->param_ffn_w1(0), w1);
    upload(backend_, store_->param_ffn_b1(0), b1);
    upload(backend_, store_->param_ffn_w2(0), w2);
    upload(backend_, store_->param_ffn_b2(0), b2);
    if (compute_) cast_parameters_to_compute_weights(cfg, *store_, backend_);
  }

  std::vector<float> grad(const TensorView &param) {
    return download(backend_, gradient_store_->grad_for_param(param));
  }

  IFFN &ffn() { return *ffn_; }
  TensorStore &store() { return *store_; }
  const NamedLayout &temp_layout() const { return temp_layout_; }
  const NamedLayout &param_layout() const { return param_layout_; }
  const NamedLayout &grad_layout() const { return grad_layout_; }
  void *temp_base() const { return temps_.data(); }
  DType activation_dtype() const { return precision_.dtype(ItemType::Activation); }

private:
  DeviceBackend &backend_;
  ModelAlgoFactory algo_;
  PrecisionPolicy precision_;
  NamedLayout param_layout_;
  NamedLayout grad_layout_;
  NamedLayout temp_layout_;
  std::optional<NamedLayout> compute_layout_;
  Buffer params_;
  Buffer grads_;
  Buffer temps_;
  std::unique_ptr<Buffer> compute_;
  Ops ops_;
  RuntimeFlags flags_{};
  std::unique_ptr<TensorStore> store_;
  std::unique_ptr<GradientStore> gradient_store_;
  std::unique_ptr<Transformer> model_;
  std::unique_ptr<TrainingDiagnosticsController> diagnostics_;
  std::unique_ptr<IFFN> ffn_;
};

ModelAlgoConfig algo_config(ActivationKind activation,
                            ProjectionKind ffn_linear = ProjectionKind::Gemm) {
  ModelAlgoConfig c;
  c.activation = activation;
  c.ffn_linear = ffn_linear;
  return c;
}

// The bits model_algo.ffn_linear fused_linear needs for this activation.
uint32_t fused_linear_bits(ActivationKind activation) {
  return LITNICE_BACKEND_FUSED_LINEAR |
         (activation == ActivationKind::GeluTanh ? LITNICE_BACKEND_FUSED_LINEAR_GELU : 0u);
}

// max |got - want| <= abs_tol + rel_tol * max |want| over the tensor.
void compare(const std::string &what, const std::vector<float> &got,
             const std::vector<float> &want, double rel_tol, double abs_tol) {
  double worst = 0.0;
  double scale = 0.0;
  bool finite = got.size() == want.size();
  for (size_t i = 0; finite && i < got.size(); ++i) {
    finite = std::isfinite(got[i]) && std::isfinite(want[i]);
    worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
    scale = std::max(scale, std::fabs(static_cast<double>(want[i])));
  }
  const double tol = abs_tol + rel_tol * scale;
  std::ostringstream oss;
  oss << what << " (max abs diff " << std::scientific << std::setprecision(2)
      << worst << ", tolerance " << tol << ")";
  expect(finite && worst <= tol, oss.str());
}

struct FfnResult {
  std::vector<float> out, dx, dw1, db1, dw2, db2;
};

struct Inputs {
  std::vector<float> w1, b1, w2, b2, x, dout;
};

Inputs make_inputs(const Config &cfg, int64_t rows) {
  const uint64_t D = cfg.model.d_model;
  const uint64_t F = cfg.model.d_ff;
  Inputs in;
  // W1 scaled so x W1 + b1 spans GELU's curved middle and both tails.
  in.w1 = random_values(D * F, 11, 0.6f);
  in.b1 = random_values(F, 12, 0.5f);
  in.w2 = random_values(F * D, 13, 0.3f);
  in.b2 = random_values(D, 14, 0.5f);
  in.x = random_values(static_cast<uint64_t>(rows) * D, 15, 1.0f);
  in.dout = random_values(static_cast<uint64_t>(rows) * D, 16, 1.0f);
  return in;
}

FfnResult run_training(const Config &cfg, DeviceBackend &backend,
                       const ModelAlgoConfig &algo_cfg, const Inputs &in) {
  Rig rig(cfg, backend, algo_cfg, ModelRole::Training);
  rig.set_ffn_params(cfg, in.w1, in.b1, in.w2, in.b2);
  const int64_t B = cfg.training.batch_size;
  const int64_t S = cfg.training.train_seq_len;
  const int64_t D = cfg.model.d_model;
  const DType act = rig.activation_dtype();
  const uint64_t bytes = static_cast<uint64_t>(B * S * D) * dtype_size(act);
  Buffer x_buf(backend, bytes), out_buf(backend, bytes), dout_buf(backend, bytes),
      dx_buf(backend, bytes);
  const Shape bsd{B, S, D};
  const TensorView x(backend.device(), act, x_buf.data(), bsd);
  TensorView out(backend.device(), act, out_buf.data(), bsd);
  const TensorView dout(backend.device(), act, dout_buf.data(), bsd);
  TensorView dx(backend.device(), act, dx_buf.data(), bsd);
  upload(backend, x, in.x);
  upload(backend, dout, in.dout);
  rig.ffn().forward(x, out);
  rig.ffn().backward(dout, dx);
  TensorStore &s = rig.store();
  return {download(backend, out), download(backend, dx),
          rig.grad(s.param_ffn_w1(0)), rig.grad(s.param_ffn_b1(0)),
          rig.grad(s.param_ffn_w2(0)), rig.grad(s.param_ffn_b2(0))};
}

std::vector<float> run_inference(const Config &cfg, DeviceBackend &backend,
                                 const ModelAlgoConfig &algo_cfg,
                                 const Inputs &in, int64_t seq_len) {
  Rig rig(cfg, backend, algo_cfg, ModelRole::Inference);
  rig.set_ffn_params(cfg, in.w1, in.b1, in.w2, in.b2);
  const int64_t D = cfg.model.d_model;
  const DType act = rig.activation_dtype();
  const uint64_t bytes = static_cast<uint64_t>(seq_len * D) * dtype_size(act);
  Buffer x_buf(backend, bytes), out_buf(backend, bytes);
  const Shape bsd{1, seq_len, D};
  const TensorView x(backend.device(), act, x_buf.data(), bsd);
  TensorView out(backend.device(), act, out_buf.data(), bsd);
  upload(backend, x, std::vector<float>(in.x.begin(), in.x.begin() + seq_len * D));
  rig.ffn().forward(x, out);
  return download(backend, out);
}

// FeedForward with ffn_linear fused_linear against FeedForward with gemm on
// the same backend, training and inference.
void compare_paths(const Config &cfg, DeviceBackend &backend,
                   ActivationKind activation, const std::string &label, bool bf16) {
  const ModelAlgoConfig algo = algo_config(activation, ProjectionKind::FusedLinear);
  const ModelAlgoConfig gemm = algo_config(activation);
  for (const ModelRole role : {ModelRole::Training, ModelRole::Inference}) {
    Rig rig(cfg, backend, algo, role);
    expect(dynamic_cast<FeedForward *>(&rig.ffn()) != nullptr,
           label + ": the factory builds FeedForward (" +
               (role == ModelRole::Training ? "training" : "inference") + ")");
  }
  const Inputs in = make_inputs(
      cfg, static_cast<int64_t>(cfg.training.batch_size * cfg.training.train_seq_len));
  const FfnResult got = run_training(cfg, backend, algo, in);
  const FfnResult want = run_training(cfg, backend, gemm, in);
  // FP32: a fused epilogue's summation order against GEMM + kernels. BF16:
  // a fused DGELU may round dh once from FP32 where gemm rounds dout W2^T
  // first, so dh and what follows from it differ by about one BF16 ulp.
  const double rel = bf16 ? 1e-2 : 2e-5;
  const double abs_tol = bf16 ? 1e-3 : 1e-5;
  compare(label + ": forward out", got.out, want.out, rel, abs_tol);
  compare(label + ": dx", got.dx, want.dx, rel, abs_tol);
  compare(label + ": dW1", got.dw1, want.dw1, rel, abs_tol);
  compare(label + ": db1", got.db1, want.db1, rel, abs_tol);
  compare(label + ": dW2", got.dw2, want.dw2, rel, abs_tol);
  compare(label + ": db2", got.db2, want.db2, rel, abs_tol);

  // The full window (contiguous ffn.h) and a shorter prompt (a strided
  // prefix of ffn.h).
  for (const int64_t seq_len : {static_cast<int64_t>(cfg.model.max_seq_len),
                                int64_t{13}}) {
    compare(label + ": inference forward out, " + std::to_string(seq_len) +
                " tokens",
            run_inference(cfg, backend, algo, in, seq_len),
            run_inference(cfg, backend, gemm, in, seq_len), rel, abs_tol);
  }
}

// --- temp arena: layout, allocation and report agree

// Layer 0's FFN slices: "layer0.ffn.*" (training) or "infer.layer0.ffn.*".
std::set<std::string> ffn_slices(const NamedLayout &layout) {
  std::set<std::string> names;
  for (const LayoutSlice &s : layout.slices()) {
    for (const std::string prefix : {"layer0.ffn.", "infer.layer0.ffn."}) {
      if (s.name.rfind(prefix, 0) == 0) {
        names.insert(s.name.substr(prefix.size() - 4));
      }
    }
  }
  return names;
}

const LayoutSlice *find_slice(const NamedLayout &layout, const std::string &name) {
  for (const LayoutSlice &s : layout.slices()) {
    if (s.name == name) return &s;
  }
  return nullptr;
}

std::string join(const std::set<std::string> &names) {
  std::string out;
  for (const std::string &n : names) out += (out.empty() ? "" : " ") + n;
  return out;
}

void check_arena(const Config &cfg, DeviceBackend &backend,
                 ActivationKind activation, const std::string &label,
                 const std::set<std::string> &want_training,
                 const std::set<std::string> &want_inference) {
  const ModelAlgoConfig algo_cfg = algo_config(activation);
  Rig training(cfg, backend, algo_cfg, ModelRole::Training);
  const std::set<std::string> training_slices = ffn_slices(training.temp_layout());
  expect(training_slices == want_training,
         label + ": training layout FFN slices {" + join(training_slices) + "}");

  // Allocation: TensorStore's views at the layout's offsets.
  const int64_t B = cfg.training.batch_size;
  const int64_t S = cfg.training.train_seq_len;
  TensorStore &store = training.store();
  auto at_slice = [&](const TensorView &view, const std::string &name) {
    const LayoutSlice *slice = find_slice(training.temp_layout(), "layer0." + name);
    return slice != nullptr &&
           view.data() == static_cast<uint8_t *>(training.temp_base()) + slice->offset;
  };
  bool views_ok = at_slice(store.temp_ffn_h(0, B, S), "ffn.h") &&
                  at_slice(store.temp_ffn_da(0, B, S), "ffn.da");
  if (want_training.count("ffn.a") != 0) {
    views_ok = views_ok && at_slice(store.temp_ffn_a(0, B, S), "ffn.a");
  }
  expect(views_ok, label + ": TensorStore FFN views at the layout's offsets");

  // Report: the tensor-store table lists the same FFN slices.
  std::ostringstream report;
  ReportRenderer renderer(report);
  Config verbose = cfg;
  verbose.reporting.verbose_init = true;
  renderer.report_init_config(
      verbose, TrainingLayouts{training.param_layout(), training.grad_layout(),
                               training.grad_layout(), training.temp_layout()});
  renderer.report_tensor_store_topology(verbose, store);
  std::set<std::string> reported;
  // ffn.dh, ffn.aT and ffn.xT: no longer allocated, so never reported.
  for (const std::string name : {"ffn.h", "ffn.a", "ffn.aT", "ffn.da", "ffn.dh", "ffn.xT"}) {
    if (report.str().find("| layer0." + name + " ") != std::string::npos) {
      reported.insert(name);
    }
  }
  expect(reported == training_slices,
         label + ": report lists FFN slices {" + join(reported) + "}");

  Rig inference(cfg, backend, algo_cfg, ModelRole::Inference);
  const std::set<std::string> inference_slices = ffn_slices(inference.temp_layout());
  expect(inference_slices == want_inference,
         label + ": inference layout FFN slices {" + join(inference_slices) + "}");
}

// --- --io: one FFN on files, for the PyTorch comparison

std::vector<float> read_f32(const std::string &path, uint64_t count) {
  std::vector<float> v(static_cast<size_t>(count));
  std::ifstream in(path, std::ios::binary);
  in.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(count * 4));
  if (!in) throw std::runtime_error("cannot read " + std::to_string(count) +
                                    " floats from " + path);
  return v;
}

void write_f32(const std::string &path, const std::vector<float> &v) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char *>(v.data()),
            static_cast<std::streamsize>(v.size() * 4));
  if (!out) throw std::runtime_error("cannot write " + path);
}

int run_io(Config cfg, DeviceBackend &backend, const std::string &dir,
           const std::string &precision, const std::string &activation) {
  const bool bf16 = precision == "bf16_mixed";
  if (bf16 && (backend.precision_variants() & LITNICE_BACKEND_PRECISION_BF16ACT) == 0) {
    std::cout << "[SKIP] bf16_mixed: backend has no _bf16act variant\n";
    return 77;
  }
  cfg.precision = bf16 ? Precision::Bf16Mixed : Precision::Fp32;
  int64_t B = 0, S = 0, D = 0, F = 0;
  std::ifstream shape(dir + "/shape.txt");
  shape >> B >> S >> D >> F;
  if (!shape) throw std::runtime_error("cannot read " + dir + "/shape.txt");
  cfg.model.d_model = static_cast<uint32_t>(D);
  cfg.model.d_ff = static_cast<uint32_t>(F);
  cfg.model.n_heads = 12;
  cfg.model.max_seq_len = static_cast<uint32_t>(S);
  cfg.training.batch_size = static_cast<uint32_t>(B);
  cfg.training.train_seq_len = static_cast<uint32_t>(S);
  const uint64_t rows = static_cast<uint64_t>(B * S);
  Inputs in;
  in.x = read_f32(dir + "/x", rows * D);
  in.w1 = read_f32(dir + "/w1", static_cast<uint64_t>(D * F));
  in.b1 = read_f32(dir + "/b1", static_cast<uint64_t>(F));
  in.w2 = read_f32(dir + "/w2", static_cast<uint64_t>(F * D));
  in.b2 = read_f32(dir + "/b2", static_cast<uint64_t>(D));
  in.dout = read_f32(dir + "/dout", rows * D);
  cfg.model.activation = activation;
  const FfnResult r = run_training(
      cfg, backend, ModelAlgoConfig::from_config(cfg), in);
  write_f32(dir + "/out", r.out);
  write_f32(dir + "/dx", r.dx);
  write_f32(dir + "/dw1", r.dw1);
  write_f32(dir + "/db1", r.db1);
  write_f32(dir + "/dw2", r.dw2);
  write_f32(dir + "/db2", r.db2);
  return 0;
}

// --- config validation

// ModelAlgoConfig::from_config's error, or "" when it accepts the config.
std::string config_error(const Config &cfg, ModelAlgoConfig *out = nullptr) {
  try {
    const ModelAlgoConfig algo = ModelAlgoConfig::from_config(cfg);
    if (out != nullptr) *out = algo;
    return "";
  } catch (const std::exception &e) {
    return e.what();
  }
}

// The setup error building a training Rig, or "" when it builds.
std::string rig_error(const Config &cfg, DeviceBackend &backend, const ModelAlgoConfig &algo) {
  try {
    Rig rig(cfg, backend, algo, ModelRole::Training);
    return "";
  } catch (const std::exception &e) {
    return e.what();
  }
}

// model_algo.ffn (any former variant, also next to a preset) and
// training.diagnostics.bk_ffn_da still load from YAML (each with a one-time
// deprecation warning in the log) and the factory builds FeedForward.
void check_deprecated_keys(const Config &base, DeviceBackend &backend) {
  const std::string path = (std::filesystem::temp_directory_path() /
                            ("litnice_gelu_ffn_test_" + std::to_string(::getpid()) + ".yaml"))
                               .string();
  for (const std::string preset : {"", "unfused"}) {
    for (const std::string ffn : {"reference", "fused_bias_relu",
                                  "inplace_fused_bias_relu", "fused_linear"}) {
      Config cfg = base;
      cfg.model_algo.preset = preset;
      std::string yaml = config_to_yaml(cfg);
      const std::string algo_key = "model_algo:\n";
      const std::string diag_key = "  diagnostics:\n";
      yaml.insert(yaml.find(algo_key) + algo_key.size(), "  ffn: \"" + ffn + "\"\n");
      yaml.insert(yaml.find(diag_key) + diag_key.size(), "    bk_ffn_da: true\n");
      std::ofstream(path, std::ios::trunc) << yaml;
      const std::string label = "config: deprecated model_algo.ffn " + ffn +
                                (preset.empty() ? "" : " with preset " + preset) +
                                " and diagnostics.bk_ffn_da load";
      try {
        const Config loaded = Config::load_from_file(path);
        ModelAlgoConfig algo;
        const std::string error = config_error(loaded, &algo);
        if (!error.empty()) {
          expect(false, label + " (" + error + ")");
          continue;
        }
        Rig rig(loaded, backend, algo, ModelRole::Training);
        expect(dynamic_cast<FeedForward *>(&rig.ffn()) != nullptr,
               label + ", build FeedForward");
      } catch (const std::exception &e) {
        expect(false, label + " (" + e.what() + ")");
      }
    }
  }
  std::filesystem::remove(path);
}

void check_config(const Config &base, DeviceBackend &backend) {
  Config cfg = base;
  ModelAlgoConfig algo;
  expect(config_error(cfg, &algo).empty() && algo.activation == ActivationKind::Relu,
         "config: model.activation defaults to relu");
  cfg.model.activation = "gelu_tanh";
  expect(config_error(cfg, &algo).empty() && algo.activation == ActivationKind::GeluTanh,
         "config: model.activation gelu_tanh accepted");
  cfg.model.activation = "gelu";
  const std::string unknown = config_error(cfg);
  expect(unknown.find("unsupported model.activation: gelu") != std::string::npos,
         "config: unknown activation rejected (" + unknown + ")");

  check_deprecated_keys(base, backend);

  // model_algo.ffn_linear: gemm by default, fused_linear accepted, unknown
  // names and a preset next to it rejected.
  {
    Config c = base;
    expect(config_error(c, &algo).empty() && algo.ffn_linear == ProjectionKind::Gemm,
           "config: model_algo.ffn_linear defaults to gemm");
    c.model_algo.ffn_linear = "fused_linear";
    expect(config_error(c, &algo).empty() && algo.ffn_linear == ProjectionKind::FusedLinear,
           "config: model_algo.ffn_linear fused_linear accepted");
    c.model_algo.ffn_linear = "fused";
    expect(!config_error(c).empty(), "config: unknown model_algo.ffn_linear rejected");
    c.model_algo.ffn_linear = "fused_linear";
    c.model_algo.preset = "unfused";
    const std::string conflict = config_error(c);
    expect(conflict.find("model_algo.ffn_linear (fused_linear)") != std::string::npos,
           "config: model_algo.ffn_linear next to a preset rejected (" + conflict + ")");
  }

  // Without the bits, fused_linear and the presets using it are refused at
  // setup, naming the option and the bit.
  for (const ActivationKind activation : {ActivationKind::Relu, ActivationKind::GeluTanh}) {
    const uint32_t bits = fused_linear_bits(activation);
    if ((backend.fused_ops() & bits) == bits) continue;
    const std::string missing = (backend.fused_ops() & LITNICE_BACKEND_FUSED_LINEAR) == 0
                                    ? "LITNICE_BACKEND_FUSED_LINEAR;"
                                    : "LITNICE_BACKEND_FUSED_LINEAR_GELU;";
    Config run = base;
    run.precision = Precision::Fp32;
    const std::string what = ModelAlgoConfig::activation_name(activation);
    const std::string error =
        rig_error(run, backend, algo_config(activation, ProjectionKind::FusedLinear));
    expect(error.find("model_algo.ffn_linear fused_linear") != std::string::npos &&
               error.find("needs " + missing) != std::string::npos,
           "setup: " + what + " ffn_linear fused_linear refused without the bit (" + error + ")");
    ModelAlgoConfig preset_algo;
    run.model.activation = what;
    run.model_algo.preset = "portable_fused";
    expect(config_error(run, &preset_algo).empty(), "config: preset portable_fused accepted");
    const std::string preset_error = rig_error(run, backend, preset_algo);
    expect(preset_error.find("model_algo.preset portable_fused needs LITNICE_BACKEND_FUSED_LINEAR") !=
               std::string::npos,
           "setup: " + what + " preset portable_fused refused without the bit (" +
               preset_error + ")");
  }

  cfg.model.activation = "gelu_tanh";
  for (const std::string preset : {"unfused", "portable_fused", "max_fused"}) {
    cfg.model_algo.preset = preset;
    expect(config_error(cfg, &algo).empty() && algo.activation == ActivationKind::GeluTanh,
           "config: preset " + preset + " + gelu_tanh accepted");
    // Build the preset's model where the backend runs it (portable_fused and
    // max_fused need the fused linear bits; max_fused also the BF16 fused
    // attention and BF16 activations).
    const bool max_fused = preset == "max_fused";
    const uint32_t needs =
        (preset == "unfused" ? 0u : fused_linear_bits(ActivationKind::GeluTanh)) |
        (max_fused ? LITNICE_BACKEND_FUSED_CAUSAL_ATTENTION_BF16ACT : 0u);
    if ((backend.fused_ops() & needs) != needs) {
      std::cout << "[SKIP] config: preset " << preset << " model (bits not provided)\n";
      continue;
    }
    Config run = cfg;
    run.precision = max_fused ? Precision::Bf16Mixed : Precision::Fp32;
    Rig rig(run, backend, algo, ModelRole::Training);
    expect(dynamic_cast<FeedForward *>(&rig.ffn()) != nullptr,
           "config: preset " + preset + " + gelu_tanh builds FeedForward");
  }
}

} // namespace

int main(int argc, char **argv) {
  const bool io = (argc == 6 || argc == 7) && std::string(argv[3]) == "--io";
  if (argc != 3 && !io) {
    std::cerr << "usage: " << argv[0] << " <config.yaml> <backend plugin .so>"
              << " [--io <dir> <fp32|bf16_mixed> [relu|gelu_tanh]]\n";
    return 2;
  }
  Config cfg = Config::load_from_file(argv[1]);
  cfg.backend.library = argv[2];
  // One layer; odd sizes off the thread-block multiples, and the GPT-2 width
  // ratio d_ff = 4 d_model.
  cfg.model.n_layers = 1;
  cfg.model.n_heads = 2;
  cfg.model.d_model = 40;
  cfg.model.d_ff = 160;
  cfg.model.vocab_size = 29;
  cfg.model.max_seq_len = 16;
  cfg.training.batch_size = 3;
  cfg.training.train_seq_len = 13;
  cfg.reporting.verbose_init = false;

  std::unique_ptr<DeviceBackend> backend = DeviceBackend::create_instance(cfg);
  if (io) {
    return run_io(cfg, *backend, argv[4], argv[5], argc == 7 ? argv[6] : "gelu_tanh");
  }
  const uint32_t fused = backend->fused_ops();
  std::cout << "FeedForward tests on " << argv[2] << " (LITNICE_BACKEND_FUSED_LINEAR "
            << ((fused & LITNICE_BACKEND_FUSED_LINEAR) != 0 ? "yes" : "no")
            << ", LITNICE_BACKEND_FUSED_LINEAR_GELU "
            << ((fused & LITNICE_BACKEND_FUSED_LINEAR_GELU) != 0 ? "yes" : "no") << ")\n";

  std::vector<Precision> precisions{Precision::Fp32};
  if ((backend->precision_variants() & LITNICE_BACKEND_PRECISION_BF16ACT) != 0) {
    precisions.push_back(Precision::Bf16Mixed);
  } else {
    std::cout << "[SKIP] bf16_mixed (backend has no _bf16act variant)\n";
  }
  for (const Precision precision : precisions) {
    cfg.precision = precision;
    const bool bf16 = precision == Precision::Bf16Mixed;
    const std::string p = bf16 ? "bf16_mixed" : "fp32";
    for (const ActivationKind activation : {ActivationKind::Relu, ActivationKind::GeluTanh}) {
      const std::string label = p + " " + ModelAlgoConfig::activation_name(activation) +
                                ", ffn_linear fused_linear vs gemm";
      const uint32_t bits = fused_linear_bits(activation);
      if ((fused & bits) != bits) {
        std::cout << "[SKIP] " << label << " (bits not provided)\n";
        continue;
      }
      compare_paths(cfg, *backend, activation, label, bf16);
    }
  }

  cfg.precision = Precision::Fp32;
  check_config(cfg, *backend);
  check_arena(cfg, *backend, ActivationKind::GeluTanh, "gelu_tanh",
              {"ffn.h", "ffn.a", "ffn.da"}, {"ffn.h"});
  check_arena(cfg, *backend, ActivationKind::Relu, "relu",
              {"ffn.h", "ffn.da"}, {"ffn.h"});

  std::cout << (g_failures == 0 ? "All FeedForward tests passed.\n"
                                : "FeedForward tests FAILED.\n");
  return g_failures == 0 ? 0 : 1;
}
