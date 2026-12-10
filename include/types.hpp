// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <litnicelm_utils/device.hpp>

struct TrainingConfig {
  struct DiagnosticsConfig {
    bool fw_after_forward_logits;
    bool fw_after_loss_scalar;
    bool fw_after_logits_targets_backward;
    bool fw_after_cross_entropy_backward;
    bool on_nonfinite_grad_norm_original_dlogits;
    bool on_nonfinite_grad_norm_replay;
    bool bk_transformer_dlogits;
    bool bk_transformer_d_lm_w;
    bool bk_transformer_d_xn;
    bool bk_transformer_d_xlast;
    bool bk_transformer_d_lnf_g;
    bool bk_transformer_d_lnf_b;
    bool bk_transformer_layer_d_prev;
    bool bk_transformer_d_cur_before_embeddings;
    bool bk_transformer_d_tok;
    bool bk_transformer_d_pos;
    bool bk_layer_dln2_after_ffn;
    bool bk_layer_dy_ln2;
    bool bk_layer_dln2_gamma;
    bool bk_layer_dln2_beta;
    bool bk_layer_dy_total;
    bool bk_layer_dln1_after_attn;
    bool bk_layer_dx_ln1;
    bool bk_layer_dln1_gamma;
    bool bk_layer_dln1_beta;
    bool bk_layer_dx;
    bool bk_ffn_dW2;
    bool bk_ffn_db2;
    bool bk_ffn_dh;
    bool bk_ffn_dW1;
    bool bk_ffn_db1;
    bool bk_ffn_dx;
    bool bk_attn_dWo;
    bool bk_attn_dbo;
    bool bk_attn_dcontext;
    bool bk_attn_dweights;
    bool bk_attn_dVh;
    bool bk_attn_dscores_softmax_backward;
    bool bk_attn_dscores_masked;
    bool bk_attn_dQh;
    bool bk_attn_dKh;
    bool bk_attn_dx;
    bool bk_attn_dWqkv;
    bool bk_attn_dbqkv;
  };

  float learning_rate;
  float beta1;
  float beta2;
  float eps;
  float weight_decay;
  bool incremental;
  bool dry_run;
  uint32_t num_epochs_train;
  uint32_t num_epochs_dry_run;
  uint32_t save_interval_epochs;
  float grad_clip;
  uint32_t train_seq_len;
  uint32_t window_stride;
  uint32_t batch_size;
  float target_loss;
  float min_delta;
  uint32_t patience_epochs;
  uint32_t min_epochs;
  bool stop_on_nonfinite_loss;
  // Share of the dataset held out for validation (0: none), taken as one
  // chunk of validation_chunk_tokens in every round(1 / fraction).
  float validation_fraction = 0.0f;
  uint64_t validation_chunk_tokens = 16384;
  // Validate after every N-th epoch and after the last one.
  uint32_t validation_every_epochs = 1;
  // Learning-rate schedule: "constant", or "cosine" (linear warmup over
  // warmup_steps, then cosine decay to learning_rate * min_lr_ratio at the
  // last planned step).
  std::string lr_schedule = "constant";
  uint64_t warmup_steps = 0;
  float min_lr_ratio = 0.1f;
  // Batches whose mean gradient makes one optimizer step (1: one per batch).
  uint32_t batches_per_step = 1;
  // A checkpoint whose weights start a fresh run (empty: none): the model
  // and tokenizer must match it; AdamW state, step, epoch, LR schedule and
  // convergence monitor start fresh. Resuming this run's own latest
  // checkpoint (incremental) takes precedence.
  std::string init_from;
  DiagnosticsConfig diagnostics;
};

struct PathsConfig {
  std::string model_file_latest;
  std::string model_file_best;
  std::string journal_file;
};

struct BackendConfig {
  std::string library;
};

struct TokenizerConfig {
  std::string type;
  uint32_t target_vocab_size;
  std::string bpe_corpus_file;
  std::string bpe_artifacts_dir;
  std::string bpe_vocab_file;
  std::string bpe_merges_file;
  std::string inter_file_boundary;
  bool run_validation;
  int32_t bpe_validation_num_threads;
  uint32_t bpe_validation_sample_rate;
};

struct TokenizationConfig {
  std::string input_corpus;
  std::string output_binary;
  uint32_t chunk_size_mb;
};

struct InferenceConfig {
  std::string prompt;
  uint32_t max_new;
  float temp;
  uint32_t top_k;
  float top_p;
  uint32_t seed;
  // Log the smallest top-1 minus top-2 probability over the generated tokens.
  bool report_margin = false;
  // Keep each layer's K and V: the prompt is processed once (prefill), then
  // one token per step (decode). false recomputes the whole window per token.
  bool kv_cache = true;
};

struct LoggingConfig {
  bool show_bpe;
  bool show_train;
  bool show_inference;
  int32_t report_every_n_steps;
  uint32_t epoch_report_every;
  bool profile_backend_ops = false;
  uint32_t profile_backend_skip_batches = 0;
  uint32_t profile_backend_steps = 1;
  // Optimizer steps excluded from the [SteadyState] batch timing; 0 = off.
  uint32_t steady_state_warmup_steps = 0;
};

struct ReportingConfig {
  std::vector<int32_t> verbose_epoch_index;
  bool verbose_init;
};

struct ModelConfig {
  uint32_t n_layers;
  uint32_t n_heads;
  uint32_t d_model;
  uint32_t d_ff;
  // The model's vocab size: the loaded tokenizer's actual size, set by
  // with_tokenizer_vocab_size(). Until then it holds tokenizer.target_vocab_size.
  uint32_t vocab_size;
  uint32_t max_seq_len;
  // The FFN activation: relu, or gelu_tanh (GELU in tanh form, Hugging Face
  // gelu_new).
  std::string activation = "relu";
};

struct MemoryConfig {
  uint64_t alignment_bytes;
};

struct ModelAlgoRuntimeConfig {
  // unfused, portable_fused or max_fused; empty: attention and projections
  // below choose. (model_algo.ffn is deprecated and ignored: the FFN is
  // chosen by model.activation.)
  std::string preset;
  std::string attention = "unfused";
  std::string position_encoding = "learned";
  // The attention QKV and output projections: gemm or fused_linear.
  std::string projections = "gemm";
  // The final norm and LM head: unfused.
  std::string output_head = "unfused";
  // Guard regions and saved-state checks around attention slices; slow.
  bool debug_guards = false;
};

// Experiment-tracking plugins. Without `sinks`, the journal plugin is loaded
// with paths.journal_file (the pre-plugin behavior).
struct TrackingConfig {
  std::vector<std::string> sinks;
  // Also emit train_loss every N optimizer steps (0: per epoch only).
  uint32_t metrics_every_n_steps = 0;
  // tracking.<sink>.<option> keys, stored as {"<sink>.<option>", value}.
  std::vector<std::pair<std::string, std::string>> options;
};

// Model-card settings for `litnicelm export` (YAML section `export:`). The
// defaults are the repository's licence. license_name and license_link are
// written to the card only when license is "other", as Hugging Face expects.
struct ExportConfig {
  std::string license = "other";
  std::string license_name = "polyform-noncommercial-1.0.0";
  std::string license_link = "https://github.com/leonidpur/litnicelm/blob/main/LICENSE";

  bool is_default() const {
    const ExportConfig d{};
    return license == d.license && license_name == d.license_name &&
           license_link == d.license_link;
  }
};

struct Command;

// The precision preset (top-level config key `precision`); the dtypes it
// gives each kind of tensor live in PrecisionPolicy.
enum class Precision : uint8_t { Fp32, Bf16Mixed };

struct Config {
  std::string conf_version;
  uint32_t transformer_layers;
  uint64_t parameter_bytes;
  uint64_t optimizer_bytes;
  uint32_t arena_alignment;
  uint64_t max_steps;
  Precision precision = Precision::Fp32;
  ModelConfig model;
  ModelAlgoRuntimeConfig model_algo;
  MemoryConfig memory;
  PathsConfig paths;
  BackendConfig backend;
  TokenizerConfig tokenizer;
  TokenizationConfig tokenization;
  TrainingConfig training;
  InferenceConfig inference;
  LoggingConfig logging;
  ReportingConfig reporting;
  TrackingConfig tracking;
  ExportConfig export_card;

  static Config load_from_file(const std::string &path);
  void apply_env_overrides(const std::string &prefix);
  std::string apply_command_overrides(const Command &cmd);
  void validate_base() const;
  void validate() const;
};

struct RuntimeFlags {
  struct ProbeFlags {
    bool embeddings;
    bool output_head;
    bool loss;
    bool backward;
    bool attention;
    bool ffn;
    bool layernorm;
  } probe;
  bool logit;
  uint32_t epoch_report_every;
};

struct Command {
  enum class Target {
    TRAIN,
    DRY_RUN,
    TOKENIZER_TRAINING,
    TOKENIZE,
    INFER,
    INSPECT,
    INFERLOOP,
    INFER_BATCH,
    EXPORT,
    LIST_VARIANTS,  // needs no config
  };

  Target target;
  std::string config_path;
  // --log-config: logging configuration file (empty: LITNICELM_LOG_CONFIG,
  // then ./conf/logging.yaml).
  std::string log_config_path;

  uint32_t train_seq_len_override;
  uint32_t batch_size_override;
  bool has_incremental_override;
  bool incremental_override;
  RuntimeFlags runtime_flags;
  uint32_t num_epochs_override;
  // Stop after this epoch (0: run the plan to its end); the LR schedule
  // still spans the whole plan, as in a run interrupted there.
  uint32_t stop_after_epoch;
  // --resave_checkpoint: resume, write the restored state to this path and
  // train nothing (empty: train as usual).
  std::string resave_checkpoint_path;

  // export: output directory, and a checkpoint to export instead of
  // paths.model_file_best (empty: the best checkpoint).
  std::string export_out_dir;
  std::string export_checkpoint;

  bool has_prompt_override;
  std::string prompt;
  bool has_max_new_override;
  uint32_t max_new_override;
  bool has_temp_override;
  float temp_override;
  bool has_top_k_override;
  uint32_t top_k_override;
  bool has_top_p_override;
  float top_p_override;
  bool has_seed_override;
  uint32_t seed_override;

  // infer_batch: prompts file (one prompt per line, with the escapes \n
  // \r \t and \\ ), output file (one continuation per line, same escapes), and
  // a stop text: generation ends where the continuation first contains it
  // (empty: run to max_new).
  std::string batch_prompts_file;
  std::string batch_out_file;
  std::string batch_stop;
};
