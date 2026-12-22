// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// C ABI between the core's HookPluginHost and forward-hook plugins
// (docs/HOOKS.md). A plugin is a shared library exporting
// litnice_hooks_get_api(). It is loaded only by `infer` and `infer_batch`
// with --hooks, never in training, and sees the residual stream read-only.
//
// Calls per prompt: on_pass_begin, then after_residual for points
// 0..n_layers, then on_pass_end, once per forward pass. Pass 0 is the
// full-prompt forward (positions 0..n_ids-1); passes > 0 are the later
// generation steps of the same prompt (a KV-cached decode step or a full
// window, as the run is configured). finish() follows the last prompt of a
// run that completed; destroy() always comes last.
//
// Every int-returning function returns 0 on success, or nonzero with a
// NUL-terminated message in err (at most err_len bytes). Nothing may throw
// across the ABI.

#include <stdint.h>

#include "litnice_core_gateway.h"
#include "litnicelm_utils/tensor_view_struct.h"

#ifdef __cplusplus
extern "C" {
#endif

// 2: HooksContextV2 adds plugin_path and plugin_sha256 (the plugin's own
// provenance) and the run's prompt lengths (n_prompts, prompt_tokens); the
// API table is HooksPluginApiV2. Version 1 is not served.
#define LITNICE_HOOKS_ABI_VERSION 2u

// One entry of the --hooks_config file, read by the core as flat YAML.
typedef struct HooksOption {
  const char *key;
  const char *value;
} HooksOption;

// Read-only facts about the run, valid until destroy. Strings are
// NUL-terminated, "" when absent; sha256 values are lowercase hex.
typedef struct HooksContextV2 {
  uint32_t d_model;
  uint32_t n_layers;
  uint32_t vocab_size;
  uint32_t trained_context;   // prompts longer than this are refused
  uint32_t activation_dtype;  // a DType value: F32 or BF16
  const char *precision;      // "fp32" | "bf16_mixed"
  const char *position_encoding;
  const char *command;        // "infer" | "infer_batch"
  uint32_t max_new;
  uint32_t kv_cache;          // 0 or 1
  const char *prompts_file;   // infer_batch only
  const char *work_root;
  const char *config_path;
  const char *config_sha256;
  const char *checkpoint_path;
  const char *checkpoint_sha256;
  const char *binary_path;
  const char *binary_sha256;
  const char *backend_path;   // "" for an in-process backend
  const char *backend_sha256;
  const char *const *vocab;   // vocab_size token strings
  const char *plugin_path;    // this plugin's library, as given to --hooks
  const char *plugin_sha256;
  // The run's prompts, known before the first one runs: one for infer, the
  // prompts file's lines for infer_batch; each prompt's token count.
  uint32_t n_prompts;
  const uint32_t *prompt_tokens;
} HooksContextV2;

typedef struct HooksPluginApiV2 {
  uint32_t abi_version;
  const char *name;
  // An instance, or null with a message in err. gateway: the core's backend
  // (include/litnice_core_gateway.h), valid until destroy; the plugin has no
  // backend code of its own.
  void *(*create)(const HooksContextV2 *context, const LitniceCoreGatewayV1 *gateway,
                  const HooksOption *options, uint32_t n_options, char *err,
                  uint32_t err_len);
  // ids: the whole sequence so far (prompt plus generated tokens), on the
  // host, valid during the call. prompt_index counts prompts from 0.
  int (*on_pass_begin)(void *instance, uint32_t prompt_index, uint32_t pass,
                       const int32_t *ids, uint32_t n_ids, char *err,
                       uint32_t err_len);
  // x: the residual stream [B, S, D] in the activation dtype, on the device,
  // read-only and valid during the call. Point 0: after the token embedding
  // and learned positions (rope acts inside attention); point l+1: after
  // block l. Every point comes before the final LayerNorm.
  int (*after_residual)(void *instance, int32_t point, const TensorViewStruct *x,
                        char *err, uint32_t err_len);
  // The F32 logits of the next token (the pass's last position), on the host.
  int (*on_pass_end)(void *instance, const float *logits, uint32_t n_vocab,
                     char *err, uint32_t err_len);
  // The run completed: write final outputs. Not called after an error.
  int (*finish)(void *instance, char *err, uint32_t err_len);
  void (*destroy)(void *instance);
} HooksPluginApiV2;

typedef const HooksPluginApiV2 *(*HooksGetApiFn)(void);

#ifdef __cplusplus
}
#endif
