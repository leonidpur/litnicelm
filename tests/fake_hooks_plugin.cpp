// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

// A forward-hook plugin for tests/hooks_e2e.sh: appends every call it gets,
// one line each, to the file named by its option `log`. Built as:
//   litnice_hooks_fake          the recorder
//   litnice_hooks_fake_bad_abi  reports ABI version 999 (FAKE_ABI)
//   litnice_hooks_fake_nosym    exports no litnice_hooks_get_api (FAKE_NO_SYMBOL)
// Option `fail_at_pass` = N makes on_pass_begin of pass N fail.
// Option `probe` = 1 logs the gateway's answer to two bad calls instead of
// the call sequence: an unknown op (in create) and a COPY into the residual
// it was handed (at point 0), which the gateway must refuse (read-only).
// Option `dump` = PATH appends, per pass, the last position of points 0 and
// n_layers (copied to the host through the gateway's TO_HOST) and the pass's
// logits to PATH, one JSON object a line, for tests/hooks_dump_check.py.

#include "hooks_plugin_api.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifndef FAKE_ABI
#define FAKE_ABI LITNICE_HOOKS_ABI_VERSION
#endif

namespace {

struct Fake {
  std::ofstream log;
  long fail_at_pass = -1;
  bool probe = false;
  const LitniceCoreGatewayV1 *gateway = nullptr;
  std::ofstream dump;
  uint32_t n_layers = 0;
  uint32_t prompt = 0, pass = 0, n_ids = 0;
  int32_t last_id = 0;
};

std::string hex(const void *data, size_t n) {
  static const char digits[] = "0123456789abcdef";
  std::string out;
  out.reserve(2 * n);
  for (size_t i = 0; i < n; ++i) {
    const unsigned char b = static_cast<const unsigned char *>(data)[i];
    out += digits[b >> 4];
    out += digits[b & 15];
  }
  return out;
}

// The last position of x [B, S, D] (last batch row), copied to the host
// through the gateway, as hex of its raw bytes. 0, or nonzero with err set.
int dump_last(Fake &f, int32_t point, const TensorViewStruct *x, char *err, uint32_t err_len) {
  if (x->ndim != 3 || x->dims[0] < 1 || x->dims[1] < 1) {
    std::snprintf(err, err_len, "dump: point %d: expected [B, S, D]", point);
    return 1;
  }
  const int64_t elem = x->strides_bytes[2];
  if (elem != 4 && elem != 2) {
    std::snprintf(err, err_len, "dump: point %d: D stride %lld", point,
                  static_cast<long long>(elem));
    return 1;
  }
  TensorViewStruct in = *x;
  in.ptr = static_cast<char *>(x->ptr) + (x->dims[0] - 1) * x->strides_bytes[0] +
           (x->dims[1] - 1) * x->strides_bytes[1];
  in.dims[0] = 1;
  in.dims[1] = 1;
  std::vector<unsigned char> host(static_cast<size_t>(x->dims[2] * elem));
  TensorViewStruct out = in;
  out.ptr = host.data();
  out.device_id = 0; // Device::CPU
  out.strides_bytes[2] = elem;
  out.strides_bytes[1] = elem * x->dims[2];
  out.strides_bytes[0] = out.strides_bytes[1];
  if (f.gateway->invoke(f.gateway->ctx, LITNICE_OP_TO_HOST, &in, 1, &out, 1, nullptr, 0, err,
                        err_len) != 0) {
    return 1;
  }
  f.dump << "{\"prompt\": " << f.prompt << ", \"pass\": " << f.pass << ", \"n_ids\": " << f.n_ids
         << ", \"last_id\": " << f.last_id << ", \"point\": " << point
         << ", \"elem_bytes\": " << elem << ", \"hex\": \"" << hex(host.data(), host.size())
         << "\"}\n";
  return 0;
}

// "rc=<rc> <message>" of one gateway call with no params.
std::string probe_call(const LitniceCoreGatewayV1 &g, uint32_t op,
                       const TensorViewStruct *in, uint32_t n_in,
                       TensorViewStruct *out, uint32_t n_out) {
  char err[512] = {};
  const int rc = g.invoke(g.ctx, op, in, n_in, out, n_out, nullptr, 0, err, sizeof(err));
  return "rc=" + std::to_string(rc) + " " + err;
}

Fake &self(void *instance) { return *static_cast<Fake *>(instance); }

void *fake_create(const HooksContextV2 *c, const LitniceCoreGatewayV1 *gw, const HooksOption *o,
                  uint32_t n, char *err, uint32_t err_len) {
  auto *f = new Fake;
  for (uint32_t i = 0; i < n; ++i) {
    if (std::strcmp(o[i].key, "log") == 0) {
      f->log.open(o[i].value, std::ios::app);
    } else if (std::strcmp(o[i].key, "fail_at_pass") == 0) {
      f->fail_at_pass = std::stol(o[i].value);
    } else if (std::strcmp(o[i].key, "probe") == 0) {
      f->probe = std::strcmp(o[i].value, "1") == 0;
    } else if (std::strcmp(o[i].key, "dump") == 0) {
      f->dump.open(o[i].value, std::ios::app);
    } else {
      std::snprintf(err, err_len, "unknown option %s", o[i].key);
      delete f;
      return nullptr;
    }
  }
  f->gateway = gw;
  f->n_layers = c->n_layers;
  if (f->probe) {
    f->log << "probe unknown op: " << probe_call(*gw, 99, nullptr, 0, nullptr, 0) << "\n";
    return f;
  }
  f->log << "create d_model=" << c->d_model << " n_layers=" << c->n_layers
         << " context=" << c->trained_context << " command=" << c->command
         << " max_new=" << c->max_new << " kv_cache=" << c->kv_cache << "\n";
  f->log << "plugin path=" << c->plugin_path << " sha256=" << c->plugin_sha256 << "\n";
  f->log << "prompts n=" << c->n_prompts << " tokens=";
  for (uint32_t i = 0; i < c->n_prompts; ++i) {
    f->log << (i ? "," : "") << c->prompt_tokens[i];
  }
  f->log << "\n";
  return f;
}

int fake_pass_begin(void *instance, uint32_t prompt, uint32_t pass, const int32_t *ids,
                    uint32_t n_ids, char *err, uint32_t err_len) {
  Fake &f = self(instance);
  f.prompt = prompt;
  f.pass = pass;
  f.n_ids = n_ids;
  f.last_id = n_ids ? ids[n_ids - 1] : -1;
  if (static_cast<long>(pass) == f.fail_at_pass) {
    std::snprintf(err, err_len, "fake failure at pass %u", pass);
    return 1;
  }
  f.log << "begin prompt=" << prompt << " pass=" << pass << " n_ids=" << n_ids << "\n";
  return 0;
}

int fake_after_residual(void *instance, int32_t point, const TensorViewStruct *x,
                        char *err, uint32_t err_len) {
  Fake &f = self(instance);
  if (f.dump.is_open() && (point == 0 || point == static_cast<int32_t>(f.n_layers)) &&
      dump_last(f, point, x, err, err_len) != 0) {
    return 1;
  }
  if (f.probe) {
    if (point == 0) {
      TensorViewStruct dst = *x;
      f.log << "probe write residual: "
            << probe_call(*f.gateway, LITNICE_OP_COPY, x, 1, &dst, 1) << "\n";
    }
    return 0;
  }
  self(instance).log << "point " << point << " S=" << x->dims[1] << "\n";
  return 0;
}

int fake_pass_end(void *instance, const float *logits, uint32_t n_vocab, char *, uint32_t) {
  Fake &f = self(instance);
  if (f.dump.is_open()) {
    f.dump << "{\"prompt\": " << f.prompt << ", \"pass\": " << f.pass
           << ", \"logits\": \"" << hex(logits, sizeof(float) * n_vocab) << "\"}\n";
  }
  f.log << "end n_vocab=" << n_vocab << "\n";
  return 0;
}

int fake_finish(void *instance, char *, uint32_t) {
  self(instance).log << "finish\n";
  return 0;
}

void fake_destroy(void *instance) {
  self(instance).log << "destroy\n";
  delete static_cast<Fake *>(instance);
}

const HooksPluginApiV2 kApi = {FAKE_ABI,        "fake",           fake_create,
                               fake_pass_begin, fake_after_residual, fake_pass_end,
                               fake_finish,     fake_destroy};

} // namespace

#ifndef FAKE_NO_SYMBOL
extern "C" const HooksPluginApiV2 *litnice_hooks_get_api() { return &kApi; }
#else
extern "C" const HooksPluginApiV2 *litnice_hooks_get_api_renamed() { return &kApi; }
#endif
