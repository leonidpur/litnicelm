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

#include "hooks_plugin_api.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

#ifndef FAKE_ABI
#define FAKE_ABI LITNICE_HOOKS_ABI_VERSION
#endif

namespace {

struct Fake {
  std::ofstream log;
  long fail_at_pass = -1;
  bool probe = false;
  const LitniceCoreGatewayV1 *gateway = nullptr;
};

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
    } else {
      std::snprintf(err, err_len, "unknown option %s", o[i].key);
      delete f;
      return nullptr;
    }
  }
  f->gateway = gw;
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

int fake_pass_begin(void *instance, uint32_t prompt, uint32_t pass, const int32_t *,
                    uint32_t n_ids, char *err, uint32_t err_len) {
  Fake &f = self(instance);
  if (static_cast<long>(pass) == f.fail_at_pass) {
    std::snprintf(err, err_len, "fake failure at pass %u", pass);
    return 1;
  }
  f.log << "begin prompt=" << prompt << " pass=" << pass << " n_ids=" << n_ids << "\n";
  return 0;
}

int fake_after_residual(void *instance, int32_t point, const TensorViewStruct *x,
                        char *, uint32_t) {
  Fake &f = self(instance);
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

int fake_pass_end(void *instance, const float *, uint32_t n_vocab, char *, uint32_t) {
  self(instance).log << "end n_vocab=" << n_vocab << "\n";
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
