// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#include "transformer.hpp"
#include "tensor_contracts.hpp"
#include "tensor_probe.hpp"
#include "training_diagnostics_controller.hpp"
#include <litnicelm_utils/checks.hpp>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

Transformer::Transformer(const Config &cfg,
                         const ModelAlgoFactory &algo,
                         TensorStore &tensor_store,
                         GradientStore *gradient_store, const Ops &ops)
    : cfg_(cfg),
      positionEncoding_(algo.create_position_encoding(cfg)),
      tensorStore_(tensor_store),
      gradientStore_(gradient_store),
      ops_(ops),
      outputHead_(algo.create_output_head(cfg_, tensorStore_, gradientStore_,
                                          ops_)) {
  layers_.reserve(cfg_.model.n_layers);
  for (uint32_t i = 0; i < cfg_.model.n_layers; ++i) {
    layers_.emplace_back(static_cast<int>(i), cfg_, tensorStore_,
                         gradientStore_, ops_, algo, *positionEncoding_);
  }
  positionEncoding_->bind(tensorStore_, gradientStore_, ops_);
  check_contract();
}

void Transformer::set_observer(ITrainingObserver *observer) {
  observer_ = observer;
  for (auto &layer : layers_) {
    layer.set_observer(observer);
  }
  outputHead_->set_observer(observer);
}

void Transformer::set_diagnostics(TrainingDiagnosticsController *diagnostics) {
  diagnostics_ = diagnostics;
  for (auto &layer : layers_) {
    layer.set_diagnostics(diagnostics);
  }
  outputHead_->set_diagnostics(diagnostics);
  positionEncoding_->set_diagnostics(diagnostics);
}

void Transformer::set_forward_hooks(IForwardHooks *hooks) {
  checker().check(CheckKind::Contract,
                  hooks == nullptr || gradientStore_ == nullptr, "Transformer",
                  "forward hooks are for inference only (model has a gradient store)");
  hooks_ = hooks;
}

void Transformer::check_contract() const {
  const int64_t model_dim = static_cast<int64_t>(cfg_.model.d_model);
  const int64_t vocab_size =
      static_cast<int64_t>(cfg_.model.vocab_size);

  const TensorView &tok_emb = tensorStore_.param_tok_embedding();

  TensorContracts::check_transformer_embedding_params(
      tok_emb, model_dim, vocab_size, "Transformer");
}

void Transformer::forward(const TensorView &ids, TensorView &logits,
                          TensorView *last_hidden, int64_t first_position) {
  observer_->on_forward_start();
  const int64_t vocab_size = static_cast<int64_t>(cfg_.model.vocab_size);
  const int64_t max_seq_len = static_cast<int64_t>(cfg_.model.max_seq_len);
  const TensorContracts::BatchSeqDims dims =
      TensorContracts::check_ids_bs(ids, max_seq_len, "Transformer");
  const int64_t batch_size = dims.batch_size;
  const int64_t seq_len = dims.seq_len;
  if (hooks_ != nullptr) {
    checker().check(CheckKind::Contract, first_position == 0, "Transformer",
                    "forward hooks need a full-prompt forward (first_position 0)");
  }
  TensorContracts::check_logits_bsv(logits, batch_size, seq_len,
                                    vocab_size, "Transformer", "logits");

  const TensorView &tok_emb = tensorStore_.param_tok_embedding();

  TensorView X = tensorStore_.temp_tr_X(batch_size, seq_len);

  ops_.embedding_lookup(tok_emb, ids, X);
  positionEncoding_->apply_to_input(X, first_position);
  cache_x0_ = X;
  if (hooks_ != nullptr) {
    hooks_->after_residual(0, X);
  }

  TensorView report_Y = tensorStore_.temp_tr_Y(batch_size, seq_len);
  observer_->init_tensors_xy_ready(X, report_Y, tok_emb);

  for (size_t l = 0; l < layers_.size(); ++l) {
    TensorView Y = tensorStore_.temp_layer_hidden(static_cast<int>(l),
                                                    batch_size, seq_len);
    observer_->on_layer_start(static_cast<int>(l));
    layers_[l].forward(X, Y, first_position);
    observer_->on_layer_end(static_cast<int>(l));
    if (hooks_ != nullptr) {
      hooks_->after_residual(static_cast<int>(l) + 1, Y);
    }
    X = Y;
  }

  outputHead_->forward(X, logits, last_hidden);
  observer_->on_forward_end();
  // Inference builds the model without diagnostics (nullptr).
  if (diagnostics_ != nullptr) {
    diagnostics_->after_forward(logits);
  }
}

void Transformer::backward(const TensorView &ids, const TensorView &dlogits,
                           const RuntimeFlags::ProbeFlags &probe) {
  observer_->on_backward_start();
  const Checker &c = checker();
  c.check(CheckKind::Contract, ids.device() == dlogits.device(), "Transformer",
          "ids/dlogits device mismatch");

  const int64_t max_seq_len = static_cast<int64_t>(cfg_.model.max_seq_len);
  const TensorContracts::BatchSeqDims dims =
      TensorContracts::check_ids_bs(ids, max_seq_len, "Transformer");
  const int64_t batch_size = dims.batch_size;
  const int64_t seq_len = dims.seq_len;
  const int64_t vocab_size = static_cast<int64_t>(cfg_.model.vocab_size);

  const TensorView &tok_emb = tensorStore_.param_tok_embedding();

  TensorContracts::check_logits_bsv(dlogits, batch_size, seq_len,
                                    vocab_size, "Transformer", "dlogits");

  (void)probe;

  TensorView d_xlast = tensorStore_.temp_bw_d_xlast(batch_size, seq_len);
  outputHead_->backward(dlogits, d_xlast);

  TensorView d_cur = d_xlast;
  for (int l = static_cast<int>(layers_.size()) - 1; l >= 0; --l) {
    observer_->on_layer_start(l);
    TensorView d_prev = tensorStore_.temp_layer_bw_d_prev(l, batch_size, seq_len);
    layers_[static_cast<size_t>(l)].backward(d_cur, d_prev);
    observer_->on_layer_end(l);
    diagnostics_->bk_transformer_layer_d_prev(l, d_prev);
    d_cur = d_prev;
  }

  TensorView d_tok = gradientStore_->grad_for_param(tok_emb);
  diagnostics_->bk_transformer_d_cur_before_embeddings(d_cur);
  ops_.accumulate_embedding_grads(ids, d_cur, d_tok);
  diagnostics_->bk_transformer_d_tok(d_tok);
  positionEncoding_->backward_input(d_cur);

  if (probe.embeddings) {
    TensorProbe::log_tensor("embeddings", "tok_embedding", tok_emb);
    TensorProbe::log_tensor("embeddings", "tok_embedding.grad", d_tok);
    positionEncoding_->report_probes();
  }
  observer_->on_backward_end();
}
