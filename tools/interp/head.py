# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""The model's output head from a `litnicelm export` directory:
logits = LayerNorm(x; ln_f.weight, ln_f.bias, eps) @ lm_head.weight.T,
as the engine computes it (biased variance, no lm_head bias, untied).
Computed in float64.
"""

import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file


class ExportError(ValueError):
    pass


class OutputHead:
    def __init__(self, gamma, beta, weight, eps):
        self.gamma = np.asarray(gamma, np.float64)
        self.beta = np.asarray(beta, np.float64)
        self.weight = np.asarray(weight, np.float64)  # [vocab, d_model]
        self.eps = float(eps)

    @classmethod
    def from_export(cls, export_dir):
        export_dir = Path(export_dir)
        cfg = json.loads((export_dir / "config.json").read_text())
        if cfg.get("lm_head_bias", False) or cfg.get("tie_word_embeddings", False):
            raise ExportError(f"{export_dir}: lm_head_bias / tie_word_embeddings set; "
                              "this head has neither")
        w = load_file(str(export_dir / "model.safetensors"))
        head = cls(w["transformer.ln_f.weight"], w["transformer.ln_f.bias"],
                   w["lm_head.weight"], cfg["layer_norm_epsilon"])
        head.config = cfg
        return head

    @property
    def d_model(self):
        return self.weight.shape[1]

    @property
    def vocab_size(self):
        return self.weight.shape[0]

    def normed(self, x):
        x = np.asarray(x, np.float64)
        mean = x.mean(-1, keepdims=True)
        var = ((x - mean) ** 2).mean(-1, keepdims=True)
        return (x - mean) / np.sqrt(var + self.eps) * self.gamma + self.beta

    def logits(self, x):
        """x [..., d_model] -> logits [..., vocab] (float64)."""
        return self.normed(x) @ self.weight.T


def log_softmax(logits):
    m = logits.max(-1, keepdims=True)
    z = logits - m
    return z - np.log(np.exp(z).sum(-1, keepdims=True))
