# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""Hand-made hook-run and export directories for the interp unit tests."""

import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

D, V, N_LAYERS = 4, 6, 2
SHA = "ab" * 32


def write_export(path, sha=SHA, seed=0):
    rng = np.random.default_rng(seed)
    path = Path(path)
    path.mkdir(parents=True)
    w = {"transformer.ln_f.weight": rng.normal(1, 0.1, D).astype(np.float32),
         "transformer.ln_f.bias": rng.normal(0, 0.1, D).astype(np.float32),
         "lm_head.weight": rng.normal(0, 1, (V, D)).astype(np.float32)}
    save_file(w, str(path / "model.safetensors"))
    cfg = {"vocab_size": V, "n_embd": D, "n_layer": N_LAYERS, "layer_norm_epsilon": 1e-5,
           "tie_word_embeddings": False, "lm_head_bias": False}
    if sha is not None:
        cfg["litnicelm_source"] = {"checkpoint_sha256": sha, "epoch": 1, "step": 2}
    (path / "config.json").write_text(json.dumps(cfg))
    return w


def head_logits(w, x):
    """The reference head, written out independently of interp.head."""
    x = np.asarray(x, np.float64)
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)  # numpy var is the biased variance
    y = (x - mu) / np.sqrt(var + 1e-5) * w["transformer.ln_f.weight"] + w["transformer.ln_f.bias"]
    return y @ w["lm_head.weight"].astype(np.float64).T


def write_run(path, w, lengths=(1, 3), positions="all", points=(0, 1, 2), precision="fp32",
              sha=SHA, seed=1, engine_shift=0.0):
    """A v2 hook run over prompts of the given lengths; the engine's top_k is
    the reference head at point N_LAYERS, last position (+ engine_shift)."""
    rng = np.random.default_rng(seed)
    path = Path(path)
    path.mkdir(parents=True)
    rows, prompts, at = [], [], 0
    for i, n in enumerate(lengths):
        pos = list(range(n)) if positions == "all" else [n - 1]
        data = rng.normal(0, 1, (len(pos), len(points), D)).astype(np.float32)
        rows.append(data)
        top = []
        if N_LAYERS in points and n - 1 in pos:
            lg = head_logits(w, data[pos.index(n - 1), list(points).index(N_LAYERS)]) + engine_shift
            p = np.exp(lg - lg.max()) / np.exp(lg - lg.max()).sum()
            top = [{"id": int(t), "token": f"t{t}", "logit": float(np.float32(lg[t])),
                    "prob": float(p[t])} for t in np.argsort(-lg, kind="stable")]
        prompts.append({"index": i, "n_tokens": n, "ids": [(i + k) % V for k in range(n)],
                        "row_offset": at, "n_rows": len(pos), "positions_abs": pos,
                        "top_k_position": n - 1, "top_k": top})
        at += len(pos)
    data = np.concatenate(rows) if rows else np.zeros((0, len(points), D), np.float32)
    data.astype("<f4").tofile(path / "hook_run.f32")
    meta = {"format": "litnicelm-hook-run-v2",
            "producer": {"kind": "hook_run_output", "plugin": "interp"},
            "data": {"file": "hook_run.f32", "dtype": "float32", "byte_order": "little",
                     "layout": "rows", "shape": [at, len(points), D], "bytes": data.nbytes},
            "vocab": "vocab.json", "points": list(points), "positions": positions,
            "model": {"d_model": D, "n_layers": N_LAYERS, "vocab_size": V,
                      "position_encoding": "rope", "precision": precision,
                      "activation_dtype": "f32" if precision == "fp32" else "bf16"},
            "provenance": {"checkpoint": {"path": "x.ckpt", "sha256": sha}},
            "prompts": prompts}
    (path / "hook_run.json").write_text(json.dumps(meta))
    (path / "vocab.json").write_text(json.dumps([f"t{t}" for t in range(V)]))
    return data
