# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""Checks for tests/hooks_e2e.sh (docs/HOOKS.md), standard library only.

  base DIR EXPORT PRECISION   (b) point n_layers -> ln_f + lm_head gives the
                              engine's logits over the whole vocabulary: the
                              guard that point n is the pre-LN_f hidden the
                              host reads from temp_layer_hidden; every point
                              differs from the others (no shared buffer);
                              (e) point 0 = embedding (+ learned positions);
                              the v2 layout: format, data size, row offsets,
                              vocab.json, producer
  same DIR_A DIR_B            hook_run.f32 and logits byte-identical

Exit 1 with a message on the first failed check.
"""

import array
import json
import math
import os
import struct
import sys


def fail(msg):
    sys.exit("FAIL: " + msg)


def load_capture(d):
    m = json.load(open(os.path.join(d, "hook_run.json")))
    if m["format"] != "litnicelm-hook-run-v2":
        fail(f"{d}: format {m['format']}")
    data = array.array("f")
    with open(os.path.join(d, m["data"]["file"]), "rb") as f:
        data.frombytes(f.read())
    n_rows, n_l, dm = m["data"]["shape"]
    if len(data) != n_rows * n_l * dm or len(data) * 4 != m["data"]["bytes"]:
        fail(f"{d}: hook_run.f32 has {len(data)} floats, shape {m['data']['shape']}, "
             f"bytes {m['data']['bytes']}")
    at = 0
    for rec in m["prompts"]:
        if rec["row_offset"] != at or rec["n_rows"] != len(rec["positions_abs"]):
            fail(f"{d}: prompt {rec['index']} rows {rec['row_offset']}+{rec['n_rows']}")
        at += rec["n_rows"]
    if at != n_rows:
        fail(f"{d}: prompts cover {at} of {n_rows} rows")
    return m, data


def vec(m, data, prompt, layer_index, pos_index):
    _, n_l, dm = m["data"]["shape"]
    row = m["prompts"][prompt]["row_offset"] + pos_index
    at = (row * n_l + layer_index) * dm
    return data[at:at + dm]


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        blob = f.read()
    out = {}
    for name, t in header.items():
        if name == "__metadata__":
            continue
        if t["dtype"] != "F32":
            fail(f"{name}: dtype {t['dtype']}")
        a = array.array("f")
        a.frombytes(blob[t["data_offsets"][0]:t["data_offsets"][1]])
        out[name] = (t["shape"], a)
    return out


def row(tensor, r):
    shape, a = tensor
    d = shape[1]
    return a[r * d:(r + 1) * d]


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def check_base(d, export_dir, precision):
    m, data = load_capture(d)
    w = load_safetensors(os.path.join(export_dir, "model.safetensors"))
    cfg = json.load(open(os.path.join(export_dir, "config.json")))
    eps = cfg["layer_norm_epsilon"]
    layers = m["points"]
    n_layers = m["model"]["n_layers"]
    vocab = m["model"]["vocab_size"]
    if layers[-1] != n_layers or layers[0] != 0:
        fail("base capture must include layers 0 and n_layers")
    tokens = json.load(open(os.path.join(d, m["vocab"])))
    if len(tokens) != vocab:
        fail(f"vocab.json has {len(tokens)} tokens, expected {vocab}")
    prod = m["producer"]
    if prod["kind"] != "hook_run_output" or prod["plugin"] != "interp" or \
            len(prod["plugin_sha256"]) != 64 or prod["options"].get("layers") != "all":
        fail(f"producer: {prod}")
    gamma = w["transformer.ln_f.weight"][1]
    beta = w["transformer.ln_f.bias"][1]
    head = w["lm_head.weight"]
    bf16 = precision == "bf16_mixed"
    worst_b = 0.0
    worst_e = 0.0
    for p, rec in enumerate(m["prompts"]):
        # (b) point n_layers, last position -> ln_f + lm_head
        if rec["top_k_position"] != rec["n_tokens"] - 1:
            fail(f"prompt {p}: top_k_position {rec['top_k_position']}")
        if any(tokens[t["id"]] != t["token"] for t in rec["top_k"]):
            fail(f"prompt {p}: top_k tokens differ from vocab.json")
        last_pos = rec["positions_abs"].index(rec["top_k_position"])
        x = vec(m, data, p, len(layers) - 1, last_pos)
        dm = len(x)
        mean = sum(x) / dm
        var = sum((v - mean) ** 2 for v in x) / dm
        xn = [(v - mean) / math.sqrt(var + eps) * gamma[i] + beta[i]
              for i, v in enumerate(x)]
        logits = [sum(a * b for a, b in zip(xn, row(head, t))) for t in range(vocab)]
        engine = {t["id"]: t["logit"] for t in rec["top_k"]}
        if len(engine) != vocab:
            fail(f"prompt {p}: hook_run.json has {len(engine)} logits, expected all {vocab}")
        scale = max(abs(v) for v in logits)
        diff = max(abs(logits[t] - engine[t]) for t in range(vocab))
        tol = (2e-2 if bf16 else 1e-4) * scale + 1e-5
        worst_b = max(worst_b, diff / scale)
        if diff > tol:
            fail(f"(b) prompt {p}: max |logit diff| {diff:.3g} > {tol:.3g}")
        order = sorted(range(vocab), key=lambda t: (-logits[t], t))
        top = rec["top_k"][0]["id"]
        if order[0] != top and logits[order[0]] - logits[top] > tol:
            fail(f"(b) prompt {p}: top-1 {top}, python {order[0]}")
        # (e) point 0 = wte[id] (+ wpe[pos] for learned positions)
        for j, pos in enumerate(rec["positions_abs"]):
            got = vec(m, data, p, 0, j)
            e = row(w["transformer.wte.weight"], rec["ids"][pos])
            mag = [abs(v) for v in e]
            if m["model"]["position_encoding"] == "learned":
                wpe = row(w["transformer.wpe.weight"], pos)
                mag = [abs(a) + abs(b) for a, b in zip(e, wpe)]
                e = [f32(a + b) for a, b in zip(e, wpe)]
            for a, b, s in zip(got, e, mag):
                err = abs(a - b)
                worst_e = max(worst_e, err / (s + 1e-30))
                if bf16:
                    # two BF16 roundings (lookup, position add): 2 * 2^-8
                    if err > 8e-3 * s + 1e-7:
                        fail(f"(e) prompt {p} pos {pos}: {a} vs {b}")
                elif a != b:
                    fail(f"(e) prompt {p} pos {pos}: {a!r} != {b!r} (fp32 must be exact)")
    # Each point has its own buffer: no two captured points are equal.
    for p, rec in enumerate(m["prompts"]):
        for j in range(rec["n_rows"]):
            seen = {}
            for li, layer in enumerate(layers):
                v = vec(m, data, p, li, j).tobytes()
                if v in seen:
                    fail(f"prompt {p} position {j}: point {layer} equals point {seen[v]}")
                seen[v] = layer
    print(f"(b) ok: {len(m['prompts'])} prompts, point {n_layers} is the pre-LN_f "
          f"hidden, max rel logit diff {worst_b:.3g}; all points distinct")
    print(f"(e) ok: point 0 = embedding rows, max rel diff {worst_e:.3g}")


def same(a, b):
    ma, da = load_capture(a)
    mb, db = load_capture(b)
    if da.tobytes() != db.tobytes():
        fail(f"hook_run.f32 differs: {a} vs {b}")
    if ma["prompts"] != mb["prompts"]:
        fail(f"prompts / logits differ: {a} vs {b}")
    print(f"ok: byte-identical ({len(ma['prompts'])} prompts)")


def main(argv):
    cmd = argv[1]
    if cmd == "base":
        check_base(argv[2], argv[3], argv[4])
    elif cmd == "same":
        same(argv[2], argv[3])
    else:
        fail("unknown command " + cmd)


if __name__ == "__main__":
    main(sys.argv)
