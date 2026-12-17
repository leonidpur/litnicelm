# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""Checks for tests/capture_e2e.sh (docs/HOOKS.md), standard library only.

  base DIR EXPORT PRECISION          (b) last layer -> ln_f + lm_head gives the
                                     engine's logits; (e) layer 0 = embedding
  write-identity DIR OUT             override file: every captured vector
  same DIR_A DIR_B                   (c) capture.f32 and logits byte-identical
  write-patch DIR OUT A B LAYER      prompt A, LAYER, last position <- prompt B's
  patched BASE NEW A B LAYER         (d) the patch changes A's output; at the
                                     last layer A's logits become B's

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
    m = json.load(open(os.path.join(d, "manifest.json")))
    data = array.array("f")
    with open(os.path.join(d, m["data"]), "rb") as f:
        data.frombytes(f.read())
    n_p, n_l, n_pos, dm = m["shape"]
    if len(data) != n_p * n_l * n_pos * dm:
        fail(f"{d}: capture.f32 has {len(data)} floats, shape {m['shape']}")
    return m, data


def vec(m, data, prompt, layer_index, pos_index):
    _, n_l, n_pos, dm = m["shape"]
    at = ((prompt * n_l + layer_index) * n_pos + pos_index) * dm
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
    layers = m["layers"]
    n_layers = m["model"]["n_layers"]
    vocab = m["model"]["vocab_size"]
    if layers[-1] != n_layers or layers[0] != 0:
        fail("base capture must include layers 0 and n_layers")
    last_pos = m["positions"].index(-1)
    gamma = w["transformer.ln_f.weight"][1]
    beta = w["transformer.ln_f.bias"][1]
    head = w["lm_head.weight"]
    bf16 = precision == "bf16_mixed"
    worst_b = 0.0
    worst_e = 0.0
    for p, rec in enumerate(m["prompts"]):
        # (b) last layer, last position -> ln_f + lm_head
        x = vec(m, data, p, len(layers) - 1, last_pos)
        dm = len(x)
        mean = sum(x) / dm
        var = sum((v - mean) ** 2 for v in x) / dm
        xn = [(v - mean) / math.sqrt(var + eps) * gamma[i] + beta[i]
              for i, v in enumerate(x)]
        logits = [sum(a * b for a, b in zip(xn, row(head, t))) for t in range(vocab)]
        engine = {t["id"]: t["logit"] for t in rec["top_k"]}
        if len(engine) != vocab:
            fail(f"prompt {p}: manifest has {len(engine)} logits, expected all {vocab}")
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
        # (e) layer 0 = wte[id] (+ wpe[pos] for learned positions)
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
    print(f"(b) ok: {len(m['prompts'])} prompts, max rel logit diff {worst_b:.3g}")
    print(f"(e) ok: layer 0 = embedding rows, max rel diff {worst_e:.3g}")


def fmt(v):
    return "%.9g" % v


def write_identity(d, out):
    m, data = load_capture(d)
    lines = ["# litnicelm-override-v1"]
    for p, rec in enumerate(m["prompts"]):
        for li, layer in enumerate(m["layers"]):
            done = set()
            for j, pos in enumerate(rec["positions_abs"]):
                if pos in done:  # e.g. 3 and -1 in a 4-token prompt
                    continue
                done.add(pos)
                v = vec(m, data, p, li, j)
                lines.append(f"{p} {layer} {pos} " + " ".join(fmt(x) for x in v))
    open(out, "w").write("\n".join(lines) + "\n")


def same(a, b):
    ma, da = load_capture(a)
    mb, db = load_capture(b)
    if da.tobytes() != db.tobytes():
        fail(f"(c) capture.f32 differs: {a} vs {b}")
    if ma["prompts"] != mb["prompts"]:
        fail(f"(c) prompts / logits differ: {a} vs {b}")
    print(f"(c) ok: overriding with the captured values is byte-identical "
          f"({len(ma['prompts'])} prompts, {mb['override']['entries']} overrides)")


def write_patch(d, out, a, b, layer):
    m, data = load_capture(d)
    li = m["layers"].index(layer)
    v = vec(m, data, b, li, m["positions"].index(-1))
    open(out, "w").write("# litnicelm-override-v1\n"
                         f"{a} {layer} -1 " + " ".join(fmt(x) for x in v) + "\n")


def patched(base, new, a, b, layer):
    mb, db = load_capture(base)
    mn, dn = load_capture(new)
    n_layers = mb["model"]["n_layers"]
    last_pos = mb["positions"].index(-1)
    logits = lambda m, p: [(t["id"], t["logit"]) for t in m["prompts"][p]["top_k"]]
    for p in range(len(mb["prompts"])):
        if p != a and logits(mb, p) != logits(mn, p):
            fail(f"(d) prompt {p} (not patched) changed")
    if layer == n_layers:
        if logits(mn, a) != logits(mb, b):
            fail(f"(d) patch at layer {layer}: prompt {a}'s logits != prompt {b}'s")
        print(f"(d) ok: patching the last layer gives prompt {b}'s logits exactly")
        return
    if logits(mn, a) == logits(mb, a):
        fail(f"(d) patch at layer {layer}: prompt {a}'s logits unchanged")
    li = mb["layers"].index(n_layers)
    if vec(mb, db, a, li, last_pos) == vec(mn, dn, a, li, last_pos):
        fail(f"(d) patch at layer {layer}: prompt {a}'s last-layer capture unchanged")
    li_l = mb["layers"].index(layer)
    if vec(mn, dn, a, li_l, last_pos) != vec(mb, db, a, li_l, last_pos):
        fail("(d) the capture at the patched point must be the model's own value")
    old = mb["prompts"][a]["top_k"][0]
    newt = mn["prompts"][a]["top_k"][0]
    print(f"(d) ok: patch at layer {layer} changes prompt {a}'s output "
          f"(top-1 {old['id']} p={old['prob']:.3f} -> {newt['id']} p={newt['prob']:.3f})")


def main(argv):
    cmd = argv[1]
    if cmd == "base":
        check_base(argv[2], argv[3], argv[4])
    elif cmd == "write-identity":
        write_identity(argv[2], argv[3])
    elif cmd == "same":
        same(argv[2], argv[3])
    elif cmd == "write-patch":
        write_patch(argv[2], argv[3], int(argv[4]), int(argv[5]), int(argv[6]))
    elif cmd == "patched":
        patched(argv[2], argv[3], int(argv[4]), int(argv[5]), int(argv[6]))
    else:
        fail("unknown command " + cmd)


if __name__ == "__main__":
    main(sys.argv)
