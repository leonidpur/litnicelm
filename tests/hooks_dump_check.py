# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""Host-correctness check for tests/hooks_e2e.sh, standard library only.

  hooks_dump_check.py DUMP EXPORT_DIR PRECISION N_PASSES

DUMP is the fake hooks plugin's `dump` file (tests/fake_hooks_plugin.cpp):
per pass, the last position of points 0 and n_layers and the pass's logits.
EXPORT_DIR is the model's `export` (model.safetensors, config.json). Checks,
for every pass, that what the host hands the plugin is right:
  point 0        = wte[id] + wpe[position] (learned positions; wte[id] alone
                   otherwise): fp32 exact, bf16_mixed within two BF16 roundings;
  point n_layers -> ln_f + lm_head = the logits the host passes to
                   on_pass_end, over the whole vocabulary (fp32 1e-4, bf16_mixed
                   2e-2 of the largest |logit|).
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


def floats(hexstr, elem_bytes):
    raw = bytes.fromhex(hexstr)
    if elem_bytes == 4:
        out = array.array("f")
        out.frombytes(raw)
        return list(out)
    if elem_bytes == 2:  # bf16: the upper half of an f32
        halves = struct.unpack(f"<{len(raw) // 2}H", raw)
        return [struct.unpack("<f", struct.pack("<I", h << 16))[0] for h in halves]
    fail(f"element size {elem_bytes}")


def tensors(export_dir):
    with open(os.path.join(export_dir, "model.safetensors"), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        blob = f.read()
    out = {}
    for name, t in header.items():
        if name == "__metadata__":
            continue
        if t["dtype"] != "F32":
            fail(f"{name}: dtype {t['dtype']}, expected F32")
        a = array.array("f")
        a.frombytes(blob[t["data_offsets"][0]:t["data_offsets"][1]])
        out[name] = (t["shape"], a)
    return out


def row(t, r):
    shape, a = t
    return a[r * shape[1]:(r + 1) * shape[1]]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def main(dump, export_dir, precision, n_passes):
    w = tensors(export_dir)
    cfg = json.load(open(os.path.join(export_dir, "config.json")))
    eps = cfg["layer_norm_epsilon"]
    context = cfg["n_positions"]
    learned = "transformer.wpe.weight" in w
    wte, head = w["transformer.wte.weight"], w["lm_head.weight"]
    gamma, beta = w["transformer.ln_f.weight"][1], w["transformer.ln_f.bias"][1]
    vocab = head[0][0]
    bf16 = precision == "bf16_mixed"

    passes = {}
    for line in open(dump):
        r = json.loads(line)
        p = passes.setdefault((r["prompt"], r["pass"]), {})
        p["logits" if "logits" in r else r["point"]] = r
    if len(passes) != n_passes:
        fail(f"{len(passes)} passes in {dump}, expected {n_passes}")
    points = sorted({k for p in passes.values() for k in p if k != "logits"})
    if len(points) != 2 or points[0] != 0:
        fail(f"dumped points {points}, expected 0 and n_layers")

    worst0 = worst_n = 0.0
    for key, p in sorted(passes.items()):
        if set(p) != {0, points[1], "logits"}:
            fail(f"prompt {key[0]} pass {key[1]}: records {sorted(map(str, p))}")
        first = p[0]
        pos = first["n_ids"] - 1
        if pos >= context:
            fail(f"prompt {key[0]} pass {key[1]}: position {pos} is past the context")
        # point 0: the embedding of the last token at its position
        got = floats(first["hex"], first["elem_bytes"])
        want, mag = row(wte, first["last_id"]), [abs(v) for v in row(wte, first["last_id"])]
        if learned:
            wpe = row(w["transformer.wpe.weight"], pos)
            mag = [abs(a) + abs(b) for a, b in zip(want, wpe)]
            want = [f32(a + b) for a, b in zip(want, wpe)]
        for i, (a, b, s) in enumerate(zip(got, want, mag)):
            err = abs(a - b)
            worst0 = max(worst0, err / (s + 1e-30))
            if bf16:
                if err > 8e-3 * s + 1e-7:  # two BF16 roundings, 2 * 2^-8
                    fail(f"point 0, prompt {key[0]} pass {key[1]} [{i}]: {a} vs {b}")
            elif a != b:
                fail(f"point 0, prompt {key[0]} pass {key[1]} [{i}]: {a!r} != {b!r} "
                     "(fp32 must be exact)")
        # point n_layers -> ln_f + lm_head = the engine's logits
        last = p[points[1]]
        x = floats(last["hex"], last["elem_bytes"])
        mean = sum(x) / len(x)
        inv = 1.0 / math.sqrt(sum((v - mean) ** 2 for v in x) / len(x) + eps)
        xn = [(v - mean) * inv * g + b for v, g, b in zip(x, gamma, beta)]
        ours = [sum(a * b for a, b in zip(xn, row(head, t))) for t in range(vocab)]
        engine = floats(p["logits"]["logits"], 4)
        if len(engine) != vocab:
            fail(f"prompt {key[0]} pass {key[1]}: {len(engine)} logits, expected {vocab}")
        scale = max(abs(v) for v in ours)
        diff = max(abs(a - b) for a, b in zip(ours, engine))
        tol = (2e-2 if bf16 else 1e-4) * scale + 1e-5
        worst_n = max(worst_n, diff / scale)
        if diff > tol:
            fail(f"point {points[1]}, prompt {key[0]} pass {key[1]}: max |logit diff| "
                 f"{diff:.3g} > {tol:.3g}")
    print(f"ok: {len(passes)} passes; point 0 = embedding (max rel diff {worst0:.3g}); "
          f"point {points[1]} -> ln_f + lm_head = engine logits (max rel diff {worst_n:.3g})")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
