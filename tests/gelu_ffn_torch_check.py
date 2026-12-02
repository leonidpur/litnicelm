# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""One GPT-2-shaped FFN in LitniceLM against PyTorch, GELU (tanh) and ReLU.

FeedForward (d_model 768, d_ff 3072, 2 x 64 tokens) runs one training
forward and backward through ``litnice_gelu_ffn_test --io`` on each given
backend plugin, precision and activation. The reference is the same FFN in
PyTorch in float64, ``out = act(x W1 + b1) W2 + b2`` with act
``torch.nn.functional.gelu(approximate="tanh")`` or ``relu``, and autograd,
from the same inputs (for bf16_mixed: x and the weights rounded to BF16
first, as LitniceLM's BF16 activations and compute weights hold them). With
FeedForward the only FFN, this is the only check of its forward and backward
wiring (out, dx, dW1, db1, dW2, db2) against an implementation that is not
LitniceLM's, and the only one whose GELU is not LitniceLM's formula.

Per tensor (out, dx, dW1, db1, dW2, db2) the error is
max |litnicelm - torch| / max |torch|; it must stay within 2e-5 (fp32) or
2e-2 (bf16_mixed). ReLU's gradient jumps at h = 0: where |h| is within
LitniceLM's rounding of it (KINK_MARGIN of max |h|), the mask may fall
either way, so for ReLU the differences in dx, dW1 and db1 may also include
what those elements can contribute (their |dout W2^T| propagated through
|x| and |W1|); the error is measured past that allowance. In bf16_mixed
the allowance covers dx's differences entirely, so ReLU's dx wiring is
checked in fp32 (where 12 elements are at the kink). Observed 2026-12-01 for GELU (PyTorch 2.15.0+cpu): fp32
at most 2.2e-6 (CPU), 6.0e-7 (OpenBLAS), 4.1e-6 (CUDA, RTX 4070, cuBLASLt
epilogues); bf16_mixed (CUDA) at most 6.5e-3.

Exit 0 when every run passed, 1 on a failure, 77 (ctest: skipped) without
numpy or torch.

Usage: python3 gelu_ffn_torch_check.py <litnice_gelu_ffn_test> <config.yaml>
           <tmp dir> <plugin .so>...
"""

import shutil
import subprocess
import sys
from pathlib import Path

try:
    import numpy as np
    import torch
    import torch.nn.functional as F
except ImportError as e:  # pragma: no cover - depends on the environment
    print(f"[SKIP] gelu_ffn_torch_check: {e}")
    sys.exit(77)

BATCH, SEQ, D_MODEL, D_FF = 2, 64, 768, 3072
TOLERANCE = {"fp32": 2e-5, "bf16_mixed": 2e-2}
ACTIVATIONS = ("gelu_tanh", "relu")
# |h| below this fraction of max |h| counts as at ReLU's kink: FP32 GEMM
# rounding (fp32), and BF16 rounding of x W1 before the bias (bf16_mixed).
# Measured 2026-12-02 (RTX 4070): bf16_mixed fails at 1e-4, passes from
# 3e-4; 1e-3 leaves a factor of 5 (0.4% of the elements at the kink).
KINK_MARGIN = {"fp32": 1e-5, "bf16_mixed": 1e-3}
NAMES = ("out", "dx", "dw1", "db1", "dw2", "db2")


def make_inputs(seed: int = 768) -> dict[str, np.ndarray]:
    """LayerNorm-scale x; W1 wide enough that x W1 + b1 spans GELU's curve."""
    r = np.random.default_rng(seed)
    rows = BATCH * SEQ
    return {
        "x": r.standard_normal((rows, D_MODEL)),
        "w1": r.normal(0.0, 0.05, (D_MODEL, D_FF)),
        "b1": r.normal(0.0, 0.1, (1, D_FF)),
        "w2": r.normal(0.0, 0.02, (D_FF, D_MODEL)),
        "b2": r.normal(0.0, 0.1, (1, D_MODEL)),
        "dout": r.standard_normal((rows, D_MODEL)),
    }


def round_bf16(a: np.ndarray) -> np.ndarray:
    return torch.from_numpy(a).to(torch.bfloat16).to(torch.float64).numpy()


def torch_reference(inputs: dict[str, np.ndarray], precision: str,
                    activation: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int]:
    """float64 forward and backward; biases stay F32 in LitniceLM, so they
    are not rounded. Also returns, per tensor, how much ReLU's elements at
    the kink can change it (zero for GELU and for out, dW2, db2), and how
    many elements are at the kink."""
    bf16 = precision == "bf16_mixed"
    t = {}
    for k, v in inputs.items():
        rounded = bf16 and k in ("x", "w1", "w2", "dout")
        t[k] = torch.tensor(round_bf16(v) if rounded else v, dtype=torch.float64,
                            requires_grad=k in ("x", "w1", "b1", "w2", "b2"))
    h = t["x"] @ t["w1"] + t["b1"]
    a = F.gelu(h, approximate="tanh") if activation == "gelu_tanh" else F.relu(h)
    out = a @ t["w2"] + t["b2"]
    out.backward(t["dout"])
    want = {"out": out.detach().numpy(), "dx": t["x"].grad.numpy(),
            "dw1": t["w1"].grad.numpy(), "db1": t["b1"].grad.numpy(),
            "dw2": t["w2"].grad.numpy(), "db2": t["b2"].grad.numpy()}
    allowance = {k: np.zeros_like(v) for k, v in want.items()}
    if activation != "relu":
        return want, allowance, 0
    hd = h.detach().numpy()
    at_kink = np.abs(hd) < KINK_MARGIN[precision] * np.max(np.abs(hd))
    g = np.abs(t["dout"].numpy() @ t["w2"].detach().numpy().T) * at_kink
    allowance["dx"] = g @ np.abs(t["w1"].detach().numpy()).T
    allowance["dw1"] = np.abs(t["x"].detach().numpy()).T @ g
    allowance["db1"] = g.sum(axis=0, keepdims=True)
    return want, allowance, int(at_kink.sum())


def run_litnicelm(binary: str, config: str, plugin: str, precision: str,
                  activation: str, work: Path,
                  inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray] | None:
    work.mkdir(parents=True, exist_ok=True)
    (work / "shape.txt").write_text(f"{BATCH} {SEQ} {D_MODEL} {D_FF}\n")
    for k, v in inputs.items():
        v.astype("<f4").tofile(work / k)
    proc = subprocess.run([binary, config, plugin, "--io", str(work), precision, activation],
                          capture_output=True, text=True)
    if proc.returncode == 77:
        return None
    if proc.returncode != 0:
        raise RuntimeError(f"{binary} --io exit {proc.returncode}: "
                           f"{(proc.stdout + proc.stderr)[-400:]}")
    rows = BATCH * SEQ
    shapes = {"out": (rows, D_MODEL), "dx": (rows, D_MODEL), "dw1": (D_MODEL, D_FF),
              "db1": (1, D_FF), "dw2": (D_FF, D_MODEL), "db2": (1, D_MODEL)}
    return {k: np.fromfile(work / k, dtype="<f4").astype(np.float64).reshape(s)
            for k, s in shapes.items()}


def main() -> int:
    if len(sys.argv) < 5:
        print(__doc__)
        return 2
    binary, config, tmp = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    plugins = sys.argv[4:]
    shutil.rmtree(tmp, ignore_errors=True)
    inputs = make_inputs()
    references = {(p, a): torch_reference(inputs, p, a)
                  for p in TOLERANCE for a in ACTIVATIONS}
    for (p, a), (_, _, n) in references.items():
        if a == "relu":
            print(f"relu {p}: {n} of {BATCH * SEQ * D_FF} pre-activations within "
                  f"{KINK_MARGIN[p]:g} of max |h| of the kink")
    print(f"FFN vs PyTorch {torch.__version__}: d_model {D_MODEL}, d_ff {D_FF}, "
          f"{BATCH} x {SEQ} tokens; error = max|diff| / max|torch|")
    print(f"{'backend':<34} {'precision':<11} {'activation':<10} "
          + " ".join(f"{n:>9}" for n in NAMES))
    failures = 0
    for plugin in plugins:
        for precision, tolerance in TOLERANCE.items():
            for activation in ACTIVATIONS:
                name = Path(plugin).stem.replace("liblitnice_backend_", "")
                row = f"{name:<34} {precision:<11} {activation:<10}"
                got = run_litnicelm(binary, config, plugin, precision, activation,
                                    tmp / f"{name}_{precision}_{activation}", inputs)
                if got is None:
                    print(f"{row} [SKIP] no _bf16act variant")
                    continue
                want, allowance, _ = references[(precision, activation)]
                errors = [float(np.max(np.maximum(np.abs(got[k] - want[k]) - allowance[k], 0.0))
                                / np.max(np.abs(want[k])))
                          for k in NAMES]
                ok = all(np.isfinite(e) and e <= tolerance for e in errors)
                failures += 0 if ok else 1
                print(f"{row} " + " ".join(f"{e:9.2e}" for e in errors)
                      + f"  {'PASS' if ok else 'FAIL'} (tolerance {tolerance:g})")
    print("All FFN vs PyTorch checks passed." if failures == 0
          else f"FFN vs PyTorch: {failures} run(s) FAILED.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
