# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""One GPT-2-shaped GELU FFN in LitniceLM against PyTorch.

FusedLinearGeluFFN (d_model 768, d_ff 3072, 2 x 64 tokens) runs one training
forward and backward through ``litnice_gelu_ffn_test --io`` on each given
backend plugin and precision. The reference is the same FFN in PyTorch in
float64, ``out = gelu(x W1 + b1, approximate="tanh") W2 + b2`` with
``torch.nn.functional.gelu`` and autograd, from the same inputs (for
bf16_mixed: x and the weights rounded to BF16 first, as LitniceLM's BF16
activations and compute weights hold them). It is the only check whose GELU
does not come from LitniceLM's own formula.

Per tensor (out, dx, dW1, db1, dW2, db2) the error is
max |litnicelm - torch| / max |torch|; it must stay within 2e-5 (fp32) or
2e-2 (bf16_mixed). Observed 2026-12-01 (PyTorch 2.15.0+cpu): fp32 at most
2.2e-6 (CPU), 6.0e-7 (OpenBLAS), 4.1e-6 (CUDA, RTX 4070, cuBLASLt GELU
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


def torch_reference(inputs: dict[str, np.ndarray], bf16: bool) -> dict[str, np.ndarray]:
    """float64 forward and backward; biases stay F32 in LitniceLM, so they
    are not rounded."""
    t = {}
    for k, v in inputs.items():
        rounded = bf16 and k in ("x", "w1", "w2", "dout")
        t[k] = torch.tensor(round_bf16(v) if rounded else v, dtype=torch.float64,
                            requires_grad=k in ("x", "w1", "b1", "w2", "b2"))
    h = t["x"] @ t["w1"] + t["b1"]
    a = F.gelu(h, approximate="tanh")
    out = a @ t["w2"] + t["b2"]
    out.backward(t["dout"])
    return {"out": out.detach().numpy(), "dx": t["x"].grad.numpy(),
            "dw1": t["w1"].grad.numpy(), "db1": t["b1"].grad.numpy(),
            "dw2": t["w2"].grad.numpy(), "db2": t["b2"].grad.numpy()}


def run_litnicelm(binary: str, config: str, plugin: str, precision: str,
                  work: Path, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray] | None:
    work.mkdir(parents=True, exist_ok=True)
    (work / "shape.txt").write_text(f"{BATCH} {SEQ} {D_MODEL} {D_FF}\n")
    for k, v in inputs.items():
        v.astype("<f4").tofile(work / k)
    proc = subprocess.run([binary, config, plugin, "--io", str(work), precision],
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
    references = {p: torch_reference(inputs, p == "bf16_mixed") for p in TOLERANCE}
    print(f"GELU FFN vs PyTorch {torch.__version__}: d_model {D_MODEL}, d_ff {D_FF}, "
          f"{BATCH} x {SEQ} tokens; error = max|diff| / max|torch|")
    print(f"{'backend':<34} {'precision':<11} " + " ".join(f"{n:>9}" for n in NAMES))
    failures = 0
    for plugin in plugins:
        for precision, tolerance in TOLERANCE.items():
            name = Path(plugin).stem.replace("liblitnice_backend_", "")
            got = run_litnicelm(binary, config, plugin, precision,
                                tmp / f"{name}_{precision}", inputs)
            if got is None:
                print(f"{name:<34} {precision:<11} [SKIP] no _bf16act variant")
                continue
            want = references[precision]
            errors = [float(np.max(np.abs(got[k] - want[k])) / np.max(np.abs(want[k])))
                      for k in NAMES]
            ok = all(np.isfinite(e) and e <= tolerance for e in errors)
            failures += 0 if ok else 1
            print(f"{name:<34} {precision:<11} " + " ".join(f"{e:9.2e}" for e in errors)
                  + f"  {'PASS' if ok else 'FAIL'} (tolerance {tolerance:g})")
    print("All GELU FFN vs PyTorch checks passed." if failures == 0
          else f"GELU FFN vs PyTorch: {failures} run(s) FAILED.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
