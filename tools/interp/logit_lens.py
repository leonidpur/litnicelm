# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""Offline logit lens over a hook-run directory (docs/LOGIT_LENS.md).

  cd tools && python3 -m interp.logit_lens --run <hook-run dir> --export <export dir>
      [--top_k 5] [--out lens.json] [--allow_mismatch] [--max_columns 12]

Applies the model's own output head (ln_f, lm_head from the export) to every
captured point and position. Before any lens output it checks that the
export comes from the captured checkpoint (sha256) and that the head
reproduces the engine's logits at the last point and position (self-check).
Exit 1 with a message when a check fails.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from interp.head import OutputHead, log_softmax
from interp.hook_run import HookRun

FORMAT = "litnicelm-logit-lens-v1"
# Self-check tolerance on max |lens - engine| logit, relative to max |engine logit|.
TOLERANCE = {"fp32": 1e-4, "bf16_mixed": 2e-2}
BF16_NOTE = "bf16 capture: lens exact only to ~1e-3, recapture in fp32 for exact results"


class LensError(Exception):
    pass


def check_source(run, head, allow_mismatch):
    """The export's checkpoint and shape are the capture's. Returns notes."""
    notes = []
    model = run.model
    for what, got, want in (("d_model", head.d_model, model["d_model"]),
                            ("vocab_size", head.vocab_size, model["vocab_size"]),
                            ("n_layers", head.config.get("n_layer"), model["n_layers"])):
        if got != want:
            raise LensError(f"export {what} {got} != hook run {what} {want}")
    source = head.config.get("litnicelm_source", {}).get("checkpoint_sha256")
    captured = run.checkpoint_sha256
    if source != captured:
        msg = (f"export checkpoint sha256 {source or '(not recorded: export predates litnicelm_source)'}"
               f" != captured checkpoint sha256 {captured}")
        if not allow_mismatch:
            raise LensError(msg + "; export the captured checkpoint, or pass --allow_mismatch")
        notes.append("MISMATCH ALLOWED: " + msg)
    return notes


def self_check(run, head):
    """The head at point n_layers, last position, gives the engine's top-k logits."""
    n_layers = run.model["n_layers"]
    li = run.point_index(n_layers)
    if li is None:
        raise LensError(f"self-check needs point {n_layers} (the last block); "
                        f"captured points are {run.points}")
    tol_rel = TOLERANCE[run.precision]
    worst_rel = 0.0
    top1_agree = 0
    checked = 0
    for p in run.prompts():
        if p.top_k_position not in p.positions:
            raise LensError(f"self-check: prompt {p.index} did not capture its last position "
                            f"{p.top_k_position} (positions {p.positions}); capture -1 or all")
        row = p.positions.index(p.top_k_position)
        lens = head.logits(p.rows[row, li])
        ids = [t["id"] for t in p.top_k]
        engine = np.array([t["logit"] for t in p.top_k], np.float64)
        scale = max(float(np.abs(engine).max()), 1e-30)
        diff = float(np.abs(lens[ids] - engine).max())
        worst_rel = max(worst_rel, diff / scale)
        if diff > tol_rel * scale:
            raise LensError(f"self-check: prompt {p.index}: max |lens - engine| logit {diff:.3g} > "
                            f"{tol_rel:g} x {scale:.3g} ({run.precision}); the export does not "
                            "reproduce the engine's head")
        best = int(np.argmax(lens))
        # A different top-1 only within the tolerance (a near tie) is accepted.
        if best == ids[0] or lens[best] - lens[ids[0]] <= tol_rel * scale:
            top1_agree += 1
        else:
            raise LensError(f"self-check: prompt {p.index}: lens top-1 {best}, engine {ids[0]}")
        checked += 1
    return {"prompts": checked, "point": n_layers, "max_rel_logit_diff": worst_rel,
            "tolerance_rel": tol_rel, "top1_agree": top1_agree, "precision": run.precision}


def lens_prompt(run, head, p, top_k):
    """Per position and point: top-k, the final top-1's rank and prob, KL(final || point)."""
    final_li = run.point_index(run.model["n_layers"])
    logp = log_softmax(head.logits(p.rows))  # [n_rows, n_points, vocab]
    positions = []
    for r, pos in enumerate(p.positions):
        final = logp[r, final_li] if final_li is not None else None
        final_top1 = int(np.argmax(final)) if final is not None else None
        points = []
        for li, point in enumerate(run.points):
            lp = logp[r, li]
            order = np.argsort(-lp, kind="stable")[:top_k]
            entry = {"point": point,
                     "top": [{"id": int(t), "token": run.vocab[t], "prob": float(np.exp(lp[t]))}
                             for t in order]}
            if final is not None:
                entry["final_top1_rank"] = int((lp > lp[final_top1]).sum())
                entry["final_top1_prob"] = float(np.exp(lp[final_top1]))
                entry["kl_final"] = float((np.exp(final) * (final - lp)).sum())
            points.append(entry)
        positions.append({"position": pos, "input_token": run.vocab[p.ids[pos]],
                          "final_top1": final_top1, "points": points})
    return {"index": p.index, "n_tokens": len(p.ids), "positions": positions}


def show(token):
    return json.dumps(token, ensure_ascii=True)[1:-1]


def table(prompt, max_columns):
    """Rows = points, columns = positions; cell = top-1 token and its prob."""
    cols = prompt["positions"][-max_columns:]
    head = ["point"] + [f"{c['position']}:{show(c['input_token'])}" for c in cols]
    rows = [head]
    for li in range(len(cols[0]["points"]) if cols else 0):
        row = [str(cols[0]["points"][li]["point"])]
        for c in cols:
            t = c["points"][li]["top"][0]
            row.append(f"{show(t['token'])} {t['prob']:.2f}")
        rows.append(row)
    widths = [max(len(r[i]) for r in rows) for i in range(len(head))]
    lines = [f"prompt {prompt['index']} ({prompt['n_tokens']} tokens"
             + (f", last {len(cols)} positions" if len(cols) < len(prompt["positions"]) else "")
             + ")"]
    lines += ["  " + "  ".join(v.ljust(w) for v, w in zip(r, widths)) for r in rows]
    return "\n".join(lines)


def run_lens(run_dir, export_dir, top_k=5, allow_mismatch=False, notes=None):
    """The lens as a dict. notes (a list) collects warnings as they arise, so
    a caller can show them even when a later check fails."""
    notes = [] if notes is None else notes
    run = HookRun(run_dir)
    head = OutputHead.from_export(export_dir)
    notes += check_source(run, head, allow_mismatch)
    if run.precision != "fp32":
        notes.append(BF16_NOTE)
    check = self_check(run, head)
    prompts = [lens_prompt(run, head, p, top_k) for p in run.prompts()]
    return {"format": FORMAT, "run": str(Path(run_dir).resolve()),
            "export": str(Path(export_dir).resolve()),
            "checkpoint_sha256": run.checkpoint_sha256, "precision": run.precision,
            "points": run.points, "notes": notes, "self_check": check, "prompts": prompts}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="hook-run directory (litnicelm-hook-run-v2)")
    ap.add_argument("--export", required=True, help="litnicelm export directory")
    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--out", help="write the full lens as JSON here")
    ap.add_argument("--allow_mismatch", action="store_true",
                    help="go on when the export's checkpoint is not the captured one")
    ap.add_argument("--max_columns", type=int, default=12,
                    help="positions shown per prompt in the table (the last ones)")
    args = ap.parse_args(argv)
    notes = []
    try:
        lens = run_lens(args.run, args.export, args.top_k, args.allow_mismatch, notes)
    except (LensError, ValueError) as e:
        for note in notes:
            print(note, file=sys.stderr)
        print(f"logit_lens: {e}", file=sys.stderr)
        return 1
    for note in notes:
        print(note)
    c = lens["self_check"]
    print(f"self-check ok: {c['prompts']} prompts, point {c['point']} vs engine logits, "
          f"max rel diff {c['max_rel_logit_diff']:.3g} (tolerance {c['tolerance_rel']:g}, "
          f"{c['precision']}), top-1 agrees {c['top1_agree']}/{c['prompts']}")
    for p in lens["prompts"]:
        print(table(p, args.max_columns))
    if args.out:
        Path(args.out).write_text(json.dumps(lens, indent=1) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
