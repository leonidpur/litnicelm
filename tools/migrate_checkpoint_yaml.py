#!/usr/bin/env python3
# Copyright 2026 Leonid Purgalin
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# https://github.com/leonidpur/litnicelm

"""Migrate litnicelm YAML configs to explicit train modes.

- drops training.incremental and training.dry_run (prints their values: they
  tell which train mode the config was launched with);
- moves training.init_from -> checkpoint.source (dropped when empty);
- moves paths.model_file_latest / model_file_best -> checkpoint.latest / best,
  in a new `checkpoint:` section right after `paths:`.

Line based, keeps comments and every other line as is. Usage:
  tools/migrate_checkpoint_yaml.py [--dry] FILE...
"""
import re
import sys

KEY = re.compile(r"^  ([A-Za-z_]+):\s?(.*)$")


def migrate(text):
    lines = text.split("\n")
    out = []
    section = None
    found = {}
    paths_end = None
    for line in lines:
        top = re.match(r"^([A-Za-z_][A-Za-z_0-9]*):", line)
        if top:
            if section == "paths" and paths_end is None:
                paths_end = len(out)
            section = top.group(1)
            if section == "checkpoint":
                raise ValueError("already has a checkpoint: section")
        m = KEY.match(line)
        if m and section == "training" and m.group(1) in ("incremental", "dry_run", "init_from"):
            found["training." + m.group(1)] = m.group(2).strip()
            continue
        if m and section == "paths" and m.group(1) in ("model_file_latest", "model_file_best"):
            found["paths." + m.group(1)] = m.group(2).strip()
            continue
        out.append(line)
    if section == "paths" and paths_end is None:
        # paths: is the last section; insert before trailing blank lines.
        paths_end = len(out)
        while paths_end > 0 and out[paths_end - 1].strip() == "":
            paths_end -= 1
    if "paths.model_file_latest" not in found or "paths.model_file_best" not in found:
        raise ValueError("no paths.model_file_latest/model_file_best")
    block = ["checkpoint:"]
    source = found.get("training.init_from", "")
    if source not in ("", '""', "''"):
        block.append("  source: " + source)
    block.append("  latest: " + found["paths.model_file_latest"])
    block.append("  best: " + found["paths.model_file_best"])
    # Keep one blank line between sections when the file uses them.
    if paths_end > 0 and out[paths_end - 1].strip() == "":
        block.append("")
        out[paths_end:paths_end] = block
    else:
        out[paths_end:paths_end] = block
    return "\n".join(out), found


def main(argv):
    dry = "--dry" in argv
    files = [a for a in argv if a != "--dry"]
    status = 0
    for path in files:
        try:
            text = open(path).read()
            new, found = migrate(text)
        except ValueError as e:
            print(f"SKIP {path}: {e}")
            status = 1
            continue
        info = ", ".join(f"{k}={v}" for k, v in found.items()
                         if k in ("training.incremental", "training.dry_run", "training.init_from"))
        print(f"{'WOULD ' if dry else ''}MIGRATE {path}: {info}")
        if not dry:
            open(path, "w").write(new)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
