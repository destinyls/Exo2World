#!/usr/bin/env python3
"""Repair the known Decord 0.6.0 py3 wheel's stale cp36 internal tag."""
from __future__ import annotations

import base64
import csv
import hashlib
import importlib.metadata as metadata
import io
import json
import platform
import sys
from pathlib import Path

OLD = "Tag: cp36-cp36m-manylinux2010_x86_64"
NEW = "Tag: py3-none-manylinux2010_x86_64"


def repair():
    dist = metadata.distribution("decord")
    if dist.version != "0.6.0":
        raise RuntimeError("This workaround only applies to Decord 0.6.0")
    text = dist.read_text("WHEEL")
    if OLD not in text:
        return
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Do not relabel a wheel for a different platform")
    wheel_rel = next(p for p in dist.files if str(p).endswith(".dist-info/WHEEL"))
    wheel = Path(dist.locate_file(wheel_rel))
    env = Path(sys.prefix).resolve()
    if not wheel.resolve().is_relative_to(env) or sys.prefix == sys.base_prefix:
        raise RuntimeError("Only a private virtual environment may be repaired")
    # Decord's library uses ctypes, not the CPython 3.6 extension ABI.
    ffi = Path(dist.locate_file("decord/_ffi/base.py")).read_text()
    if "ctypes.CDLL" not in ffi:
        raise RuntimeError("Unexpected Decord FFI; refusing metadata repair")
    payload = text.replace(OLD, NEW).encode()
    wheel.write_bytes(payload)
    record = wheel.parent / "RECORD"
    rows = list(csv.reader(io.StringIO(record.read_text())))
    digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode().rstrip("=")
    for row in rows:
        if row[0] == str(wheel_rel):
            row[1:] = [f"sha256={digest}", str(len(payload))]
    buffer = io.StringIO()
    csv.writer(buffer).writerows(rows)
    record.write_text(buffer.getvalue())
    (env / "decord-metadata-repair.json").write_text(json.dumps(dict(
        version=dist.version, original_wheel=text, repaired_wheel=payload.decode(),
        reason="py3 wheel ships stale cp36 internal tag; ctypes binary unchanged",
        binary_changed=False), indent=2) + "\n")


if __name__ == "__main__":
    repair()
