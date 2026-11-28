"""Versioned source transformations into a new directory, never runtime monkey patches."""

import hashlib
import json
import shutil
from pathlib import Path

from .distributed import rank_zero


@rank_zero
def prepare(source, destination, replacements, encodings=None):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Use a new native-source revision: {destination}")
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))
    records = []
    for relative, edits in replacements.items():
        path = destination / relative
        original = path.read_bytes()
        text = original.decode((encodings or {}).get(relative, "utf-8")).replace("\r\n", "\n")
        for before, after, count in edits:
            if text.count(before) != count:
                raise RuntimeError(f"Compatibility patch no longer matches pinned source: {relative}: {before!r}")
            text = text.replace(before, after)
        path.write_text(text)
        records.append(dict(path=relative, before=hashlib.sha256(original).hexdigest(),
                            after=hashlib.sha256(path.read_bytes()).hexdigest()))
    (destination / "compatibility.json").write_text(json.dumps(records, indent=2))
    return destination
