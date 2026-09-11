#!/usr/bin/env python3
"""Validate the lightweight public-repository contract."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

REQUIRED_PATHS = (
    ".editorconfig",
    ".gitattributes",
    ".github/ISSUE_TEMPLATE/bug_report.yml",
    ".github/ISSUE_TEMPLATE/feature_request.yml",
    ".github/pull_request_template.md",
    ".github/workflows/ci.yml",
    "README.md",
    "LICENSE",
    "Makefile",
    "requirements-dev.txt",
    "CONTRIBUTING.md",
    "CODE_OF_CONDUCT.md",
    "SECURITY.md",
    "CITATION.cff",
    "THIRD_PARTY_NOTICES.md",
    "docs/architecture.md",
    "docs/data-contract.md",
    "docs/reproducibility.md",
    "occ_render/pyproject.toml",
    "occ_render/data_processing/prepare_condition_dataset.py",
    "occ_render/data_processing/audit_condition_dataset.py",
    "occ_render/scripts/wan2.2_fun/train_occ_box_two_stage.sh",
    "occ_render/examples/wan2.2_fun/predict_occ_side_adapter.py",
)

LOCAL_ONLY_PREFIXES = (
    ".agents/",
    ".codex/",
    "docs/superpowers/",
    "plan/",
    "skills/",
    "temp/",
    "output/",
    "scripts/slurm/",
    "occ_render/job_scripts/",
    "occ_render/run_logs/",
    "occ_render/samples/",
)

VENDORED_PREFIXES = (
    "occ_rasterizer/diff-gaussian-rasterization/third_party/",
)

GENERATED_PARTS = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}

BLOCKED_SUFFIXES = {
    ".ckpt",
    ".onnx",
    ".pt",
    ".pth",
    ".pyc",
    ".safetensors",
}

PRIVATE_PATTERNS = (
    ("private IPv4 range", re.compile(r"\b(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b")),
    ("user-specific macOS path", re.compile(r"/Users/[A-Za-z0-9._-]+/")),
    ("user-specific Linux home", re.compile(r"/home/[A-Za-z0-9._-]+/")),
    ("private cluster storage", re.compile(r"/storage/[A-Za-z0-9._/-]+")),
    ("SSH endpoint", re.compile(r"[A-Za-z0-9._-]+@(?:\d{1,3}\.){3}\d{1,3}")),
)

SECRET_ASSIGNMENT = re.compile(
    r"""(?ix)
    \b(?P<key>
        password|passwd|api[_-]?key|access[_-]?token|secret[_-]?key|client[_-]?secret
    )\b
    \s*(?::|=)\s*
    (?P<quote>["'])
    (?P<value>[^"'\n]+)
    (?P=quote)
    """
)
SECRET_PLACEHOLDERS = {
    "change-me",
    "changeme",
    "example",
    "none",
    "not-set",
    "null",
    "placeholder",
    "test",
    "your-api-key",
    "your-password",
    "your-token",
}

MARKDOWN_LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
MAX_TRACKED_FILE_BYTES = 20 * 1024 * 1024
SELF_PATH = "scripts/check_open_source_readiness.py"


@dataclass(frozen=True)
class Finding:
    check: str
    path: str
    detail: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check whether the repository is ready for a public GitHub commit.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--json", action="store_true", help="Emit a JSON report.")
    return parser.parse_args()


def git_visible_files(root: Path) -> list[Path]:
    completed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        check=False,
        capture_output=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.decode("utf-8", errors="replace"))
    paths = []
    for raw_path in completed.stdout.split(b"\0"):
        if not raw_path:
            continue
        path = root / raw_path.decode("utf-8", errors="surrogateescape")
        if path.is_file() and not path.is_symlink():
            paths.append(path)
    return sorted(paths)


def relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def check_required_paths(root: Path) -> list[Finding]:
    return [
        Finding("required_path", path, "missing")
        for path in REQUIRED_PATHS
        if not (root / path).is_file()
    ]


def check_file_boundaries(root: Path, files: Iterable[Path]) -> list[Finding]:
    findings: list[Finding] = []
    for path in files:
        rel = relative(path, root)
        if rel.startswith(LOCAL_ONLY_PREFIXES):
            findings.append(Finding("local_only", rel, "must not be part of the public file set"))
        if GENERATED_PARTS.intersection(path.parts):
            findings.append(Finding("generated_file", rel, "generated cache is public"))
        if path.suffix.lower() in BLOCKED_SUFFIXES:
            findings.append(Finding("binary_artifact", rel, f"blocked suffix {path.suffix}"))
        if path.stat().st_size > MAX_TRACKED_FILE_BYTES:
            findings.append(
                Finding(
                    "large_file",
                    rel,
                    f"{path.stat().st_size} bytes exceeds {MAX_TRACKED_FILE_BYTES}",
                )
            )
    return findings


def text_for_scan(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


def check_private_paths(root: Path, files: Iterable[Path]) -> list[Finding]:
    findings: list[Finding] = []
    for path in files:
        rel = relative(path, root)
        if rel == SELF_PATH:
            continue
        text = text_for_scan(path)
        if text is None:
            continue
        for label, pattern in PRIVATE_PATTERNS:
            match = pattern.search(text)
            if match:
                line = text.count("\n", 0, match.start()) + 1
                findings.append(Finding("private_path", rel, f"{label} at line {line}"))
    return findings


def is_secret_placeholder(value: str) -> bool:
    normalized = value.strip().lower()
    return (
        normalized in SECRET_PLACEHOLDERS
        or normalized.startswith(("${", "$", "<", "{{"))
        or normalized.endswith((">", "}}"))
    )


def check_secret_assignments(root: Path, files: Iterable[Path]) -> list[Finding]:
    findings: list[Finding] = []
    for path in files:
        rel = relative(path, root)
        if rel == SELF_PATH or rel.startswith(VENDORED_PREFIXES):
            continue
        text = text_for_scan(path)
        if text is None:
            continue
        for match in SECRET_ASSIGNMENT.finditer(text):
            if is_secret_placeholder(match.group("value")):
                continue
            line = text.count("\n", 0, match.start()) + 1
            key = match.group("key").lower()
            findings.append(Finding("possible_secret", rel, f"quoted {key} assignment at line {line}"))
    return findings


def markdown_files(root: Path, files: Iterable[Path]) -> list[Path]:
    return [
        path
        for path in files
        if path.suffix.lower() == ".md"
        and path.is_file()
        and not relative(path, root).startswith(VENDORED_PREFIXES)
    ]


def clean_link_target(value: str) -> str:
    target = value.strip().split(maxsplit=1)[0].strip("<>")
    return target.split("#", maxsplit=1)[0]


def check_markdown_links(root: Path, files: Iterable[Path]) -> list[Finding]:
    findings: list[Finding] = []
    for path in markdown_files(root, files):
        text = path.read_text(encoding="utf-8")
        for match in MARKDOWN_LINK.finditer(text):
            raw_target = match.group(1)
            target = clean_link_target(raw_target)
            if not target or "://" in target or target.startswith(("mailto:", "#")):
                continue
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                line = text.count("\n", 0, match.start()) + 1
                findings.append(
                    Finding(
                        "markdown_link",
                        relative(path, root),
                        f"missing target {target!r} at line {line}",
                    )
                )
    return findings


def check_python_syntax(root: Path, files: Iterable[Path]) -> list[Finding]:
    findings: list[Finding] = []
    for path in files:
        if path.suffix != ".py":
            continue
        text = text_for_scan(path)
        if text is None:
            continue
        try:
            compile(text, str(path), "exec")
        except SyntaxError as exc:
            findings.append(Finding("python_syntax", relative(path, root), str(exc)))
    return findings


def check_shell_syntax(root: Path, files: Iterable[Path]) -> list[Finding]:
    findings: list[Finding] = []
    for path in files:
        if path.suffix != ".sh":
            continue
        completed = subprocess.run(["bash", "-n", str(path)], check=False, capture_output=True, text=True)
        if completed.returncode != 0:
            detail = completed.stderr.strip() or f"bash -n exited {completed.returncode}"
            findings.append(Finding("shell_syntax", relative(path, root), detail))
    return findings


def run_checks(root: Path) -> tuple[list[Path], list[Finding]]:
    root = root.resolve()
    files = git_visible_files(root)
    findings: list[Finding] = []
    findings.extend(check_required_paths(root))
    findings.extend(check_file_boundaries(root, files))
    findings.extend(check_private_paths(root, files))
    findings.extend(check_secret_assignments(root, files))
    findings.extend(check_markdown_links(root, files))
    findings.extend(check_python_syntax(root, files))
    findings.extend(check_shell_syntax(root, files))
    return files, findings


def main() -> None:
    args = parse_args()
    files, findings = run_checks(args.root)
    report = {
        "root": str(args.root.resolve()),
        "public_file_count": len(files),
        "finding_count": len(findings),
        "findings": [asdict(finding) for finding in findings],
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Public files checked: {len(files)}")
        if findings:
            for finding in findings:
                print(f"[{finding.check}] {finding.path}: {finding.detail}")
        else:
            print("Open-source readiness checks passed.")
    if findings:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
