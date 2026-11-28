"""Fetch separately licensed E2E sources at pinned revisions, never overwrite."""
import argparse
import json
import subprocess
from pathlib import Path


def fetch(model, accept_upstream_terms=False):
    root = Path(__file__).resolve().parents[1]
    spec = json.loads((root / "sources.json").read_text())[model]
    if not accept_upstream_terms:
        raise ValueError("Review upstream terms first, then use --accept-upstream-terms")
    destination = root / model / "upstream"
    if destination.exists():
        raise FileExistsError(destination)
    subprocess.run(["git", "clone", "--no-checkout", spec["repository"], str(destination)], check=True)
    subprocess.run(["git", "-C", str(destination), "checkout", "--detach", spec["revision"]], check=True)
    actual = subprocess.check_output(["git", "-C", str(destination), "rev-parse", "HEAD"], text=True).strip()
    if actual != spec["revision"]:
        raise ValueError("Fetched revision mismatch")
    print(f"Fetched {model} at {actual}; no environment installed or training started")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("bev_planner", "gaussianad"), required=True)
    parser.add_argument("--accept-upstream-terms", action="store_true")
    args = parser.parse_args()
    fetch(args.model, args.accept_upstream_terms)
