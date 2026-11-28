"""Exact-time, causal history selection and seek-only current-label access."""

import json
from collections import defaultdict
from pathlib import Path

from .schema import FORMAT, Anchor, DetectionTargets, HistoryPolicy, SensorFrame, TemporalSample, check_sample


def read_jsonl(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


class TemporalIndex:
    def __init__(self, root, domain, split, *, policy=None, allow_targets=False, phases=(0, 1, 2, 3, 4)):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if self.manifest.get("format") != FORMAT or self.manifest.get("status") != "complete":
            raise ValueError("Incomplete or unsupported infos")
        if domain not in ("gt", "virtual") or split not in ("train", "val", "test"):
            raise ValueError("Unknown domain or split")
        if not phases or len(set(phases)) != len(phases) or any(p not in range(5) for p in phases):
            raise ValueError("Invalid phases")
        self.policy = policy or HistoryPolicy()
        self.allow_targets = allow_targets
        self.prefix = f"{domain}_{split}"
        self.frames = {}
        self.scenes = defaultdict(dict)
        for row in read_jsonl(self.root / f"{self.prefix}.frames.jsonl"):
            frame = SensorFrame(**row)  # Unknown fields (including annotations) are rejected.
            scene = self.scenes[frame.source_scene]
            if frame.frame_id in self.frames or frame.timestamp_us in scene:
                raise ValueError("Duplicate frame identity or timestamp")
            if (frame.domain, frame.split) != (domain, split):
                raise ValueError("Frame belongs to another domain/split")
            self.frames[frame.frame_id] = frame
            scene[frame.timestamp_us] = frame
        self.anchors = []
        seen = set()
        for row in read_jsonl(self.root / f"{self.prefix}.anchors.jsonl"):
            anchor = Anchor(**row)
            frame = self.frames[anchor.frame_id]
            if anchor.frame_id in seen or anchor.phase != frame.frame_index % 5:
                raise ValueError("Duplicate anchor or incorrect phase")
            if anchor.sequence_id != f"{domain}:{frame.source_scene}:phase{anchor.phase}":
                raise ValueError("Incorrect phase sequence identity")
            seen.add(anchor.frame_id)
            if anchor.phase in phases:
                self.anchors.append(anchor)
        if seen != set(self.frames):
            raise ValueError("Five-phase anchors do not cover every source frame exactly once")
        self._anchor_ids = {a.frame_id for a in self.anchors}
        self._offsets = None

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, index):
        anchor = self.anchors[index]
        current = self.frames[anchor.frame_id]
        scene = self.scenes[current.source_scene]
        first = min(scene)
        frames, valid = [], []
        for offset in self.policy.offsets_us:
            timestamp = current.timestamp_us + offset
            present = timestamp in scene
            if not present and not (timestamp < first and self.policy.missing == "repeat_first"):
                raise ValueError(f"Missing history at {timestamp} for {current.frame_id}")
            frames.append(scene[timestamp] if present else scene[first])
            valid.append(present)
        sample = TemporalSample(anchor, tuple(frames), tuple(valid), self.policy)
        check_sample(sample)
        return sample

    def targets(self, sample):
        if not self.allow_targets:
            raise PermissionError("Label access disabled; evaluation input must be sensor-only")
        check_sample(sample)
        if sample.current.frame_id not in self._anchor_ids:
            raise ValueError("Sample is not an anchor in this index")
        if self._offsets is None:
            self._offsets = json.loads((self.root / f"{self.prefix}.target_offsets.json").read_text())
        with (self.root / f"{self.prefix}.targets.jsonl").open("rb") as stream:
            stream.seek(self._offsets[sample.current.frame_id])
            target = DetectionTargets(**json.loads(stream.readline()))
        check_sample(sample, target)
        return target

    def protocol(self):
        return dict(format=FORMAT, domain_split=self.prefix, offsets_us=self.policy.offsets_us,
                    missing_history=self.policy.missing, labels="current_anchor_only",
                    evaluation="fixed_window", manifest=self.manifest)
