"""Manifest helpers for PolarDatasetECCV2020."""

from __future__ import annotations

import json
import os
from pathlib import Path

ANGLES = ("0", "45", "90", "135")
DEFAULT_ROOT = Path(
    os.environ.get("POLAR_ECCV2020_ROOT", r"E:\PolarDataset\PolarDatasetECCV2020")
)


def _as_set(value):
    if value is None:
        return None
    if isinstance(value, (str, int)):
        return {str(value)}
    return {str(v) for v in value}


class PolarManifest:
    """Read-only accessor for dataset.json (samples, pairs, splits)."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root).resolve() if root is not None else DEFAULT_ROOT
        self.manifest_path = self.root / "dataset.json"
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"dataset.json not found: {self.manifest_path}")
        self.data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.samples: list[dict] = list(self.data["samples"])
        self.pairs: list[dict] = list(self.data["pairs"])
        self.samples_by_id = {s["id"]: s for s in self.samples}
        self.pairs_by_id = {p["id"]: p for p in self.pairs}

    @property
    def splits(self) -> dict:
        return self.data["splits"]

    def get_sample(self, sample_id: str) -> dict:
        return self.samples_by_id[sample_id]

    def get_pair(self, pair_id: str) -> dict:
        return self.pairs_by_id[pair_id]

    def sample_paths(self, sample: str | dict) -> dict[str, Path]:
        s = self.samples_by_id[sample] if isinstance(sample, str) else sample
        return {a: self.root / s["angles_deg"][a] for a in ANGLES}

    def filter_samples(
        self,
        *,
        role: str | list[str] | None = None,
        split: str | list[str] | None = None,
        scene_ids: str | int | list[str | int] | None = None,
    ) -> list[dict]:
        roles = _as_set(role)
        splits = _as_set(split)
        scenes = _as_set(scene_ids)
        out = []
        for s in self.samples:
            if roles is not None and s.get("role") not in roles:
                continue
            if splits is not None and s.get("split") not in splits:
                continue
            if scenes is not None and str(s.get("scene_id")) not in scenes:
                continue
            out.append(s)
        return out

    def filter_pairs(
        self,
        *,
        split: str | list[str] | None = None,
        scene_ids: str | int | list[str | int] | None = None,
        deduplicate_capture_ids: bool = False,
    ) -> list[dict]:
        splits = _as_set(split)
        scenes = _as_set(scene_ids)
        out = []
        seen_capture_ids = set()
        for p in self.pairs:
            if splits is not None and p.get("split") not in splits:
                continue
            if scenes is not None and str(p.get("scene_id")) not in scenes:
                continue
            if deduplicate_capture_ids:
                cid = p.get("capture_id")
                if cid in seen_capture_ids:
                    continue
                seen_capture_ids.add(cid)
            out.append(p)
        return out
