#!/usr/bin/env python3
"""Simple non-PyTorch reader for PolarDatasetECCV2020 (requires Pillow + NumPy).

For PyTorch training/evaluation, use the richer ``dataloaders`` package instead.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

ANGLES = ("0", "45", "90", "135")


class PolarDatasetECCV2020:
    def __init__(
        self,
        root: str | Path | None = None,
        *,
        split=None,
        role=None,
        scene_ids=None,
    ) -> None:
        self.root = (
            Path(root).resolve() if root is not None else Path(__file__).resolve().parent
        )
        self.manifest = json.loads(
            (self.root / "dataset.json").read_text(encoding="utf-8")
        )
        self.pairs = self.manifest["pairs"]

        splits = None if split is None else (
            {split} if isinstance(split, str) else {str(s) for s in split}
        )
        roles = None if role is None else (
            {role} if isinstance(role, str) else set(role)
        )
        scenes = None if scene_ids is None else (
            {str(scene_ids)} if isinstance(scene_ids, (str, int)) else {str(s) for s in scene_ids}
        )
        self.samples = []
        for s in self.manifest["samples"]:
            if splits is not None and s.get("split") not in splits:
                continue
            if roles is not None and s.get("role") not in roles:
                continue
            if scenes is not None and str(s.get("scene_id")) not in scenes:
                continue
            self.samples.append(s)

    def __len__(self) -> int:
        return len(self.samples)

    def meta(self, index: int) -> dict:
        return self.samples[index]

    def paths(self, index: int) -> dict[str, Path]:
        s = self.samples[index]
        return {a: self.root / s["angles_deg"][a] for a in ANGLES}

    def __getitem__(self, index: int) -> dict:
        s = self.samples[index]
        paths = self.paths(index)
        angles = np.stack(
            [np.asarray(Image.open(paths[a]).convert("RGB")) for a in ANGLES],
            axis=0,
        )  # (4, H, W, 3) uint8
        return {
            "id": s["id"],
            "angles": angles,
            "paths": [str(paths[a]) for a in ANGLES],
            "meta": s,
        }


# Backward-compatible alias for code written against the previous loader.
PolarUnifiedDataset = PolarDatasetECCV2020


if __name__ == "__main__":
    ds = PolarDatasetECCV2020()
    print(f"samples: {len(ds)}  pairs: {len(ds.pairs)}")
    print("splits:", ds.manifest["statistics"]["by_split"])
    item = ds[0]
    print("first sample:", item["id"], item["angles"].shape, item["angles"].dtype)
