"""PyTorch datasets for the 512x512 four-direction polarization dataset.

All datasets return four-angle tensors with angle order (0, 45, 90, 135).
Default layout is ``chw``: shape (4, 3, H, W), float32 scaled to [0, 1].
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .manifest import ANGLES, PolarManifest

_LAYOUTS = ("chw", "hwc", "flat")


def _load_angles(
    paths: dict[str, Path],
    *,
    layout: str = "chw",
    dtype: torch.dtype = torch.float32,
    scale: float | None = 1.0 / 255.0,
) -> torch.Tensor:
    if layout not in _LAYOUTS:
        raise ValueError(f"layout must be one of {_LAYOUTS}, got {layout!r}")
    if scale is not None and not dtype.is_floating_point:
        raise ValueError("scale requires a floating dtype; pass scale=None for uint8")

    arrays = [
        np.asarray(Image.open(paths[a]).convert("RGB"), dtype=np.uint8)
        for a in ANGLES
    ]
    arr = np.stack(arrays, axis=0)  # (4, H, W, 3)
    if layout == "hwc":
        out = arr
    elif layout == "chw":
        out = np.transpose(arr, (0, 3, 1, 2))  # (4, 3, H, W)
    else:  # flat: 4 angles x 3 RGB channels on the leading dimension
        chw = np.transpose(arr, (0, 3, 1, 2))
        out = chw.reshape(chw.shape[0] * chw.shape[1], chw.shape[2], chw.shape[3])

    if scale is not None:
        out = out.astype(np.float32) * float(scale)
    tensor = torch.from_numpy(np.ascontiguousarray(out))
    if tensor.dtype != dtype:
        tensor = tensor.to(dtype)
    return tensor


class PolarPairDataset(Dataset):
    """Paired polar_input -> ground_truth dataset (one 4-angle group per item)."""

    def __init__(
        self,
        root=None,
        *,
        manifest: PolarManifest | None = None,
        split=None,
        scene_ids=None,
        deduplicate_capture_ids: bool = False,
        layout: str = "chw",
        dtype: torch.dtype = torch.float32,
        scale: float | None = 1.0 / 255.0,
    ) -> None:
        self.manifest = manifest or PolarManifest(root)
        self.layout = layout
        self.dtype = dtype
        self.scale = scale
        self.pairs = self.manifest.filter_pairs(
            split=split,
            scene_ids=scene_ids,
            deduplicate_capture_ids=deduplicate_capture_ids,
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict:
        pair = self.pairs[index]
        polar = self.manifest.get_sample(pair["polar_id"])
        gt = self.manifest.get_sample(pair["gt_id"])
        polar_paths = self.manifest.sample_paths(polar)
        gt_paths = self.manifest.sample_paths(gt)
        return {
            "id": pair["id"],
            "scene_id": str(pair["scene_id"]),
            "split": pair.get("split"),
            "capture_id": pair.get("capture_id"),
            "timestamp": pair.get("timestamp"),
            "polar_id": pair["polar_id"],
            "gt_id": pair["gt_id"],
            "polar": _load_angles(
                polar_paths, layout=self.layout, dtype=self.dtype, scale=self.scale
            ),
            "gt": _load_angles(
                gt_paths, layout=self.layout, dtype=self.dtype, scale=self.scale
            ),
            "polar_paths": [str(polar_paths[a]) for a in ANGLES],
            "gt_paths": [str(gt_paths[a]) for a in ANGLES],
        }


class PolarGroupDataset(Dataset):
    """Single four-direction group dataset (filter by role/split/scene)."""

    def __init__(
        self,
        root=None,
        *,
        manifest: PolarManifest | None = None,
        role=None,
        split=None,
        scene_ids=None,
        layout: str = "chw",
        dtype: torch.dtype = torch.float32,
        scale: float | None = 1.0 / 255.0,
    ) -> None:
        self.manifest = manifest or PolarManifest(root)
        self.layout = layout
        self.dtype = dtype
        self.scale = scale
        self.samples = self.manifest.filter_samples(
            role=role, split=split, scene_ids=scene_ids
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        paths = self.manifest.sample_paths(sample)
        return {
            "id": sample["id"],
            "role": sample.get("role"),
            "scene_id": str(sample.get("scene_id")),
            "split": sample.get("split"),
            "capture_id": sample.get("capture_id"),
            "timestamp": sample.get("timestamp"),
            "angles": _load_angles(
                paths, layout=self.layout, dtype=self.dtype, scale=self.scale
            ),
            "paths": [str(paths[a]) for a in ANGLES],
        }


class PolarSceneDataset(Dataset):
    """Scene-level dataset: all polar inputs of a scene plus its single GT group.

    Each item has a variable number of polar tensors, so use ``scene_collate_fn``
    (or read items one at a time) instead of PyTorch's default collator.
    """

    def __init__(
        self,
        root=None,
        *,
        manifest: PolarManifest | None = None,
        split=None,
        scene_ids=None,
        deduplicate_capture_ids: bool = False,
        layout: str = "chw",
        dtype: torch.dtype = torch.float32,
        scale: float | None = 1.0 / 255.0,
    ) -> None:
        self.manifest = manifest or PolarManifest(root)
        self.layout = layout
        self.dtype = dtype
        self.scale = scale
        pairs = self.manifest.filter_pairs(
            split=split,
            scene_ids=scene_ids,
            deduplicate_capture_ids=deduplicate_capture_ids,
        )
        grouped: dict[str, list[dict]] = defaultdict(list)
        for p in pairs:
            grouped[str(p["scene_id"])].append(p)
        self.scenes = [
            {"scene_id": sid, "split": grouped[sid][0].get("split"), "pairs": grouped[sid]}
            for sid in sorted(grouped, key=int)
        ]

    def __len__(self) -> int:
        return len(self.scenes)

    def __getitem__(self, index: int) -> dict:
        entry = self.scenes[index]
        pairs = entry["pairs"]
        gt_id = pairs[0]["gt_id"]
        gt_sample = self.manifest.get_sample(gt_id)
        gt_paths = self.manifest.sample_paths(gt_sample)

        polar_tensors = []
        polar_ids = []
        polar_paths_all = []
        capture_ids = []
        timestamps = []
        for p in pairs:
            ps = self.manifest.get_sample(p["polar_id"])
            paths = self.manifest.sample_paths(ps)
            polar_tensors.append(
                _load_angles(paths, layout=self.layout, dtype=self.dtype, scale=self.scale)
            )
            polar_ids.append(p["polar_id"])
            polar_paths_all.append([str(paths[a]) for a in ANGLES])
            capture_ids.append(p.get("capture_id"))
            timestamps.append(p.get("timestamp"))

        return {
            "scene_id": entry["scene_id"],
            "split": entry["split"],
            "gt_id": gt_id,
            "gt": _load_angles(
                gt_paths, layout=self.layout, dtype=self.dtype, scale=self.scale
            ),
            "gt_paths": [str(gt_paths[a]) for a in ANGLES],
            "polar": polar_tensors,
            "polar_ids": polar_ids,
            "polar_paths": polar_paths_all,
            "capture_ids": capture_ids,
            "timestamps": timestamps,
        }


def scene_collate_fn(batch: list[dict]) -> list[dict]:
    """Collate function for PolarSceneDataset (keeps per-scene variable lists)."""
    return batch
