#!/usr/bin/env python3
"""Build the 512x512 ECCV2020 dataset manifest for PolarDatasetECCV2020."""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

NEW = Path(r"E:\PolarDataset\PolarDatasetECCV2020")
OLD_MANIFEST = Path(r"E:\PolarDataset\PolarUnifiedDataset\dataset.json")
ANGLES = ("0", "45", "90", "135")


def parse_ts(cid: str) -> str:
    m = re.match(r"^LUCID_PHX050S-Q_\d+__(\d{17})_image\d+$", cid)
    if not m:
        raise ValueError(cid)
    ts = m.group(1)
    return (
        f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]}T"
        f"{ts[8:10]}:{ts[10:12]}:{ts[12:14]}.{ts[14:17]}"
    )


def split_of(scene_id: str) -> str:
    i = int(scene_id)
    return "train" if i <= 20 else ("val" if i <= 23 else "test")


def main() -> None:
    if not OLD_MANIFEST.is_file():
        raise SystemExit(f"missing old manifest: {OLD_MANIFEST}")
    old = json.loads(OLD_MANIFEST.read_text(encoding="utf-8"))
    by_cid = {
        s["capture_id"]: s
        for s in old["samples"]
        if s.get("source") == "real_lucid" and s.get("capture_id")
    }

    polar_root = NEW / "derived_512" / "polar"
    gt_root = NEW / "derived_512" / "gt"
    polar_scenes = sorted((int(d) for d in os.listdir(polar_root)), key=int)
    gt_scenes = sorted((int(d) for d in os.listdir(gt_root)), key=int)

    samples: list[dict] = []
    pairs: list[dict] = []
    gt_by_scene: dict[str, dict] = {}

    # Ground-truth samples first so that polar samples can reference them.
    for sc in gt_scenes:
        scs = str(sc)
        cids = sorted(os.listdir(gt_root / scs))
        if len(cids) != 1:
            raise RuntimeError(f"expected one GT capture for scene {scs}: {cids}")
        cid = cids[0]
        angles = {a: f"derived_512/gt/{scs}/{cid}/{a}deg.png" for a in ANGLES}
        for a, p in angles.items():
            if not (NEW / p).is_file():
                raise FileNotFoundError(NEW / p)
        sid = f"scene/{scs}/gt/{cid}"
        s = {
            "id": sid,
            "source": "real_lucid_512_derived",
            "role": "ground_truth",
            "scene_id": scs,
            "split": split_of(scs),
            "capture_id": cid,
            "timestamp": parse_ts(cid),
            "condition": "without_glass",
            "category": None,
            "width": 512,
            "height": 512,
            "channels": 3,
            "bit_depth": 8,
            "format": "png",
            "angles_deg": angles,
            "original_fullres_angles": by_cid[cid]["original_angles"] if cid in by_cid else None,
            "paired_polar_ids": [],
        }
        gt_by_scene[scs] = s
        samples.append(s)

    for sc in polar_scenes:
        scs = str(sc)
        if scs not in gt_by_scene:
            raise RuntimeError(f"polar scene {scs} has no GT sample")
        cids = sorted(os.listdir(polar_root / scs))
        gt_id = gt_by_scene[scs]["id"]
        for cid in cids:
            angles = {a: f"derived_512/polar/{scs}/{cid}/{a}deg.png" for a in ANGLES}
            for a, p in angles.items():
                if not (NEW / p).is_file():
                    raise FileNotFoundError(NEW / p)
            sid = f"scene/{scs}/polar/{cid}"
            s = {
                "id": sid,
                "source": "real_lucid_512_derived",
                "role": "polar_input",
                "scene_id": scs,
                "split": split_of(scs),
                "capture_id": cid,
                "timestamp": parse_ts(cid),
                "condition": "default",
                "category": None,
                "width": 512,
                "height": 512,
                "channels": 3,
                "bit_depth": 8,
                "format": "png",
                "angles_deg": angles,
                "original_fullres_angles": by_cid[cid]["original_angles"] if cid in by_cid else None,
                "paired_gt_id": gt_id,
            }
            samples.append(s)
            gt_by_scene[scs]["paired_polar_ids"].append(sid)
            pairs.append(
                {
                    "id": f"pair/{scs}/{cid}",
                    "scene_id": scs,
                    "split": split_of(scs),
                    "polar_id": sid,
                    "gt_id": gt_id,
                    "capture_id": cid,
                    "timestamp": parse_ts(cid),
                }
            )

    samples.sort(
        key=lambda s: (
            int(s["scene_id"]),
            0 if s["role"] == "polar_input" else 1,
            s["capture_id"],
        )
    )
    pairs.sort(key=lambda p: (int(p["scene_id"]), p["capture_id"]))

    capture_freq = Counter(p["capture_id"] for p in pairs)
    shared_cids = sorted(cid for cid, n in capture_freq.items() if n > 1)
    gt_only_scenes = sorted(
        {str(sc) for sc in gt_scenes} - {str(sc) for sc in polar_scenes}, key=int
    )

    split_stats = {}
    for sp in ("train", "val", "test"):
        ss = [s for s in samples if s["split"] == sp]
        pp = [p for p in pairs if p["split"] == sp]
        split_stats[sp] = {
            "scenes": [str(i) for i in sorted({int(x["scene_id"]) for x in ss})],
            "samples": len(ss),
            "polar_samples": sum(1 for x in ss if x["role"] == "polar_input"),
            "gt_samples": sum(1 for x in ss if x["role"] == "ground_truth"),
            "pairs": len(pp),
        }

    manifest = {
        "schema": "polar-eccv2020-dataset",
        "schema_version": "2.0",
        "name": "PolarDatasetECCV2020",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "description": (
            "512x512 four-direction polarization dataset for ECCV2020 experiments. "
            "Each sample/group contains four registered images at 0, 45, 90, 135 "
            "degree linear polarizer angles. The dataset provides 255 polar_input "
            "groups across 24 scenes and 26 ground_truth groups across 26 scenes; "
            "255 polar-to-GT pairs are defined explicitly in the 'pairs' array."
        ),
        "root": ".",
        "image_size": {"width": 512, "height": 512},
        "angles_deg": [0, 45, 90, 135],
        "angle_file_names": {a: f"{a}deg.png" for a in ANGLES},
        "color_mode": "RGB",
        "channels": 3,
        "bit_depth": 8,
        "format": "png",
        "angle_semantics": (
            "0/45/90/135 are linear polarizer transmission-axis orientations in "
            "camera pixel coordinates; each file is a 512x512 RGB intensity image."
        ),
        "provenance": {
            "derived_from": "E:/PolarDataset/PolarUnifiedDataset/data/derived_512 (copied to ./derived_512)",
            "original_acquisition_root": "E:/PolarDataset/polar",
            "original_dataset_tree": "realdata/dataset/512/polar and realdata/dataset/512/gt",
            "note": (
                "These 512x512 versions are derived from the 1224x1024 LUCID PHX050S-Q "
                "captures (center crop to square then resize; observed from pixel comparison). "
                "polar_input samples are the with-glass inputs, ground_truth samples are "
                "the without-glass references. Full-resolution and non-realdata sources "
                "remain in PolarUnifiedDataset."
            ),
        },
        "splits": {
            "rule": "scene_id <= 20: train; 21 <= scene_id <= 23: val; 24 <= scene_id <= 26: test",
            "train": split_stats["train"],
            "val": split_stats["val"],
            "test": split_stats["test"],
        },
        "statistics": {
            "scenes_total": len(gt_scenes),
            "scenes_with_polar": len(polar_scenes),
            "polar_samples": sum(1 for s in samples if s["role"] == "polar_input"),
            "gt_samples": sum(1 for s in samples if s["role"] == "ground_truth"),
            "total_samples": len(samples),
            "pairs": len(pairs),
            "unique_polar_capture_ids": len(set(p["capture_id"] for p in pairs)),
            "shared_capture_ids_scene_12_13": shared_cids,
            "gt_only_scenes": gt_only_scenes,
            "by_split": {
                sp: {
                    "samples": split_stats[sp]["samples"],
                    "pairs": split_stats[sp]["pairs"],
                }
                for sp in ("train", "val", "test")
            },
        },
        "samples": samples,
        "pairs": pairs,
    }

    (NEW / "dataset.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote {NEW / 'dataset.json'}")
    print("samples", len(samples), "pairs", len(pairs))
    print("splits", {k: (v["samples"], v["pairs"]) for k, v in split_stats.items()})
    print("shared scene12/13 capture ids:", len(shared_cids))
    print("gt_only_scenes:", gt_only_scenes)


if __name__ == "__main__":
    main()
