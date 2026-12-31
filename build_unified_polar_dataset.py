#!/usr/bin/env python3
"""Build a unified four-direction polarization dataset from E:/PolarDataset/polar.

The output dataset uses NTFS hardlinks where possible, so the canonical tree does
not consume extra disk space on the same volume. dataset.json is the authoritative
manifest; README.md and loader.py are generated alongside it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image

ROOT = Path(r"E:\PolarDataset\polar")
OUT = Path(r"E:\PolarDataset\PolarUnifiedDataset")
ANGLES = ("0", "45", "90", "135")
ANGLE_SET = set(ANGLES)

LUCID_RE = re.compile(
    r"^(?P<cid>LUCID_PHX050S-Q_\d+__(?P<ts>\d{17})_image\d+)_(?P<ang>0|45|90|135)d\.png$"
)
PLAIN_RE = re.compile(r"^(?P<stem>.+)_(?P<ang>0|45|90|135)\.png$")
TIFF_RE = re.compile(r"^(?P<stem>.+)_(?P<ang>000|045|090|135)\.tiff$")

LAB = [
    "plant", "fakefruit", "dinosaur", "bottles", "ball", "pomegranate",
    "plastik", "mirrorcard", "tools", "plastikcomp", "mirrorphone",
    "glasscube", "funnel", "fruit2", "einstein", "camera",
    "caligraphset", "cablelid", "blackstuff", "kettle",
]
INDOOR = [
    "woodwall", "screen", "lock", "door", "chairs", "floor", "paint",
    "printer", "drinkingfountain", "monitors",
]
CROSS = [
    "scotch", "plate", "glassplasticcomp", "glasscontainer", "cover",
    "penstand", "cellphonecases", "carrier", "ruler", "containers",
]
CATEGORY = {s: "lab" for s in LAB}
CATEGORY.update({s: "indoor" for s in INDOOR})
CATEGORY.update({s: "cross_polarization" for s in CROSS})

SYNTH_PATTERN_RE = re.compile(
    r"^(?P<target>USAF1951|ISO12233plain|ISO12233wedges)_"
    r"(?:(?P<axis_a>horizontal|vertical|diagonal-45|diagonal45)_?DoLP_constAoLP"
    r"|constDoLP_(?P<axis_b>horizontal|vertical|diagonal-45|diagonal45)AoLP)$"
)


def rel(p: Path, base: Path = ROOT) -> str:
    return p.relative_to(base).as_posix()


def out_rel(p: Path) -> str:
    return p.relative_to(OUT).as_posix()


def link_file(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    if dst.stat().st_size != src.stat().st_size:
        raise RuntimeError(f"size mismatch after link: {src} -> {dst}")


def parse_lucid(cid: str):
    m = re.match(r"^LUCID_PHX050S-Q_\d+__(\d{17})_image(\d+)$", cid)
    if not m:
        raise ValueError(cid)
    ts = m.group(1)
    iso = (
        f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]}T"
        f"{ts[8:10]}:{ts[10:12]}:{ts[12:14]}.{ts[14:17]}"
    )
    date = f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]}"
    return iso, date


def collect_lucid_dir(base: Path):
    """Return {capture_id: {angle: Path}} for LUCID four-angle PNGs."""
    groups: dict[str, dict[str, Path]] = defaultdict(dict)
    for p in base.rglob("*.png"):
        m = LUCID_RE.match(p.name)
        if not m:
            continue
        cid, ang = m.group("cid"), m.group("ang")
        if ang in groups[cid]:
            raise RuntimeError(f"duplicate capture/angle under {base}: {cid} {ang}")
        groups[cid][ang] = p
    return groups


def collect_plain_dir(base: Path, stem_of_scene: bool = True):
    groups: dict[str, dict[str, Path]] = defaultdict(dict)
    for p in base.iterdir():
        if not p.is_file():
            continue
        m = PLAIN_RE.match(p.name)
        if not m:
            continue
        stem, ang = m.group("stem"), m.group("ang")
        groups[stem][ang] = p
    return groups


def image_meta(p: Path):
    with Image.open(p) as im:
        mode = im.mode
        w, h = im.size
    channels = {"L": 1, "RGB": 3, "RGBA": 4, "I;16": 1, "I": 1}.get(mode)
    bit = 16 if mode in ("I;16", "I") else 8
    return {"width": w, "height": h, "channels": channels, "bit_depth": bit, "mode": mode}


def synth_meta(scene: str):
    m = SYNTH_PATTERN_RE.match(scene)
    if not m:
        return {}
    axis = m.group("axis_a") or m.group("axis_b")
    axis = axis.replace("horizonal", "horizontal")
    mode = "const_AoLP_gradient_DoLP" if m.group("axis_a") else "const_DoLP_gradient_AoLP"
    return {"target": m.group("target"), "axis": axis, "mode": mode}


def build(force: bool):
    if OUT.exists():
        if not force:
            raise SystemExit(f"Output already exists: {OUT} (use --force to rebuild)")
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    (OUT / "data").mkdir()

    samples: list[dict] = []
    linked_files: set[str] = set()

    def add_file_link(src: Path, dst_rel: str) -> str:
        dst = OUT / dst_rel
        link_file(src, dst)
        linked_files.add(dst_rel)
        return dst_rel

    def add_sample(
        *,
        sid: str,
        source: str,
        group: str,
        role: str,
        orig_angles: dict[str, Path],
        dst_dir_rel: str,
        scene: str | None = None,
        category: str | None = None,
        condition: str | None = None,
        capture_id: str | None = None,
        timestamp: str | None = None,
        scene_ids: list[str] | None = None,
        scene_assignments: list[dict] | None = None,
        extra: dict | None = None,
    ) -> dict:
        if set(orig_angles) != ANGLE_SET:
            raise RuntimeError(f"incomplete sample {sid}: {sorted(orig_angles)}")
        angles_rel = {}
        for a in ANGLES:
            angles_rel[a] = add_file_link(
                orig_angles[a], f"{dst_dir_rel}/{a}deg.png"
            )
        metas = [image_meta(orig_angles[a]) for a in ANGLES]
        if any(
            (m["width"], m["height"], m["channels"], m["bit_depth"], m["mode"])
            != (metas[0]["width"], metas[0]["height"], metas[0]["channels"],
                metas[0]["bit_depth"], metas[0]["mode"])
            for m in metas
        ):
            raise RuntimeError(f"inconsistent angle image formats in {sid}: {metas}")
        meta = metas[0]
        s = {
            "id": sid,
            "source": source,
            "group": group,
            "role": role,
            "scene": scene,
            "scene_ids": scene_ids if scene_ids is not None else ([] if scene is None else [str(scene)]),
            "category": category,
            "condition": condition,
            "capture_id": capture_id,
            "timestamp": timestamp,
            "width": meta["width"],
            "height": meta["height"],
            "channels": meta["channels"],
            "bit_depth": meta["bit_depth"],
            "format": "png",
            "angles_deg": angles_rel,
            "original_angles": {a: rel(orig_angles[a]) for a in ANGLES},
        }
        if scene_assignments is not None:
            s["scene_assignments"] = scene_assignments
        if extra:
            s.update(extra)
        samples.append(s)
        return s

    # ------------------------------------------------------------------
    # 1. Real LUCID captures: deduplicated cumulative snapshots + ghost +
    #    anglescene + RGB.
    # ------------------------------------------------------------------
    raw_groups: dict[str, dict[str, Path]] = defaultdict(dict)
    raw_dirs: dict[str, set[str]] = defaultdict(set)
    raw_condition: dict[str, set[str]] = defaultdict(set)

    for snap in ("feb23", "feb24", "feb28", "feb29"):
        base = ROOT / "realdata" / snap
        groups = collect_lucid_dir(base)
        for cid, amap in groups.items():
            if set(amap) != ANGLE_SET:
                raise RuntimeError(f"incomplete raw capture {snap}/{cid}: {sorted(amap)}")
            # Keep the feb29 copy as the canonical original path: it contains
            # every deduplicated capture.
            if snap == "feb29":
                for a, p in amap.items():
                    raw_groups[cid][a] = p
            raw_dirs[cid].add(rel(amap["0"].parent))
            cond = (
                "without_glass"
                if "without" in rel(amap["0"].parent).lower()
                else "default"
            )
            raw_condition[cid].add(cond)

    if len(raw_groups) != 299:
        raise RuntimeError(f"expected 299 unique raw captures, got {len(raw_groups)}")
    for cid, conds in raw_condition.items():
        if len(conds) != 1:
            raise RuntimeError(f"mixed condition for {cid}: {conds}")
    raw_condition = {k: next(iter(v)) for k, v in raw_condition.items()}

    # Scene labels / 512 variants from realdata/dataset.
    polar_assign: dict[str, list[dict]] = defaultdict(list)
    gt_assign: dict[str, list[dict]] = defaultdict(list)

    ds = ROOT / "realdata" / "dataset"
    for scene_dir in sorted((ds / "polar").iterdir(), key=lambda p: int(p.name)):
        if not scene_dir.is_dir():
            continue
        scene = scene_dir.name
        groups = collect_lucid_dir(scene_dir)
        groups512 = collect_lucid_dir(ds / "512" / "polar" / scene)
        if set(groups) != set(groups512):
            raise RuntimeError(f"polar vs 512/polar mismatch scene {scene}")
        for cid, amap in groups.items():
            if set(amap) != ANGLE_SET or set(groups512[cid]) != ANGLE_SET:
                raise RuntimeError(f"incomplete polar group {scene}/{cid}")
            a512 = {}
            for a in ANGLES:
                a512[a] = add_file_link(
                    groups512[cid][a],
                    f"data/derived_512/polar/{scene}/{cid}/{a}deg.png",
                )
            polar_assign[cid].append(
                {
                    "scene_id": scene,
                    "role": "polar_input",
                    "angles_512_deg": a512,
                    "original_512_dir": rel((ds / "512" / "polar" / scene)),
                }
            )

    # GT full-res directory covers scenes 1..26 except 9 and 15; those two
    # exist in 512/gt and map to raw captures in the complete raw set.
    gt_full_groups: dict[str, dict[str, Path]] = {}
    for scene_dir in sorted((ds / "gt").iterdir(), key=lambda p: int(p.name)):
        if not scene_dir.is_dir():
            continue
        scene = scene_dir.name
        g = collect_lucid_dir(scene_dir)
        if len(g) != 1:
            raise RuntimeError(f"expected one GT group in {scene_dir}, got {len(g)}")
        cid, amap = next(iter(g.items()))
        if set(amap) != ANGLE_SET:
            raise RuntimeError(f"incomplete GT group {scene}/{cid}")
        gt_full_groups[scene] = {cid: amap}

    for scene in ("9", "15"):
        g = collect_lucid_dir(ds / "512" / "gt" / scene)
        if len(g) != 1:
            raise RuntimeError(f"expected one 512 GT group for scene {scene}")
        cid, amap = next(iter(g.items()))
        if set(amap) != ANGLE_SET:
            raise RuntimeError(f"incomplete 512 GT group {scene}/{cid}")
        gt_full_groups[scene] = {cid: amap}

    if sorted(int(s) for s in gt_full_groups) != list(range(1, 27)):
        raise RuntimeError(f"GT scenes incomplete: {sorted(gt_full_groups)}")

    for scene, gmap in gt_full_groups.items():
        cid = next(iter(gmap))
        g512 = collect_lucid_dir(ds / "512" / "gt" / scene)
        if cid not in g512 or set(g512[cid]) != ANGLE_SET:
            raise RuntimeError(f"512 GT missing for scene {scene}/{cid}")
        a512 = {}
        for a in ANGLES:
            a512[a] = add_file_link(
                g512[cid][a], f"data/derived_512/gt/{scene}/{cid}/{a}deg.png"
            )
        gt_assign[cid].append(
            {
                "scene_id": scene,
                "role": "ground_truth",
                "angles_512_deg": a512,
                "original_512_dir": rel((ds / "512" / "gt" / scene)),
            }
        )

    # Validate all scene references are in raw captures.
    for cid in set(polar_assign) | set(gt_assign):
        if cid not in raw_groups:
            raise RuntimeError(f"scene assignment references unknown raw capture: {cid}")
    if sum(len(v) for v in polar_assign.values()) != 255:
        raise RuntimeError("expected 255 polar assignments")
    if sum(len(v) for v in gt_assign.values()) != 26:
        raise RuntimeError("expected 26 GT assignments")

    # Extra real LUCID groups: ghost, anglescene, RGB.
    extra_real_specs = [
        ("ghost", ROOT / "realdata" / "dataset" / "ghost"),
        ("anglescene", ROOT / "anglescene"),
        ("rgb", ROOT / "RGB"),
    ]
    extra_group: dict[str, str] = {}
    for group, base in extra_real_specs:
        groups = collect_lucid_dir(base)
        if not groups:
            raise RuntimeError(f"no LUCID groups found in {base}")
        for cid, amap in groups.items():
            if set(amap) != ANGLE_SET:
                raise RuntimeError(f"incomplete extra capture {base}/{cid}")
            if cid in raw_groups:
                raise RuntimeError(f"extra capture duplicates raw capture: {cid}")
            raw_groups[cid] = amap
            raw_dirs[cid] = {rel(base)}
            raw_condition[cid] = None  # type: ignore[assignment]
            extra_group[cid] = group

    # Add all real LUCID samples.
    for cid in sorted(raw_groups):
        iso_ts, date = parse_lucid(cid)
        assignments = polar_assign.get(cid, []) + gt_assign.get(cid, [])
        roles = {a["role"] for a in assignments}
        if "ground_truth" in roles:
            role = "ground_truth"
        elif "polar_input" in roles:
            role = "polar_input"
        else:
            role = "capture"
        scene_ids = sorted({a["scene_id"] for a in assignments}, key=int)
        group = extra_group.get(cid)
        if group is None:
            group = "raw_snapshots"
        add_sample(
            sid=f"real_lucid/{cid}",
            source="real_lucid",
            group=group,
            role=role,
            orig_angles=raw_groups[cid],
            dst_dir_rel=f"data/real_lucid/{date}/{cid}",
            condition=raw_condition[cid],
            capture_id=cid,
            timestamp=iso_ts,
            scene_ids=scene_ids,
            scene_assignments=assignments,
            extra={
                "original_dirs": sorted(raw_dirs[cid]),
            },
        )

    # ------------------------------------------------------------------
    # 2. GroundTruth20181211 real scenes (38) and synthetic scenes (24).
    # ------------------------------------------------------------------
    gt_root = ROOT / "GroundTruth20181211"
    gt_synth_names = sorted(
        d.name for d in gt_root.iterdir()
        if d.is_dir() and d.name.startswith(("USAF1951", "ISO12233"))
    )
    if len(gt_synth_names) != 24:
        raise RuntimeError(f"expected 24 GT synthetic scenes, got {len(gt_synth_names)}")
    gt_real_names = sorted(
        d.name for d in gt_root.iterdir()
        if d.is_dir()
        and d.name not in gt_synth_names
        and d.name not in ("Kettle", "Plant")
    )
    if len(gt_real_names) != 38:
        raise RuntimeError(f"expected 38 GT real scenes, got {len(gt_real_names)}")

    for scene in gt_real_names:
        d = gt_root / scene
        orig = {a: d / f"{scene}_{a}.png" for a in ANGLES}
        dst = f"data/groundtruth20181211/real/{scene}"
        raw_side = {}
        for a in ANGLES:
            raw_side[a] = add_file_link(
                d / f"{scene}_{a}.raw", f"{dst}/raw/{a}deg.raw"
            )
        mat_rel = add_file_link(d / f"{scene}.mat", f"{dst}/scene.mat")
        add_sample(
            sid=f"groundtruth20181211/real/{scene}",
            source="groundtruth20181211_real",
            group="real",
            role="real",
            orig_angles=orig,
            dst_dir_rel=dst,
            scene=scene,
            category=CATEGORY.get(scene),
            extra={
                "sidecars": {"raw_angles": raw_side, "mat": mat_rel},
                "mat_variables": ["AoLP", "DoLP", "Itot", "WB", "gamma"],
            },
        )

    for scene in gt_synth_names:
        d = gt_root / scene
        orig = {a: d / f"{scene}_{a}.png" for a in ANGLES}
        dst = f"data/groundtruth20181211/synthetic/{scene}"
        mat_rel = add_file_link(d / f"{scene}.mat", f"{dst}/scene.mat")
        add_sample(
            sid=f"groundtruth20181211/synthetic/{scene}",
            source="groundtruth20181211_synthetic",
            group="synthetic",
            role="synthetic",
            orig_angles=orig,
            dst_dir_rel=dst,
            scene=scene,
            extra={
                "sidecars": {"mat": mat_rel},
                "synthetic_pattern": synth_meta(scene),
            },
        )

    # ------------------------------------------------------------------
    # 3. Data/ (4 scenes camera, chairs, kettle, plant), full-res L.
    # ------------------------------------------------------------------
    data_root = ROOT / "Data"
    data_scenes = sorted(d.name for d in data_root.iterdir() if d.is_dir())
    if data_scenes != ["camera", "chairs", "kettle", "plant"]:
        raise RuntimeError(f"unexpected Data scenes: {data_scenes}")
    for scene in data_scenes:
        d = data_root / scene
        orig = {a: d / f"{scene}_{a}.png" for a in ANGLES}
        dst = f"data/data2018/{scene}"
        raw_side = {}
        for a in ANGLES:
            raw_side[a] = add_file_link(
                d / f"{scene}_{a}.raw", f"{dst}/raw/{a}deg.raw"
            )
        mat_rel = add_file_link(d / f"{scene}.mat", f"{dst}/scene.mat")
        notes = {}
        if scene in ("camera", "chairs"):
            notes["raw_shared_with"] = f"groundtruth20181211/real/{scene}"
        if scene in ("kettle", "plant"):
            notes["completes_four_angle_for"] = scene
        add_sample(
            sid=f"data2018/{scene}",
            source="data2018",
            group="data",
            role="real",
            orig_angles=orig,
            dst_dir_rel=dst,
            scene=scene,
            category=CATEGORY.get(scene),
            extra={
                "sidecars": {"raw_angles": raw_side, "mat": mat_rel},
                "mat_variables": ["AoLP", "DoLP", "Itot", "WB", "gamma"],
                **notes,
            },
        )

    # ------------------------------------------------------------------
    # 4. poldata/ (40 scenes, 2048x2048 RGB).
    # ------------------------------------------------------------------
    pol_root = ROOT / "poldata"
    pol_scenes = sorted(d.name for d in pol_root.iterdir() if d.is_dir())
    if len(pol_scenes) != 40 or set(pol_scenes) != set(CATEGORY):
        raise RuntimeError(f"unexpected poldata scenes: {len(pol_scenes)}")
    for scene in pol_scenes:
        d = pol_root / scene
        orig = {a: d / f"{scene}_{a}.png" for a in ANGLES}
        add_sample(
            sid=f"poldata/{scene}",
            source="poldata",
            group="real",
            role="real",
            orig_angles=orig,
            dst_dir_rel=f"data/poldata/{scene}",
            scene=scene,
            category=CATEGORY.get(scene),
        )

    # ------------------------------------------------------------------
    # 5. iso/ (24 synthetic scenes, 675x450 RGB).
    # ------------------------------------------------------------------
    iso_root = ROOT / "iso"
    iso_scenes = sorted(d.name for d in iso_root.iterdir() if d.is_dir())
    if iso_scenes != gt_synth_names:
        raise RuntimeError("iso scene names do not match GT20181211 synthetic scenes")
    for scene in iso_scenes:
        d = iso_root / scene
        orig = {a: d / f"{scene}_{a}.png" for a in ANGLES}
        add_sample(
            sid=f"iso_synthetic/{scene}",
            source="iso_synthetic",
            group="synthetic",
            role="synthetic",
            orig_angles=orig,
            dst_dir_rel=f"data/iso_synthetic/{scene}",
            scene=scene,
            extra={"synthetic_pattern": synth_meta(scene)},
        )

    # ------------------------------------------------------------------
    # 6. nips2019/ (12 scenes: polar input, gt, 16-bit tiff input).
    # ------------------------------------------------------------------
    nips_root = ROOT / "nips2019"
    nips_scenes = sorted(d.name for d in (nips_root / "polar").iterdir() if d.is_dir())
    if len(nips_scenes) != 12:
        raise RuntimeError(f"expected 12 nips2019 scenes, got {len(nips_scenes)}")
    for scene in nips_scenes:
        polar_dir = nips_root / "polar" / scene
        gt_dir = nips_root / "gt" / scene
        tif_dir = nips_root / "polar_imgs" / scene
        orig_polar = {a: polar_dir / f"{scene}_{a}d.png" for a in ANGLES}
        orig_gt = {a: gt_dir / f"{scene}_{a}d.png" for a in ANGLES}
        tok_map = {"0": "000", "45": "045", "90": "090", "135": "135"}
        orig_tif = {a: tif_dir / f"{scene}_{tok_map[a]}.tiff" for a in ANGLES}
        tif_rel = {}
        for a in ANGLES:
            tif_rel[a] = add_file_link(
                orig_tif[a], f"data/nips2019/{scene}/polar_16bit/{a}deg.tiff"
            )
        add_sample(
            sid=f"nips2019/{scene}/polar",
            source="nips2019",
            group="nips2019",
            role="polar_input",
            orig_angles=orig_polar,
            dst_dir_rel=f"data/nips2019/{scene}/polar",
            scene=scene,
            extra={
                "additional_views": {
                    "polar_16bit": {
                        "width": 1224,
                        "height": 1024,
                        "channels": 1,
                        "bit_depth": 16,
                        "format": "tiff",
                        "angles_deg": tif_rel,
                    }
                }
            },
        )
        add_sample(
            sid=f"nips2019/{scene}/gt",
            source="nips2019",
            group="nips2019",
            role="ground_truth",
            orig_angles=orig_gt,
            dst_dir_rel=f"data/nips2019/{scene}/gt",
            scene=scene,
        )

    # ------------------------------------------------------------------
    # Statistics + excluded collections.
    # ------------------------------------------------------------------
    source_counts = Counter(s["source"] for s in samples)
    role_counts = Counter((s["source"], s["role"]) for s in samples)

    def count_files(path: Path):
        if not path.exists():
            return 0
        return sum(1 for p in path.rglob("*") if p.is_file())

    excluded = [
        {
            "path": "realdata/feb23,feb24,feb28,feb29",
            "reason": "cumulative snapshots; deduplicated into 299 unique real_lucid captures (feb29 contains every unique capture)",
        },
        {
            "path": "realdata/dataset/dataset",
            "reason": "duplicate copy of realdata/dataset (polar/gt/512); not linked",
            "file_count": count_files(ROOT / "realdata" / "dataset" / "dataset"),
        },
        {
            "path": "realdata/dataset/512/gt_",
            "reason": "near-duplicate of realdata/dataset/512/gt; 100/104 files identical, scenes 16 and 21 absent; not linked",
            "file_count": count_files(ROOT / "realdata" / "dataset" / "512" / "gt_"),
        },
        {
            "path": "realdata/dataset/part",
            "reason": "subset copy for scenes 1-3; already covered by dataset/polar and dataset/gt",
            "file_count": count_files(ROOT / "realdata" / "dataset" / "part"),
        },
        {
            "path": "realdata/dataset/bak",
            "reason": "scenes 9 and 15 GT copies; already covered by raw captures and 512/gt",
            "file_count": count_files(ROOT / "realdata" / "dataset" / "bak"),
        },
        {
            "path": "realdata/dataset/ghost/output",
            "reason": "derived ghost-removal outputs, not four-direction raw images",
            "file_count": count_files(ROOT / "realdata" / "dataset" / "ghost" / "output"),
        },
        {
            "path": "realdata/dataset/train",
            "reason": "empty directory",
            "file_count": 0,
        },
        {
            "path": "realdata/dataset.zip",
            "reason": "archive duplicate of dataset tree",
            "file_count": 1,
        },
        {
            "path": "realdata/dataset_simeng.zip",
            "reason": "archive snapshot of dataset tree",
            "file_count": 1,
        },
        {
            "path": "GroundTruth20181211/Kettle, GroundTruth20181211/Plant",
            "reason": "angular sweep S0_theta_*_fi_* images (323 + 242 PNG), not four-direction captures; four-direction alternatives exist in poldata/kettle,poldata/plant and data2018/kettle,data2018/plant",
            "file_count": count_files(gt_root / "Kettle") + count_files(gt_root / "Plant"),
        },
        {
            "path": "GroundTruth20181211/*/result",
            "reason": "derived AoLP/DoLP visualization PNGs, mp4 and vector figs, not raw four-direction images",
            "file_count": sum(count_files(d / "result") for d in gt_root.iterdir() if d.is_dir()),
        },
        {
            "path": "Camera",
            "reason": "angular sweep S0_theta_*_fi_* images (323 PNG), not four-direction captures",
            "file_count": count_files(ROOT / "Camera"),
        },
        {
            "path": "Part Reflection",
            "reason": "empty directory",
            "file_count": count_files(ROOT / "Part Reflection"),
        },
        {
            "path": "Selected",
            "reason": "reference images collected from other reflection-removal papers, not four-direction polarization captures in this dataset",
            "file_count": count_files(ROOT / "Selected"),
        },
        {
            "path": "nips2019/exp, nips2019/res",
            "reason": "experimental result images, not four-direction raw inputs",
            "file_count": count_files(nips_root / "exp") + count_files(nips_root / "res"),
        },
    ]

    # Verify linked file count.
    disk_files = {p.relative_to(OUT).as_posix() for p in (OUT / "data").rglob("*") if p.is_file()}
    if disk_files != linked_files:
        missing = linked_files - disk_files
        extra_disk = disk_files - linked_files
        raise RuntimeError(f"linked-file accounting mismatch: missing={missing}, extra={extra_disk}")

    manifest = {
        "schema": "polar-four-direction-dataset",
        "schema_version": "1.0",
        "name": "PolarUnifiedDataset",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "description": (
            "Unified four-direction polarization image dataset assembled from "
            "E:/PolarDataset/polar. Every sample contains four registered linear "
            "polarization direction images (0, 45, 90, 135 degrees)."
        ),
        "root": ".",
        "angle_order_deg": [0, 45, 90, 135],
        "angle_file_names": {a: f"{a}deg.png" for a in ANGLES},
        "storage": {
            "method": "NTFS hardlinks on the same volume (E:)",
            "extra_space": "none for primary/additional images on E:; source files are unchanged",
            "note": "Do not edit canonical images in place if you need the originals to stay unchanged: hardlinks share the same file content. Copying the dataset to another volume dereferences links into normal independent files.",
        },
        "statistics": {
            "total_samples": len(samples),
            "total_primary_angle_images": len(samples) * 4,
            "total_linked_files": len(linked_files),
            "samples_by_source": dict(sorted(source_counts.items())),
            "samples_by_source_role": {
                f"{src}:{role}": n for (src, role), n in sorted(role_counts.items())
            },
        },
        "sources": {
            "real_lucid": {
                "description": "Real LUCID PHX050S-Q captures, 1224x1024 RGB 8-bit PNG. Deduplicated raw snapshots from realdata/feb23..feb29, plus ghost, anglescene and RGB captures. LUCID folder naming encodes capture timestamp and 0/45/90/135 degree analyzer images.",
                "samples": source_counts["real_lucid"],
                "conditions": {
                    "default": "captures stored outside 'without glass' folders; unlabeled (presumably with glass)",
                    "without_glass": "captures stored in 'without glass'/'without_glass' folders",
                },
                "scene_ids": "Numeric 1..26 for realdata/dataset scene folders; 26 GT captures are 'without_glass' references, 245 unique captures are 'polar_input' samples (255 assignments because 10 captures appear in both scenes 12 and 13).",
                "derived_512": "512x512 RGB derived versions from realdata/dataset/512 are linked under data/derived_512 and referenced by scene_assignments[*].angles_512_deg.",
            },
            "groundtruth20181211_real": {
                "description": "38 real objects from GroundTruth20181211, 2048x2048 single-channel 8-bit PNG, plus 8-bit RAW and .mat (AoLP/DoLP/Itot) sidecars. Kettle and Plant in this source are angular sweeps, not four-direction; see excluded_collections.",
                "samples": source_counts["groundtruth20181211_real"],
            },
            "groundtruth20181211_synthetic": {
                "description": "24 synthetic targets (USAF1951, ISO12233 plain, ISO12233 wedges) x 8 polarization patterns, RGB 8-bit PNG (245x259), plus .mat sidecar.",
                "samples": source_counts["groundtruth20181211_synthetic"],
            },
            "data2018": {
                "description": "4 real scenes (camera, chairs, kettle, plant) from Data/, 2048x2048 single-channel 8-bit PNG, plus RAW and .mat sidecars. camera/chairs share RAW with groundtruth20181211_real; kettle/plant provide four-direction views missing from the GT sweep-only folders.",
                "samples": source_counts["data2018"],
            },
            "poldata": {
                "description": "40 scenes, 2048x2048 RGB 8-bit PNG, one four-direction group per scene; scene names match the 40-object taxonomy from the GT2018 readme.",
                "samples": source_counts["poldata"],
            },
            "iso_synthetic": {
                "description": "24 higher-resolution synthetic scenes (675x450 RGB 8-bit PNG), same scene names as the GT20181211 synthetic set.",
                "samples": source_counts["iso_synthetic"],
            },
            "nips2019": {
                "description": "12 scenes, 1224x1024 RGB 8-bit PNG. Each scene provides a polar input group and a ground-truth group; the input group also has a 16-bit single-channel TIFF view.",
                "samples": source_counts["nips2019"],
            },
        },
        "excluded_collections": excluded,
        "samples": samples,
    }

    with open(OUT / "dataset.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # Copy the source readme for reference.
    src_readme = gt_root / "readme.txt"
    if src_readme.is_file():
        (OUT / "docs").mkdir(exist_ok=True)
        shutil.copy2(src_readme, OUT / "docs" / "groundtruth20181211_readme.txt")

    # ------------------------------------------------------------------
    # README + loader.
    # ------------------------------------------------------------------
    stats = manifest["statistics"]
    src_counts_lines = "\n".join(
        f"| {k} | {v} |" for k, v in stats["samples_by_source"].items()
    )
    readme = f"""# PolarUnifiedDataset — 四方向偏振图像统一数据集

由 `E:/PolarDataset/polar` 整理而成。每个样本包含 **0° / 45° / 90° / 135°** 四个方向的配准偏振图像，统一命名、统一索引，可直接通过 `dataset.json` 或 `loader.py` 读取。

- 样本总数：**{stats['total_samples']}**
- 主四方向图像数：**{stats['total_primary_angle_images']}**（每样本 4 张 PNG）
- 输出目录内文件总数：**{stats['total_linked_files']}**（含 512 派生图、RAW/TIFF/MAT 附件）
- 索引文件：`dataset.json`（本数据集的权威描述）
- 读取脚本：`loader.py`

## 目录结构

```
PolarUnifiedDataset/
├── dataset.json                     # 完整样本索引、来源元数据、统计与排除说明
├── README.md
├── loader.py                        # 极简 PyTorch/NumPy 风格读取器（仅依赖 PIL + NumPy）
├── docs/
│   └── groundtruth20181211_readme.txt
└── data/
    ├── real_lucid/<YYYY-MM-DD>/<capture_id>/<angle>deg.png
    ├── derived_512/polar/<scene>/<capture_id>/<angle>deg.png
    ├── derived_512/gt/<scene>/<capture_id>/<angle>deg.png
    ├── groundtruth20181211/real/<scene>/...
    ├── groundtruth20181211/synthetic/<scene>/...
    ├── data2018/<scene>/...
    ├── poldata/<scene>/...
    ├── iso_synthetic/<scene>/...
    └── nips2019/<scene>/polar|gt|polar_16bit/...
```

`<angle>` 取值固定为 `0, 45, 90, 135`；目录中文件名分别为 `0deg.png`, `45deg.png`, `90deg.png`, `135deg.png`。

## 各来源样本数

| source | samples |
|---|---:|
{src_counts_lines}

### 关键来源说明

1. **real_lucid（真实 LUCID PHX050S-Q 采集，1224×1024 RGB）**
   - `realdata/feb23`、`feb24`、`feb28`、`feb29` 是**累积快照**，去重后共有 **299 组**唯一采集；`feb29` 包含全部 299 组。
   - 其中按 `realdata/dataset` 的 scene 1..26 标注：
     - **245 组**输入样本（`condition=default`，`role=polar_input`，共 255 次 scene 归属；有 10 组同时出现在 scene 12 和 13）；
     - **26 组**无玻璃参考真值（`condition=without_glass`，`role=ground_truth`），每个 scene 恰好一组；scene 9、15 的全分辨率图像来自原始采集，512 版本来自 `realdata/dataset/512/gt/9,15`。
     - 其余 28 组原始采集未归入 scene（18 组 `default` + 10 组 `without_glass`）。
   - 另有 `ghost` 2 组、`anglescene` 11 组、`RGB` 23 组，合计 **335 组** `real_lucid` 样本。
   - `scene_assignments[*].angles_512_deg` 给出对应的 `realdata/dataset/512` 512×512 派生版本（`data/derived_512/...`）。

2. **groundtruth20181211_real / synthetic（2048×2048 单通道 / 245×259 RGB）**
   - 38 个真实物体 + 24 个合成标靶，每个 4 方向；
   - 真实场景附带 8-bit RAW（`raw/<angle>deg.raw`）与 `.mat`（`AoLP, DoLP, Itot, WB, gamma`）附件；
   - 合成场景附带 `.mat`。
   - `Kettle`、`Plant` 在这个来源中只有 `S0_theta_*_fi_*` 角度扫描，不属于四方向数据，已列入 `excluded_collections`；四方向版本见 `poldata/kettle,plant` 和 `data2018/kettle,plant`。

3. **data2018（4 场景，2048×2048 单通道）**
   - `camera, chairs, kettle, plant`，带 RAW 与 `.mat`；
   - `camera/chairs` 的 RAW 与 `groundtruth20181211_real` 中对应场景相同（样本中 `raw_shared_with` 有标注）；
   - `kettle/plant` 补齐 GT 来源中缺失的四方向视图。

4. **poldata（40 场景，2048×2048 RGB）**
   - 与 GT20181211 readme 的 40 个物体名称一一对应（20 实验室 + 10 室内 + 10 交叉偏振）。

5. **iso_synthetic（24 合成场景，675×450 RGB）**
   - 场景名与 GT20181211 synthetic 完全一致，另附 `synthetic_pattern`（target / axis / mode）。

6. **nips2019（12 场景，1224×1024 RGB）**
   - 每场景两个样本：`polar`（输入）与 `gt`（真值）；
   - `polar` 样本另附 16-bit 单通道 TIFF 视图 `additional_views.polar_16bit`。

## `dataset.json` 字段说明

顶层字段：

- `schema` / `schema_version` / `created_at`
- `angle_order_deg`：`[0, 45, 90, 135]`
- `storage`：说明硬链接存储方式
- `statistics`：总数与按来源/角色统计
- `sources`：各来源描述
- `excluded_collections`：未纳入统一的文件夹及原因（重复副本、派生结果、角度扫描、其他论文参考图、空目录等）
- `samples`：样本数组

每个样本：

| 字段 | 含义 |
|---|---|
| `id` | 全局唯一样本 ID |
| `source` | `real_lucid`, `groundtruth20181211_real`, `groundtruth20181211_synthetic`, `data2018`, `poldata`, `iso_synthetic`, `nips2019` |
| `group` / `role` | 来源内分组与角色（`polar_input`, `ground_truth`, `real`, `synthetic`, `capture`） |
| `scene` / `scene_ids` | 场景名或数字场景 ID 列表 |
| `scene_assignments` | 仅 `real_lucid`：scene 归属、角色及对应 512 派生图路径 |
| `category` | `lab` / `indoor` / `cross_polarization`（若已知） |
| `condition` | `default` / `without_glass` / `null` |
| `capture_id` / `timestamp` | LUCID 采集标识与解析后的时间 |
| `width`, `height`, `channels`, `bit_depth`, `format` | 主图像属性 |
| `angles_deg` | `{{"0": ..., "45": ..., "90": ..., "135": ...}}` 规范相对路径 |
| `original_angles` | 原始 `polar` 目录下的相对路径，便于追溯 |
| `sidecars` | RAW / MAT 等附件路径（如有） |
| `additional_views` | 如 nips2019 的 16-bit TIFF 视图 |
| `synthetic_pattern` | 合成标靶类型/梯度轴/模式（如有） |

## 读取示例

```python
from loader import PolarUnifiedDataset

ds = PolarUnifiedDataset(source="real_lucid", role="polar_input")
print(len(ds), ds.meta(0)["scene_ids"])

# angles: (4, H, W, C) uint8, order [0, 45, 90, 135]
item = ds[0]
print(item["id"], item["angles"].shape)
```

也可直接使用 `dataset.json`：

```python
import json
from PIL import Image

root = "E:/PolarDataset/PolarUnifiedDataset"
meta = json.load(open(root + "/dataset.json", encoding="utf-8"))
for s in meta["samples"]:
    imgs = [Image.open(root + "/" + s["angles_deg"][a]) for a in ("0", "45", "90", "135")]
```

## 存储与注意事项

- 本数据集在 E: 卷上通过 **NTFS 硬链接** 引用原始文件，**不额外占用磁盘空间**；原始 `E:/PolarDataset/polar` 未被修改。
- 硬链接与原始文件共享内容：如需保留原始数据不变，请勿原地修改本数据集中的图像；将整个数据集复制到其他磁盘时，硬链接会被正常复制为独立文件。
- 文件名已统一为 `0deg.png` 等规范形式；原始文件路径保存在 `original_angles` 中。
- `realdata/feb23, feb24, feb28, feb29` 为累积快照，直接遍历原始目录会重复计数；统一数据集已按 `capture_id` 去重。
- scene 12 与 scene 13 有 10 组相同采集（`scene_ids` 同时包含 `["12", "13"]`），使用时应按需去重或视为多标签。
- `realdata/dataset/dataset`、`512/gt_`、`part`、`bak` 等重复/近重复目录未纳入链接，详见 `dataset.json` 的 `excluded_collections`。
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")

    loader = r'''#!/usr/bin/env python3
"""Lightweight reader for PolarUnifiedDataset (requires Pillow + NumPy)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

ANGLES = ("0", "45", "90", "135")


class PolarUnifiedDataset:
    def __init__(
        self,
        root: str | Path | None = None,
        *,
        source: str | list[str] | tuple[str, ...] | None = None,
        role: str | list[str] | None = None,
        scene_ids: list[str | int] | None = None,
        include_additional: bool = False,
    ) -> None:
        self.root = Path(root) if root is not None else Path(__file__).resolve().parent
        self.manifest = json.loads((self.root / "dataset.json").read_text(encoding="utf-8"))
        self.include_additional = include_additional
        items = self.manifest["samples"]
        if source is not None:
            wanted = {source} if isinstance(source, str) else set(source)
            items = [s for s in items if s["source"] in wanted]
        if role is not None:
            wanted = {role} if isinstance(role, str) else set(role)
            items = [s for s in items if s["role"] in wanted]
        if scene_ids is not None:
            wanted = {str(x) for x in scene_ids}
            items = [s for s in items if wanted & set(s.get("scene_ids") or [])]
        self.samples = items

    def __len__(self) -> int:
        return len(self.samples)

    def meta(self, index: int) -> dict:
        return self.samples[index]

    def paths(self, index: int) -> dict[str, Path]:
        s = self.samples[index]
        return {a: self.root / s["angles_deg"][a] for a in ANGLES}

    def __getitem__(self, index: int) -> dict:
        s = self.samples[index]
        arrays = [
            np.asarray(Image.open(self.root / s["angles_deg"][a])) for a in ANGLES
        ]
        out = {
            "id": s["id"],
            "angles": np.stack(arrays, axis=0),  # (4, H, W, C) or (4, H, W)
            "paths": [str(self.root / s["angles_deg"][a]) for a in ANGLES],
            "meta": s,
        }
        if self.include_additional and s.get("additional_views"):
            extra = {}
            for name, view in s["additional_views"].items():
                extra[name] = np.stack(
                    [np.asarray(Image.open(self.root / view["angles_deg"][a])) for a in ANGLES],
                    axis=0,
                )
            out["additional"] = extra
        return out


if __name__ == "__main__":
    ds = PolarUnifiedDataset()
    print(f"samples: {len(ds)}")
    print("sources:", ds.manifest["statistics"]["samples_by_source"])
    item = ds[0]
    print("first sample:", item["id"], item["angles"].shape, item["angles"].dtype)
'''
    (OUT / "loader.py").write_text(loader, encoding="utf-8")

    print(f"Built {OUT}")
    print(f"samples={len(samples)} linked_files={len(linked_files)}")
    print("source counts:", dict(sorted(source_counts.items())))
    print("role counts:", {f"{s}:{r}": n for (s, r), n in sorted(role_counts.items())})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="delete and rebuild output")
    args = ap.parse_args()
    build(args.force)


if __name__ == "__main__":
    main()
