# PolarDatasetECCV2020 — 512×512 四方向偏振配对数据集

本仓库保存该 512×512 四方向偏振数据集的 JSON 索引、读取器和 PyTorch dataloader；图像数据位于本地 `E:/PolarDataset/PolarDatasetECCV2020/derived_512`（源自 `realdata/dataset/512`，体积较大未纳入 Git）。每个样本/组包含 **0° / 45° / 90° / 135°** 四张配准 RGB 图像。

- 图像规格：**512×512 RGB PNG，8-bit**
- 样本总数：**281**（255 组 `polar_input` + 26 组 `ground_truth`）
- 配对总数：**255**（每组 polar 输入配对同场景 gt）
- 场景数：26（24 个场景有 polar 输入；scene 9、15 只有 gt）
- 索引文件：`dataset.json`（schema: `polar-eccv2020-dataset`, v2.0）
- PyTorch 读取：仓库 `dataloaders/`
- 简单 NumPy/PIL 读取：`loader.py`

## 目录结构

```
polar/                                # Git 仓库
├── dataset.json                      # 512 数据集索引（281 samples / 255 pairs）
├── README.md
├── loader.py                         # 非 PyTorch 简单读取器
├── dataloaders/                      # PyTorch Dataset / DataLoader 封装
│   ├── __init__.py
│   ├── manifest.py                   # 读取 dataset.json、筛选 samples/pairs/splits
│   ├── datasets.py                   # PolarPairDataset / PolarGroupDataset / PolarSceneDataset
│   └── builder.py                    # build_*_dataloader 工厂函数
├── build_eccv2020_dataset.py         # 生成 dataset.json
└── build_unified_polar_dataset.py    # 生成上游完整数据集

E:/PolarDataset/PolarDatasetECCV2020/ # 本地图像数据（未纳入 Git）
├── dataset.json
├── loader.py
├── README.md
└── derived_512/
    ├── polar/<scene>/<capture_id>/{0deg,45deg,90deg,135deg}.png
    └── gt/<scene>/<capture_id>/{0deg,45deg,90deg,135deg}.png
```

`dataloaders` 默认根目录为 `E:/PolarDataset/PolarDatasetECCV2020`；克隆仓库到其它路径后，可用环境变量 `POLAR_ECCV2020_ROOT` 或调用时 `root=` 指向包含 `dataset.json` 与 `derived_512` 的数据目录。若把 `derived_512` 放到仓库根目录，也可将 `root` 设为仓库根目录。

## 样本与划分

`dataset.json` 中的划分规则：

- `scene_id <= 20` → **train**
- `21 <= scene_id <= 23` → **val**
- `24 <= scene_id <= 26` → **test**

| split | scenes | samples | polar samples | gt samples | pairs |
|---|---|---:|---:|---:|---:|
| train | 1–20（含仅 gt 的 9、15） | 226 | 206 | 20 | 206 |
| val | 21–23 | 27 | 24 | 3 | 24 |
| test | 24–26 | 28 | 25 | 3 | 25 |

注意：

- `scene 12` 和 `scene 13` 各有 10 组相同 `capture_id` 的 polar 采集（文件内容相同，位于各自场景目录下），因此唯一 polar capture 数为 **245**，而配对记录为 **255**。可在读取时传入 `deduplicate_capture_ids=True` 去重，得到 245 对。
- `scene 9`、`scene 15` 只有 gt 样本，没有 polar 输入；它们的 gt 在 `train` 中但不产生 pair。

## `dataset.json` 字段

顶层：

- `schema` / `schema_version` / `name` / `created_at`
- `image_size`：`{"width":512,"height":512}`
- `angles_deg`：`[0, 45, 90, 135]`
- `provenance`：512 派生图的来源（原 1224×1024 采集、512 派生关系）
- `splits`：划分规则及每个 split 的场景/样本/配对数量
- `statistics`：总量、scene 12/13 复用 capture 列表、gt-only 场景等
- `samples`：281 个四方向组
- `pairs`：255 个 polar→gt 配对

每个 `samples[*]`：

| 字段 | 含义 |
|---|---|
| `id` | `scene/<scene_id>/polar/<capture_id>` 或 `scene/<scene_id>/gt/<capture_id>` |
| `source` | 固定 `real_lucid_512_derived` |
| `role` | `polar_input` / `ground_truth` |
| `scene_id` | 字符串场景编号（1..26） |
| `split` | `train` / `val` / `test` |
| `capture_id` / `timestamp` | 原始 LUCID 采集标识与时间 |
| `condition` | polar 为 `default`；gt 为 `without_glass` |
| `width`/`height`/`channels`/`bit_depth`/`format` | 主图像属性（512×512×3, 8-bit PNG） |
| `angles_deg` | `{"0": ..., "45": ..., "90": ..., "135": ...}`，相对本目录的路径 |
| `original_fullres_angles` | 原始 1224×1024 全分辨率路径（相对 `E:/PolarDataset/polar`，仅追溯用） |
| `paired_gt_id` / `paired_polar_ids` | 配对关系（polar 指向 gt，gt 列出所有 polar） |

每个 `pairs[*]`：

| 字段 | 含义 |
|---|---|
| `id` | `pair/<scene_id>/<capture_id>` |
| `scene_id` / `split` / `capture_id` / `timestamp` | 配对元数据 |
| `polar_id` / `gt_id` | 对应 `samples[*].id` |

## PyTorch dataloader 使用

在仓库根目录（或确保仓库根目录在 `sys.path` 中）运行：

### 1. 按 split 构建配对 DataLoader（推荐）

```python
from dataloaders import build_split_pair_dataloaders

loaders = build_split_pair_dataloaders(batch_size=4, num_workers=0)
batch = next(iter(loaders["train"]))
print(batch["polar"].shape)  # (4, 4, 3, 512, 512) = (B, angle=4, RGB=3, H, W)
print(batch["gt"].shape)     # (4, 4, 3, 512, 512)
print(batch["scene_id"])     # list of scene ids
```

默认输出为 float32、范围 `[0, 1]`、布局 `chw`（角度维在前）：`(4, 3, H, W)`。
可选：

- `layout="hwc"` → `(4, H, W, 3)`
- `layout="flat"` → `(12, H, W)`（4 角度 × RGB 展开）
- `scale=None, dtype=torch.uint8` → 原始 0–255 整数
- `deduplicate_capture_ids=True` → 去掉 scene 12/13 的 10 组重复 capture（245 对）
- `root=...` 或不设置时默认 `E:/PolarDataset/PolarDatasetECCV2020`（也可用环境变量 `POLAR_ECCV2020_ROOT`）

### 2. 单个 split 或单组读取

```python
from dataloaders import (
    build_pair_dataloader,
    build_group_dataloader,
    build_scene_dataloader,
    build_split_scene_dataloaders,
)

train_loader = build_pair_dataloader(split="train", batch_size=4)
val_loader   = build_pair_dataloader(split="val", batch_size=4, shuffle=False)

# 只读四方向图像组：role="polar_input" 或 "ground_truth"
polar_loader = build_group_dataloader(role="polar_input", split="train", batch_size=4)

# 按场景读取：每个 item 含该场景单个 gt + 全部 polar 输入（变长，使用内置 scene_collate_fn）
scene_loader = build_scene_dataloader(split="train", batch_size=1)
for scenes in scene_loader:
    for item in scenes:  # scene_collate_fn 按 batch 返回 list
        print(item["scene_id"], len(item["polar"]), item["gt"].shape)
```

### 3. 直接使用 Dataset

```python
from dataloaders import (
    PolarManifest, PolarPairDataset, PolarGroupDataset, PolarSceneDataset,
)

manifest = PolarManifest()
print(manifest.data["statistics"]["by_split"])

pairs = PolarPairDataset(manifest=manifest, split="test", layout="chw")
item = pairs[0]
print(item["polar"].shape, item["gt"].shape, item["scene_id"], item["polar_paths"])
```

## 简单读取（不需要 PyTorch）

```python
import sys
sys.path.insert(0, "E:/PolarDataset/PolarDatasetECCV2020")
from loader import PolarDatasetECCV2020

ds = PolarDatasetECCV2020("E:/PolarDataset/PolarDatasetECCV2020", split="train", role="polar_input")
item = ds[0]
print(item["id"], item["angles"].shape)  # (4, 512, 512, 3) uint8
```

## 说明

- 本目录只包含 512×512 派生数据；原始 1224×1024 全分辨率及其它来源（GT2018、poldata、iso、nips2019 等）仍在 `E:/PolarDataset/PolarUnifiedDataset`。
- `dataset.json` 中 polar 样本与同场景 gt 通过 `pairs` 显式配对；一个场景的 gt 可用于该场景全部 polar 输入作为监督目标。
- 当前 dataloader 默认不做随机裁剪/翻转等增强，避免破坏四个偏振角度的物理语义；如需增强，请对 `polar` 与 `gt` 同步处理，并注意 90° 旋转/镜像对 45°/135° 角度通道语义的影响。
- `dataloaders` 仅依赖 `torch`、`numpy`、`Pillow`；`loader.py` 仅依赖 `numpy`、`Pillow`。
- 本目录 `dataset.json` 由 `D:/Code/polar/build_eccv2020_dataset.py` 生成。
