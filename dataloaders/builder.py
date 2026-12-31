"""DataLoader factories for PolarDatasetECCV2020."""

from __future__ import annotations

from torch.utils.data import DataLoader

from .datasets import (
    PolarGroupDataset,
    PolarPairDataset,
    PolarSceneDataset,
    scene_collate_fn,
)


def _loader_kwargs(
    num_workers: int,
    pin_memory: bool,
    drop_last: bool,
    shuffle: bool,
    persistent_workers: bool,
):
    kw = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": drop_last,
        "shuffle": shuffle,
    }
    if num_workers > 0:
        kw["persistent_workers"] = persistent_workers
    return kw


def build_pair_dataloader(
    root=None,
    *,
    split="train",
    batch_size: int = 4,
    shuffle: bool | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    persistent_workers: bool = False,
    **dataset_kwargs,
) -> DataLoader:
    """DataLoader yielding paired dicts with 'polar' and 'gt' four-angle tensors."""
    ds = PolarPairDataset(root=root, split=split, **dataset_kwargs)
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(
        ds,
        batch_size=batch_size,
        **_loader_kwargs(
            num_workers, pin_memory, drop_last, shuffle, persistent_workers
        ),
    )


def build_split_pair_dataloaders(
    root=None,
    *,
    splits=("train", "val", "test"),
    batch_size: int = 4,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    persistent_workers: bool = False,
    **dataset_kwargs,
) -> dict[str, DataLoader]:
    """Return {'train': loader, 'val': loader, 'test': loader}."""
    kwargs = dict(dataset_kwargs)
    kwargs.pop("root", None)
    return {
        sp: build_pair_dataloader(
            root=root,
            split=sp,
            batch_size=batch_size,
            shuffle=(sp == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            persistent_workers=persistent_workers,
            **kwargs,
        )
        for sp in splits
    }


def build_group_dataloader(
    root=None,
    *,
    role=None,
    split=None,
    batch_size: int = 4,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    persistent_workers: bool = False,
    **dataset_kwargs,
) -> DataLoader:
    """DataLoader yielding single four-angle groups filtered by role/split/scene."""
    ds = PolarGroupDataset(root=root, role=role, split=split, **dataset_kwargs)
    return DataLoader(
        ds,
        batch_size=batch_size,
        **_loader_kwargs(
            num_workers, pin_memory, drop_last, shuffle, persistent_workers
        ),
    )


def build_scene_dataloader(
    root=None,
    *,
    split="train",
    batch_size: int = 1,
    shuffle: bool | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    persistent_workers: bool = False,
    **dataset_kwargs,
) -> DataLoader:
    """DataLoader yielding scene-level batches with variable numbers of polar inputs."""
    ds = PolarSceneDataset(root=root, split=split, **dataset_kwargs)
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(
        ds,
        batch_size=batch_size,
        collate_fn=scene_collate_fn,
        **_loader_kwargs(
            num_workers, pin_memory, drop_last, shuffle, persistent_workers
        ),
    )


def build_split_scene_dataloaders(
    root=None,
    *,
    splits=("train", "val", "test"),
    batch_size: int = 1,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    persistent_workers: bool = False,
    **dataset_kwargs,
) -> dict[str, DataLoader]:
    kwargs = dict(dataset_kwargs)
    kwargs.pop("root", None)
    return {
        sp: build_scene_dataloader(
            root=root,
            split=sp,
            batch_size=batch_size,
            shuffle=(sp == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            persistent_workers=persistent_workers,
            **kwargs,
        )
        for sp in splits
    }
