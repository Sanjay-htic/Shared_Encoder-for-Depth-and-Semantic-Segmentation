"""RGB/depth dataset and deterministic train/validation split utilities."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


def discover_pairs(dataset_root: str | Path) -> List[str]:
    root = Path(dataset_root)
    pairs = []
    for rgb_path in sorted((root / "rgb").glob("*.png")):
        frame_id = rgb_path.stem.removeprefix("rgb_")
        if (root / "depth_npy" / f"depth_{frame_id}.npy").exists():
            pairs.append(frame_id)
    if not pairs:
        raise FileNotFoundError("No paired rgb/rgb_*.png and depth_npy/depth_*.npy files found.")
    return pairs


def fixed_split(frame_ids: List[str], output_dir: str | Path, train_fraction: float = .70,
                seed: int = 42, resplit: bool = False) -> Dict[str, List[str]]:
    """Create once, then always reuse, a reproducible 70/30 split."""
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    split_path = output / "fixed_split.json"
    if split_path.exists() and not resplit:
        split = json.loads(split_path.read_text())
        known = set(frame_ids)
        if set(split.get("train", [])) | set(split.get("validation", [])) <= known:
            return split
        raise ValueError("Existing fixed split does not match the current dataset. Use --resplit to replace it.")
    shuffled = frame_ids.copy(); random.Random(seed).shuffle(shuffled)
    cut = int(len(shuffled) * train_fraction)
    split = {"seed": seed, "train_fraction": train_fraction, "train": sorted(shuffled[:cut]), "validation": sorted(shuffled[cut:])}
    split_path.write_text(json.dumps(split, indent=2))
    return split


class SpineDepthDataset(Dataset):
    def __init__(self, dataset_root: str | Path, frame_ids: List[str], image_size: int = 352,
                 depth_scale: float = .001, training: bool = False):
        self.root, self.frame_ids = Path(dataset_root), frame_ids
        self.image_size, self.depth_scale, self.training = image_size, depth_scale, training
        if image_size % 32:
            raise ValueError("image_size must be divisible by 32 for this encoder/decoder baseline.")

    def __len__(self) -> int: return len(self.frame_ids)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        frame_id = self.frame_ids[index]
        rgb = cv2.imread(str(self.root / "rgb" / f"rgb_{frame_id}.png"), cv2.IMREAD_COLOR)
        if rgb is None: raise FileNotFoundError(f"RGB image missing for {frame_id}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        raw_depth = np.load(self.root / "depth_npy" / f"depth_{frame_id}.npy").astype(np.float32) * self.depth_scale
        valid = np.isfinite(raw_depth) & (raw_depth > 0)
        depth = np.where(valid, raw_depth, 0).astype(np.float32)
        size = (self.image_size, self.image_size)
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR)
        depth = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)
        valid = cv2.resize(valid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
        if self.training and torch.rand(()) < .5:
            rgb, depth, valid = np.ascontiguousarray(rgb[:, ::-1]), np.ascontiguousarray(depth[:, ::-1]), np.ascontiguousarray(valid[:, ::-1])
        image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255.
        image = (image - IMAGENET_MEAN) / IMAGENET_STD
        return {"image": image, "depth": torch.from_numpy(depth.copy()).unsqueeze(0),
                "valid_mask": torch.from_numpy(valid.copy()).unsqueeze(0), "name": frame_id}
