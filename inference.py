#!/usr/bin/env python3
"""Run a trained monocular-depth checkpoint on one RGB image.

Examples
--------
# Ground truth is located automatically for a spine_dataset/rgb/rgb_0000.png input:
python inference.py --checkpoint depth_training_output/best_model.pt \
    --image spine_dataset/rgb/rgb_0000.png --dataset-root spine_dataset

# Explicit ground truth depth map:
python inference.py --checkpoint depth_training_output/best_model.pt \
    --image path/to/image.png --ground-truth-depth path/to/depth.npy
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

# The training package is kept in Depth_estimation/.  Adding that directory
# makes this script runnable from the repository root without duplicating model
# definitions (and it also works when copied into that package directory).
PACKAGE_DIR = Path(__file__).resolve().parent / "Depth_estimation"
if PACKAGE_DIR.is_dir():
    sys.path.insert(0, str(PACKAGE_DIR))
from trainer import DepthModel


MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


def find_ground_truth(image_path: Path, dataset_root: Optional[Path]) -> Optional[Path]:
    """Map rgb_0000.png to depth_npy/depth_0000.npy when the dataset root is known."""
    if dataset_root is None:
        return None
    frame_id = image_path.stem.removeprefix("rgb_")
    candidate = dataset_root / "depth_npy" / f"depth_{frame_id}.npy"
    return candidate if candidate.exists() else None


def prepare_image(path: Path, image_size: int) -> tuple[np.ndarray, torch.Tensor]:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not load RGB image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized.copy()).permute(2, 0, 1).float() / 255.
    return rgb, ((tensor - MEAN) / STD).unsqueeze(0)


def load_model(checkpoint_path: Path, encoder_override: Optional[str], max_depth_override: Optional[float], device: torch.device) -> tuple[DepthModel, Dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
    encoder = encoder_override or config.get("encoder", "densenet121")
    max_depth = max_depth_override or config.get("max_depth_m")
    if max_depth is None:
        raise ValueError("Checkpoint does not contain max_depth_m. Supply --max-depth-m.")
    model = DepthModel(encoder, pretrained=False, max_depth_m=float(max_depth))
    state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint is incompatible with the requested model. Missing={missing}, unexpected={unexpected}")
    return model.eval().to(device), config


def metrics(prediction: np.ndarray, target: np.ndarray) -> Dict[str, Any]:
    valid = np.isfinite(target) & (target > 0)
    if not valid.any():
        return {"valid_ground_truth_pixels": 0, "rmse_m": None, "mae_m": None, "abs_rel": None}
    error = prediction[valid] - target[valid]
    return {"valid_ground_truth_pixels": int(valid.sum()), "rmse_m": float(np.sqrt(np.mean(error ** 2))),
            "mae_m": float(np.mean(np.abs(error))), "abs_rel": float(np.mean(np.abs(error) / np.maximum(target[valid], 1e-6)))}


def save_visualization(rgb: np.ndarray, prediction: np.ndarray, target: Optional[np.ndarray], output: Path) -> None:
    if target is None:
        figure, axes = plt.subplots(1, 2, figsize=(12, 5))
        panels = [(rgb, "RGB", None), (prediction, "Predicted depth (m)", "viridis")]
    else:
        figure, axes = plt.subplots(1, 4, figsize=(20, 5))
        valid = np.isfinite(target) & (target > 0)
        panels = [(rgb, "RGB", None), (prediction, "Predicted depth (m)", "viridis"),
                  (np.where(valid, target, np.nan), "Ground-truth depth (m)", "viridis"),
                  (np.where(valid, np.abs(prediction - target), np.nan), "Absolute error (m)", "magma")]
    for axis, (image, title, cmap) in zip(np.atleast_1d(axes), panels):
        item = axis.imshow(image, cmap=cmap); axis.set_title(title); axis.axis("off")
        if cmap: figure.colorbar(item, ax=axis, shrink=.8)
    figure.tight_layout(); figure.savefig(output, dpi=170, bbox_inches="tight"); plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a metric depth map from one RGB image using a trained checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="best_model.pt or last_model.pt created by trainer.py")
    parser.add_argument("--image", type=Path, required=True, help="Input RGB image")
    parser.add_argument("--output-dir", type=Path, default=Path("inference_output"))
    parser.add_argument("--dataset-root", type=Path, help="Enables automatic lookup of depth_npy/depth_<id>.npy")
    parser.add_argument("--ground-truth-depth", type=Path, help="Optional explicit .npy ground-truth depth")
    parser.add_argument("--depth-scale", type=float, help="Raw depth-to-metres scale; default is read from the checkpoint")
    parser.add_argument("--encoder", choices=("densenet121", "resnet50", "efficientnet_b0"), help="Only needed for old checkpoints without config")
    parser.add_argument("--max-depth-m", type=float, help="Only needed for old checkpoints without config")
    parser.add_argument("--image-size", type=int, help="Inference size; default is read from the checkpoint")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if not args.checkpoint.exists(): parser.error(f"Checkpoint not found: {args.checkpoint}")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    model, config = load_model(args.checkpoint, args.encoder, args.max_depth_m, device)
    image_size = args.image_size or int(config.get("image_size", 352))
    if image_size % 32: parser.error("--image-size must be divisible by 32")
    depth_scale = args.depth_scale if args.depth_scale is not None else float(config.get("depth_scale", .001))
    rgb, tensor = prepare_image(args.image, image_size)
    with torch.inference_mode():
        prediction = model(tensor.to(device))
        prediction = F.interpolate(prediction, size=rgb.shape[:2], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    gt_path = args.ground_truth_depth or find_ground_truth(args.image, args.dataset_root)
    target = None
    if gt_path:
        if not gt_path.exists(): parser.error(f"Ground-truth depth not found: {gt_path}")
        target = np.load(gt_path).astype(np.float32) * depth_scale
        if target.shape != prediction.shape:
            target = cv2.resize(target, (prediction.shape[1], prediction.shape[0]), interpolation=cv2.INTER_NEAREST)
    prediction_stats = {"min_m": float(prediction.min()), "max_m": float(prediction.max()), "mean_m": float(prediction.mean()), "std_m": float(prediction.std())}
    report = {"checkpoint": str(args.checkpoint), "input_image": str(args.image), "device": str(device), "encoder": config.get("encoder", args.encoder),
              "model_input_size": image_size, "prediction_shape": list(prediction.shape), "prediction_range_m": prediction_stats,
              "ground_truth_depth": str(gt_path) if gt_path else None, "ground_truth_metrics": metrics(prediction, target) if target is not None else None}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    np.save(args.output_dir / f"{stem}_predicted_depth_m.npy", prediction)
    # PNG is convenient to inspect; NPY above remains the metric-depth output.
    cv2.imwrite(str(args.output_dir / f"{stem}_predicted_depth_mm_uint16.png"), np.clip(prediction * 1000, 0, 65535).astype(np.uint16))
    save_visualization(rgb, prediction, target, args.output_dir / f"{stem}_prediction.png")
    (args.output_dir / f"{stem}_report.json").write_text(json.dumps(report, indent=2))
    print(f"Predicted depth range: {prediction_stats['min_m']:.4f} to {prediction_stats['max_m']:.4f} m")
    if report["ground_truth_metrics"]:
        result = report["ground_truth_metrics"]
        print(f"Ground-truth evaluation ({result['valid_ground_truth_pixels']:,} valid pixels): RMSE={result['rmse_m']:.5f} m, MAE={result['mae_m']:.5f} m, AbsRel={result['abs_rel']:.5f}")
    else:
        print("No ground-truth depth supplied/found; prediction-only outputs were saved.")
    print(f"Saved outputs to {args.output_dir.resolve()}")


if __name__ == "__main__": main()
