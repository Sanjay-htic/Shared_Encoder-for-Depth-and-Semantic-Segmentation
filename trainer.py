from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from datasetloader import SpineDepthDataset, discover_pairs, fixed_split
from decoder import BilinearDepthDecoder
from encoder import build_encoder
from loss import DepthCompositeLoss

class DepthModel(nn.Module):
    def __init__(self, encoder_name: str, pretrained: bool, max_depth_m: float, encoder_checkpoint=None):
        super().__init__(); self.encoder, channels = build_encoder(encoder_name, pretrained, encoder_checkpoint); self.decoder = BilinearDepthDecoder(channels, max_depth_m)
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(image), image.shape[-2:])


def depth_metrics(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> Dict[str, float]:
    p, t = prediction[valid], target[valid]
    if not p.numel(): return {"mae_m": float("nan"), "rmse_m": float("nan"), "abs_rel": float("nan")}
    return {"mae_m": (p - t).abs().mean().item(), "rmse_m": torch.sqrt(((p - t) ** 2).mean()).item(),
            "abs_rel": ((p - t).abs() / t.clamp_min(1e-6)).mean().item()}


def run_epoch(model, loader, criterion, optimizer, device) -> Dict[str, float]:
    training = optimizer is not None; model.train(training)
    totals, count = {key: 0. for key in ("total", "l1", "scale_invariant", "scale_invariant_gradient", "ssim", "edge", "mae_m", "rmse_m", "abs_rel")}, 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            image, target, valid = batch["image"].to(device), batch["depth"].to(device), batch["valid_mask"].to(device)
            if training: optimizer.zero_grad(set_to_none=True)
            prediction = model(image); loss, values = criterion(prediction, target, valid)
            if training: loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
            metrics = depth_metrics(prediction.detach(), target, valid)
            batch_size = image.shape[0]; count += batch_size
            for key in ("total", "l1", "scale_invariant", "scale_invariant_gradient", "ssim", "edge"): totals[key] += values[key].item() * batch_size
            for key, value in metrics.items(): totals[key] += value * batch_size
    return {key: value / count for key, value in totals.items()}


def save_examples(model, loader, device, output: Path, epoch: int) -> None:
    model.eval(); batch = next(iter(loader)); image = batch["image"].to(device)
    with torch.no_grad(): prediction = model(image).cpu()
    target, valid = batch["depth"], batch["valid_mask"]
    display = image.cpu() * torch.tensor((.229, .224, .225)).view(1, 3, 1, 1) + torch.tensor((.485, .456, .406)).view(1, 3, 1, 1)
    figure, axes = plt.subplots(min(3, image.shape[0]), 4, figsize=(14, 3.7 * min(3, image.shape[0])))
    axes = np.atleast_2d(axes)
    for i, row in enumerate(axes):
        depth = target[i, 0].numpy(); pred = prediction[i, 0].numpy(); mask = valid[i, 0].numpy()
        row[0].imshow(display[i].permute(1, 2, 0).clamp(0, 1)); row[0].set_title(batch["name"][i])
        row[1].imshow(np.where(mask, depth, np.nan), cmap="viridis"); row[1].set_title("Ground truth (m)")
        row[2].imshow(pred, cmap="viridis"); row[2].set_title("Prediction (m)")
        row[3].imshow(np.where(mask, abs(pred - depth), np.nan), cmap="magma"); row[3].set_title("Absolute error (m)")
        for axis in row: axis.axis("off")
    figure.tight_layout(); figure.savefig(output / f"validation_epoch_{epoch:03d}.png", dpi=150); plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("spine_dataset")); parser.add_argument("--output-dir", type=Path, default=Path("depth_training_skip_output"))
    parser.add_argument("--encoder", choices=("densenet121", "densenet169","resnet50", "efficientnet_b0"), default="densenet121")
    parser.add_argument("--epochs", type=int, default=100); parser.add_argument("--batch-size", type=int, default=4); parser.add_argument("--image-size", type=int, default=352)
    parser.add_argument("--learning-rate", type=float, default=1e-4); parser.add_argument("--depth-scale", type=float, default=.001)
    parser.add_argument("--max-depth-m", type=float, default=None, help="Default: maximum valid depth in all 81 maps.")
    parser.add_argument("--lambda-depth", type=float, default=.1); parser.add_argument("--seed", type=int, default=42); parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto"); parser.add_argument("--no-pretrained", action="store_true"); parser.add_argument("--encoder-checkpoint", type=Path, help="Optional local encoder state dict (.pt/.pth)."); parser.add_argument("--resplit", action="store_true")
    parser.add_argument("--lambda-edge", type=float, default=.1)
    args = parser.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    ids = discover_pairs(args.dataset_root); split = fixed_split(ids, args.output_dir, seed=args.seed, resplit=args.resplit)
    if args.max_depth_m is None:
        maxima = []
        for key in ids:
            values = np.load(args.dataset_root / "depth_npy" / f"depth_{key}.npy")
            values = values[np.isfinite(values) & (values > 0)]
            if values.size: maxima.append(float(values.max()))
        if not maxima: raise RuntimeError("The dataset contains no finite positive depth values.")
        args.max_depth_m = max(maxima) * args.depth_scale
    train_set = SpineDepthDataset(args.dataset_root, split["train"], args.image_size, args.depth_scale, training=True)
    val_set = SpineDepthDataset(args.dataset_root, split["validation"], args.image_size, args.depth_scale)
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_set, args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    model = DepthModel(args.encoder, not args.no_pretrained, args.max_depth_m, args.encoder_checkpoint).to(device)
    criterion = DepthCompositeLoss(args.lambda_depth, args.lambda_edge, args.max_depth_m).to(device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=.5, patience=10); history, best = [], float("inf")
    (args.output_dir / "config.json").write_text(json.dumps({**vars(args), "device": str(device), "train_samples": len(train_set), "validation_samples": len(val_set), "architecture": "aspp_skip_connections_bilinear_decoder_v4"}, indent=2, default=str))
    print(f"Training {args.encoder} on {device}: {len(train_set)} train / {len(val_set)} validation; max depth {args.max_depth_m:.4f} m")
    for epoch in range(1, args.epochs + 1):
        train = run_epoch(model, train_loader, criterion, optimizer, device); validation = run_epoch(model, val_loader, criterion, None, device); scheduler.step(validation["total"])
        row = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"], **{f"train_{k}": v for k, v in train.items()}, **{f"val_{k}": v for k, v in validation.items()}}; history.append(row)
        print(f"Epoch {epoch:03d}/{args.epochs}: train={train['total']:.5f}, val={validation['total']:.5f}, val MAE={validation['mae_m']:.5f} m")
        checkpoint = {"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "validation": validation, "config": vars(args)}
        torch.save(checkpoint, args.output_dir / "last_model.pt")
        if validation["total"] < best: best = validation["total"]; torch.save(checkpoint, args.output_dir / "best_model.pt")
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs: save_examples(model, val_loader, device, args.output_dir, epoch)
    with open(args.output_dir / "metrics.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0].keys()); writer.writeheader(); writer.writerows(history)
    figure, axis = plt.subplots(1, 2, figsize=(12, 4)); axis[0].plot([x["train_total"] for x in history], label="train"); axis[0].plot([x["val_total"] for x in history], label="validation"); axis[0].set_title("Composite loss"); axis[0].legend()
    axis[1].plot([x["val_mae_m"] for x in history], label="MAE (m)"); axis[1].plot([x["val_rmse_m"] for x in history], label="RMSE (m)"); axis[1].set_title("Validation depth metrics"); axis[1].legend()
    for a in axis: a.set_xlabel("Epoch"); a.grid(alpha=.25)
    figure.tight_layout(); figure.savefig(args.output_dir / "training_curves.png", dpi=160); plt.close(figure)
    print(f"Finished. Best validation loss: {best:.6f}. Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__": main()
