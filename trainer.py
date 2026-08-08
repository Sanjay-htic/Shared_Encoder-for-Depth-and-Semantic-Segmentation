from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from config import load_config, save_config
from datasetloader import IMAGENET_MEAN, IMAGENET_STD, SpineDepthDataset, discover_pairs, fixed_split
from decoder import BilinearDepthDecoder
from encoder import build_encoder
from loss import DepthCompositeLoss

METRIC_KEYS = ("mae_m", "rmse_m", "abs_rel")


class DepthModel(nn.Module):
    def __init__(self, encoder_name: str, pretrained: bool, max_depth_m: float, encoder_checkpoint=None):
        super().__init__(); self.encoder, channels = build_encoder(encoder_name, pretrained, encoder_checkpoint); self.decoder = BilinearDepthDecoder(channels, max_depth_m)
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(image), image.shape[-2:])


class GlobalStep:
    """Mutable counter so validation image logging stays monotonic across epochs."""
    def __init__(self): self.value = 0
    def next(self) -> int: self.value += 1; return self.value


def depth_metrics(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> Dict[str, float]:
    p, t = prediction[valid], target[valid]
    if not p.numel(): return {"mae_m": float("nan"), "rmse_m": float("nan"), "abs_rel": float("nan")}
    return {"mae_m": (p - t).abs().mean().item(), "rmse_m": torch.sqrt(((p - t) ** 2).mean()).item(),
            "abs_rel": ((p - t).abs() / t.clamp_min(1e-6)).mean().item()}


def colorize(array: np.ndarray, cmap_name: str = "viridis") -> torch.Tensor:
    """NaN-aware normalize-and-colorize of a HxW array to a 3xHxW float tensor in [0, 1]."""
    finite = np.isfinite(array)
    normed = np.zeros_like(array, dtype=np.float32)
    if finite.any():
        vmin, vmax = array[finite].min(), array[finite].max()
        normed[finite] = (array[finite] - vmin) / max(vmax - vmin, 1e-6)
    colored = cm.get_cmap(cmap_name)(np.clip(normed, 0., 1.))[..., :3]
    return torch.from_numpy(colored).permute(2, 0, 1).float()


def log_validation_images(writer: SummaryWriter, global_step: int, image: torch.Tensor, target: torch.Tensor,
                           prediction: torch.Tensor, valid: torch.Tensor, max_items: int = 3) -> None:
    """Log RGB / ground-truth depth / predicted depth / abs-rel-error maps for up to `max_items` samples."""
    display = image.detach().cpu() * IMAGENET_STD + IMAGENET_MEAN
    for i in range(min(max_items, image.shape[0])):
        mask = valid[i, 0].detach().cpu().numpy().astype(bool)
        depth_gt = target[i, 0].detach().cpu().numpy()
        depth_pred = prediction[i, 0].detach().cpu().numpy()
        abs_rel_map = np.where(mask, np.abs(depth_pred - depth_gt) / np.clip(depth_gt, 1e-6, None), np.nan)
        writer.add_image(f"validation_sample_{i}/rgb", display[i].clamp(0, 1), global_step)
        writer.add_image(f"validation_sample_{i}/ground_truth_depth", colorize(np.where(mask, depth_gt, np.nan)), global_step)
        writer.add_image(f"validation_sample_{i}/predicted_depth", colorize(depth_pred), global_step)
        writer.add_image(f"validation_sample_{i}/abs_rel_error", colorize(abs_rel_map, "magma"), global_step)


def run_epoch(model, loader, criterion, optimizer, device, writer: Optional[SummaryWriter] = None,
              image_log_interval: int = 10, image_step: Optional[GlobalStep] = None) -> Dict[str, float]:
    training = optimizer is not None; model.train(training)
    totals: Dict[str, float] = {}; count = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for step, batch in enumerate(loader):
            image, target, valid = batch["image"].to(device), batch["depth"].to(device), batch["valid_mask"].to(device)
            if training: optimizer.zero_grad(set_to_none=True)
            prediction = model(image); loss, values = criterion(prediction, target, valid)
            if training: loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
            metrics = depth_metrics(prediction.detach(), target, valid)
            batch_size = image.shape[0]; count += batch_size
            for key, value in {**values, **metrics}.items():
                scalar = value.item() if torch.is_tensor(value) else value
                totals[key] = totals.get(key, 0.) + scalar * batch_size
            if writer is not None and not training and step % image_log_interval == 0:
                log_validation_images(writer, image_step.next(), image, target, prediction, valid)
    return {key: value / count for key, value in totals.items()}


def save_examples(model, loader, device, output: Path, epoch: int) -> None:
    model.eval(); batch = next(iter(loader)); image = batch["image"].to(device)
    with torch.no_grad(): prediction = model(image).cpu()
    target, valid = batch["depth"], batch["valid_mask"]
    display = image.cpu() * IMAGENET_STD + IMAGENET_MEAN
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


def build_scheduler(optimizer, cfg: Dict):
    kind = (cfg.get("type") or "none").lower()
    if kind == "reduce_on_plateau": return ReduceLROnPlateau(optimizer, mode=cfg.get("mode", "min"), factor=cfg.get("factor", .5), patience=cfg.get("patience", 10))
    if kind == "cosine": return CosineAnnealingLR(optimizer, T_max=cfg.get("t_max", 100))
    if kind == "step": return StepLR(optimizer, step_size=cfg.get("step_size", 30), gamma=cfg.get("gamma", .1))
    if kind == "none": return None
    raise ValueError(f"Unknown scheduler.type '{kind}' (expected reduce_on_plateau | cosine | step | none).")


def scheduler_step(scheduler, validation_total: float) -> None:
    if scheduler is None: return
    if isinstance(scheduler, ReduceLROnPlateau): scheduler.step(validation_total)
    else: scheduler.step()


def load_pretrained_weights(model: nn.Module, path: Path) -> None:
    checkpoint = torch.load(path, map_location="cpu")
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the depth model from a YAML config (see config.yaml).")
    parser.add_argument("--config", type=Path, default=None, help="Path to a config YAML file. Default: config.yaml.")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="key.path=value",
                         help='Override a config value, e.g. --set training.epochs=50 --set model.encoder=resnet50. Repeatable.')
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)

    data_cfg, output_cfg, model_cfg = cfg["data"], cfg["output"], cfg["model"]
    ckpt_cfg, train_cfg, opt_cfg = cfg["checkpoint"], cfg["training"], cfg["optimizer"]
    sched_cfg, loss_cfg, log_cfg = cfg["scheduler"], cfg["loss"], cfg["logging"]

    dataset_root = Path(data_cfg["dataset_root"]); output_dir = Path(output_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(train_cfg["seed"]); np.random.seed(train_cfg["seed"]); torch.manual_seed(train_cfg["seed"])
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(train_cfg["seed"])
    device = torch.device("cuda" if train_cfg["device"] == "auto" and torch.cuda.is_available()
                           else "cpu" if train_cfg["device"] == "auto" else train_cfg["device"])

    ids = discover_pairs(dataset_root)
    split = fixed_split(ids, output_dir, seed=train_cfg["seed"], resplit=data_cfg["resplit"])
    if model_cfg["max_depth_m"] is None:
        maxima = []
        for key in ids:
            values = np.load(dataset_root / "depth_npy" / f"depth_{key}.npy")
            values = values[np.isfinite(values) & (values > 0)]
            if values.size: maxima.append(float(values.max()))
        if not maxima: raise RuntimeError("The dataset contains no finite positive depth values.")
        model_cfg["max_depth_m"] = max(maxima) * data_cfg["depth_scale"]

    train_set = SpineDepthDataset(dataset_root, split["train"], data_cfg["image_size"], data_cfg["depth_scale"], training=True)
    val_set = SpineDepthDataset(dataset_root, split["validation"], data_cfg["image_size"], data_cfg["depth_scale"])
    train_loader = DataLoader(train_set, train_cfg["batch_size"], shuffle=True, num_workers=data_cfg["num_workers"], pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_set, train_cfg["batch_size"], shuffle=False, num_workers=data_cfg["num_workers"], pin_memory=device.type == "cuda")

    encoder_checkpoint = Path(model_cfg["encoder_checkpoint"]) if model_cfg.get("encoder_checkpoint") else None
    model = DepthModel(model_cfg["encoder"], model_cfg["pretrained"], model_cfg["max_depth_m"], encoder_checkpoint).to(device)
    if ckpt_cfg.get("pretrained_weights"):
        load_pretrained_weights(model, Path(ckpt_cfg["pretrained_weights"]))
        print(f"Loaded pretrained weights from {ckpt_cfg['pretrained_weights']}")

    criterion = DepthCompositeLoss(loss_cfg, model_cfg["max_depth_m"]).to(device)
    optimizer = AdamW(model.parameters(), lr=opt_cfg["learning_rate"], weight_decay=opt_cfg["weight_decay"])
    scheduler = build_scheduler(optimizer, sched_cfg)

    start_epoch, best_rmse, best_abs_rel = 1, float("inf"), float("inf")
    if ckpt_cfg.get("resume_from"):
        checkpoint = torch.load(ckpt_cfg["resume_from"], map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"]); optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None: scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint.get("epoch", 0) + 1
        best_rmse = checkpoint.get("best_rmse", best_rmse); best_abs_rel = checkpoint.get("best_abs_rel", best_abs_rel)
        print(f"Resumed from {ckpt_cfg['resume_from']} at epoch {start_epoch}")

    tensorboard_dir = Path(log_cfg["tensorboard_dir"]) if log_cfg.get("tensorboard_dir") else output_dir / "tensorboard"
    writer = SummaryWriter(log_dir=str(tensorboard_dir))
    image_step = GlobalStep()

    resolved_config = {**cfg, "data": {**data_cfg}, "model": {**model_cfg},
                        "resolved": {"device": str(device), "train_samples": len(train_set), "validation_samples": len(val_set),
                                     "architecture": "aspp_skip_connections_bilinear_decoder_v4"}}
    save_config(resolved_config, output_dir)  # persisted up front so a run's exact settings are always reproducible.

    print(f"Training {model_cfg['encoder']} on {device}: {len(train_set)} train / {len(val_set)} validation; "
          f"max depth {model_cfg['max_depth_m']:.4f} m; losses = {[k for k, v in loss_cfg.items() if v.get('enabled')]}")

    history = []
    for epoch in range(start_epoch, train_cfg["epochs"] + 1):
        train = run_epoch(model, train_loader, criterion, optimizer, device)
        validation = run_epoch(model, val_loader, criterion, None, device, writer, log_cfg["image_log_interval"], image_step)
        scheduler_step(scheduler, validation["total"])
        current_lr = optimizer.param_groups[0]["lr"]

        for key, value in train.items(): writer.add_scalar(f"{'Metrics' if key in METRIC_KEYS else 'Loss'}/train_{key}", value, epoch)
        for key, value in validation.items(): writer.add_scalar(f"{'Metrics' if key in METRIC_KEYS else 'Loss'}/validation_{key}", value, epoch)
        writer.add_scalar("LR", current_lr, epoch)

        row = {"epoch": epoch, "learning_rate": current_lr, **{f"train_{k}": v for k, v in train.items()}, **{f"val_{k}": v for k, v in validation.items()}}
        history.append(row)
        print(f"Epoch {epoch:03d}/{train_cfg['epochs']}: train={train['total']:.5f}, val={validation['total']:.5f}, "
              f"val RMSE={validation['rmse_m']:.5f} m, val AbsRel={validation['abs_rel']:.5f}")

        checkpoint = {"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                      "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                      "validation": validation, "config": cfg, "best_rmse": best_rmse, "best_abs_rel": best_abs_rel}
        torch.save(checkpoint, output_dir / "last_model.pt")
        if epoch == 1 or epoch % 10 == 0 or epoch == train_cfg["epochs"]: save_examples(model, val_loader, device, output_dir, epoch)

    with open(output_dir / "metrics.csv", "w", newline="") as handle:
        writer_csv = csv.DictWriter(handle, fieldnames=history[0].keys()); writer_csv.writeheader(); writer_csv.writerows(history)
    figure, axis = plt.subplots(1, 2, figsize=(12, 4))
    axis[0].plot([x["train_total"] for x in history], label="train"); axis[0].plot([x["val_total"] for x in history], label="validation"); axis[0].set_title("Composite loss"); axis[0].legend()
    axis[1].plot([x["val_rmse_m"] for x in history], label="RMSE (m)"); axis[1].plot([x["val_abs_rel"] for x in history], label="AbsRel"); axis[1].set_title("Validation depth metrics"); axis[1].legend()
    for a in axis: a.set_xlabel("Epoch"); a.grid(alpha=.25)
    figure.tight_layout(); figure.savefig(output_dir / "training_curves.png", dpi=160); plt.close(figure)
    writer.close()
    print(f"Finished. Best validation RMSE: {best_rmse:.6f} m, best AbsRel: {best_abs_rel:.6f}. Outputs: {output_dir.resolve()}")


if __name__ == "__main__": main()
