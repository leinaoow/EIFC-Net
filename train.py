"""Training entry point for EIFC-Net."""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from kornia.metrics import AverageMeter
from torch.utils.data import DataLoader
from tqdm import tqdm

import dataset
from configs import from_dict
from modules import Fuse, FusionLoss

try:
    import wandb
except ImportError:  # Optional experiment tracking dependency.
    wandb = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: Path):
    with config_path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file)
    if not isinstance(raw_config, dict):
        raise ValueError(f"Invalid configuration file: {config_path}")
    return raw_config, from_dict(raw_config)


def init_experiment_logger(cfg, raw_config: dict[str, Any]):
    mode = getattr(cfg, "wandb_mode", "disabled")
    if mode == "disabled":
        return None
    if wandb is None:
        raise ImportError("wandb is required when wandb_mode is not 'disabled'.")

    return wandb.init(
        project=cfg.project_name,
        name=f"{cfg.dataset_name}_{cfg.exp_name}",
        config=raw_config,
        mode=mode,
    )


def scalar_log_dict(values: dict[str, Any]) -> dict[str, float]:
    result: dict[str, float] = {}
    for key, value in values.items():
        if torch.is_tensor(value):
            value = value.detach().item()
        result[key] = float(value)
    return result


def resume_training(
    checkpoint_path: Path,
    model: Fuse,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
) -> int | None:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("fuse_net", checkpoint)
    model.load_state_dict(state_dict)

    if isinstance(checkpoint, dict):
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        if "epoch" in checkpoint:
            return int(checkpoint["epoch"]) + 1
    return None


def train(config_path: Path, device_name: str | None = None) -> None:
    raw_config, cfg = load_config(config_path)
    set_seed(int(cfg.seed))

    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    pin_memory = device.type == "cuda"

    model = Fuse().to(device)
    criterion = FusionLoss(alpha=1.0, beta=0.5).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr_i)

    def lr_factor(epoch: int) -> float:
        progress = min(epoch / max(int(cfg.num_epochs), 1), 1.0)
        return (1.0 - progress) * (1.0 - cfg.lr_f) + cfg.lr_f

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)

    start_epoch = int(cfg.start_epoch)
    resume_path = getattr(cfg, "resume", None)
    if resume_path:
        resume_epoch = resume_training(
            Path(resume_path), model, optimizer, scheduler, device
        )
        if resume_epoch is not None:
            start_epoch = max(start_epoch, resume_epoch)
        logging.info("Resumed training from %s", resume_path)

    dataset_class = getattr(dataset, cfg.dataset_name)
    train_dataset = dataset_class(cfg, "train")
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=train_dataset.collate_fn,
        pin_memory=pin_memory,
    )

    run = init_experiment_logger(cfg, raw_config)
    checkpoint_dir = Path(getattr(cfg, "checkpoint_dir", "models"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    logging.info("Training on %s", device)
    for epoch in range(start_epoch, int(cfg.num_epochs)):
        model.train()
        total_loss_meter = AverageMeter()
        component_meters: dict[str, AverageMeter] = {}

        progress_bar = tqdm(train_loader, total=len(train_loader), ncols=100)
        for ir_images, vi_images, _, _ in progress_bar:
            ir_images = ir_images.to(device, non_blocking=pin_memory)
            vi_images = vi_images.to(device, non_blocking=pin_memory)

            optimizer.zero_grad(set_to_none=True)
            fused_images = model(ir_images, vi_images)
            total_loss, loss_logs = criterion(fused_images, ir_images, vi_images)
            total_loss.backward()
            optimizer.step()

            total_loss_meter.update(float(total_loss.detach().item()))
            for name, value in scalar_log_dict(loss_logs).items():
                component_meters.setdefault(name, AverageMeter()).update(value)

            progress_bar.set_description(f"Epoch {epoch + 1}/{cfg.num_epochs}")
            progress_bar.set_postfix(loss=f"{total_loss_meter.avg:.6f}")

        scheduler.step()
        epoch_logs = {
            "total_loss": float(total_loss_meter.avg),
            "lr": float(optimizer.param_groups[0]["lr"]),
            **{name: float(meter.avg) for name, meter in component_meters.items()},
        }

        logging.info(
            "Epoch %d/%d | lr=%.8f | total_loss=%.6f",
            epoch + 1,
            cfg.num_epochs,
            optimizer.param_groups[0]["lr"],
            total_loss_meter.avg,
        )
        if run is not None:
            run.log(epoch_logs, step=epoch + 1)

        if (epoch + 1) % int(cfg.epoch_gap) == 0:
            checkpoint_path = checkpoint_dir / f"{cfg.exp_name}_epoch_{epoch + 1}.pth"
            torch.save(
                {
                    "epoch": epoch,
                    "fuse_net": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                checkpoint_path,
            )
            logging.info("Saved checkpoint to %s", checkpoint_path)

        if device.type == "cuda":
            torch.cuda.empty_cache()

    if run is not None:
        run.finish()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EIFC-Net.")
    parser.add_argument(
        "--cfg",
        type=Path,
        default=Path("configs/cfg.yaml"),
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="PyTorch device, for example 'cuda', 'cuda:0', or 'cpu'.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(filename)s:%(lineno)d | %(levelname)s | %(message)s",
    )
    train(args.cfg, args.device)


if __name__ == "__main__":
    main()
