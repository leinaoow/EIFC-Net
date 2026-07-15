"""Inference and quantitative evaluation for EIFC-Net."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from kornia.metrics import AverageMeter
from torch.utils.data import DataLoader
from tqdm import tqdm

import dataset
from configs import from_dict
from modules import Fuse
from utils.evaluator import Evaluator
from utils.img_read import img_read, img_save, tensor_to_image, ycbcr_to_rgb


def _fused_tensor(model_output):
    if isinstance(model_output, (tuple, list)):
        if not model_output:
            raise RuntimeError("The model returned an empty output sequence.")
        return model_output[0]
    return model_output


def load_config(config_path: Path):
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid configuration file: {config_path}")
    return from_dict(config)


def build_test_loader(cfg, device: torch.device) -> DataLoader:
    dataset_class = getattr(dataset, cfg.dataset_name)
    test_dataset = dataset_class(cfg, "test")
    return DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=test_dataset.collate_fn,
        pin_memory=device.type == "cuda",
    )


def load_model(checkpoint_path: Path, device: torch.device) -> Fuse:
    model = Fuse()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("fuse_net", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def run_inference(
    cfg,
    checkpoint_path: Path,
    output_dir: Path,
    output_mode: str,
    device: torch.device,
) -> None:
    test_loader = build_test_loader(cfg, device)
    model = load_model(checkpoint_path, device)
    output_dir.mkdir(parents=True, exist_ok=True)

    inference_times: list[float] = []
    pin_memory = device.type == "cuda"

    with torch.inference_mode():
        for ir_images, vi_images, vi_cbcr, image_names in tqdm(
            test_loader, total=len(test_loader), ncols=80, desc="Fusing"
        ):
            ir_images = ir_images.to(device, non_blocking=pin_memory)
            vi_images = vi_images.to(device, non_blocking=pin_memory)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start_time = time.perf_counter()
            fused_images = _fused_tensor(model(ir_images, vi_images)).clamp(0.0, 1.0)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_times.append(time.perf_counter() - start_time)

            image_name = image_names[0]
            if output_mode == "gray":
                fused = (fused_images.squeeze().cpu().numpy() * 255.0).round()
                img_save(np.clip(fused, 0, 255).astype(np.uint8), image_name, str(output_dir))
            else:
                if not torch.is_tensor(vi_cbcr):
                    raise RuntimeError(
                        "RGB output requires the dataset to return visible Cb/Cr channels."
                    )
                vi_cbcr = vi_cbcr.to(device, non_blocking=pin_memory)
                fused_ycbcr = torch.cat((fused_images, vi_cbcr), dim=1)
                fused_rgb = tensor_to_image(ycbcr_to_rgb(fused_ycbcr)) * 255.0
                fused_rgb = np.clip(fused_rgb, 0, 255).astype(np.uint8)
                img_save(fused_rgb, image_name, str(output_dir), mode="RGB")

    measured_times = inference_times[1:] if len(inference_times) > 1 else inference_times
    if measured_times:
        logging.info("Mean inference time: %.6f s/image", float(np.mean(measured_times)))


def evaluate(cfg, output_dir: Path, device: torch.device) -> dict[str, float]:
    test_loader = build_test_loader(cfg, device)
    metric_names = ("EN", "SD", "SF", "MI", "VIF", "Qabf", "AG")
    metric_meters = {name: AverageMeter() for name in metric_names}

    for ir_images, vi_images, _, image_names in tqdm(
        test_loader, total=len(test_loader), ncols=80, desc="Evaluating"
    ):
        ir_image = ir_images.numpy().squeeze() * 255.0
        vi_image = vi_images.numpy().squeeze() * 255.0
        fused_path = output_dir / image_names[0]
        fused_image = img_read(str(fused_path), mode="L").numpy().squeeze() * 255.0

        height, width = fused_image.shape
        if height % 2 != 0 or width % 2 != 0:
            fused_image = fused_image[: height - height % 2, : width - width % 2]
        if fused_image.shape != ir_image.shape or fused_image.shape != vi_image.shape:
            fused_image = cv2.resize(
                fused_image,
                (ir_image.shape[1], ir_image.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )

        metric_meters["EN"].update(Evaluator.EN(fused_image))
        metric_meters["SD"].update(Evaluator.SD(fused_image))
        metric_meters["SF"].update(Evaluator.SF(fused_image))
        metric_meters["MI"].update(Evaluator.MI(fused_image, ir_image, vi_image))
        metric_meters["VIF"].update(Evaluator.VIFF(fused_image, ir_image, vi_image))
        metric_meters["Qabf"].update(Evaluator.Qabf(fused_image, ir_image, vi_image))
        metric_meters["AG"].update(Evaluator.AG(fused_image))

    results = {name: round(float(meter.avg), 3) for name, meter in metric_meters.items()}
    result_path = output_dir.parent / f"{output_dir.name}_result.txt"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open("w", encoding="utf-8") as file:
        for name in metric_names:
            file.write(f"{name}: {results[name]:.3f}\n")

    logging.info("Evaluation results: %s", results)
    logging.info("Saved evaluation summary to %s", result_path)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate EIFC-Net.")
    parser.add_argument(
        "--cfg",
        type=Path,
        default=Path("configs/cfg.yaml"),
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--ckpt_path",
        type=Path,
        default=None,
        help="Path to the trained checkpoint. Defaults to models/<exp_name>.pth.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=None,
        help="Directory for fused images.",
    )
    parser.add_argument(
        "--mode",
        choices=("gray", "RGB"),
        default="gray",
        help="Output image mode.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="PyTorch device, for example 'cuda', 'cuda:0', or 'cpu'.",
    )
    parser.add_argument(
        "--evaluate_only",
        action="store_true",
        help="Skip inference and evaluate images already present in out_dir.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(filename)s:%(lineno)d | %(levelname)s | %(message)s",
    )

    cfg = load_config(args.cfg)
    device = torch.device(args.device)
    checkpoint_path = args.ckpt_path or Path("models") / f"{cfg.exp_name}.pth"
    output_dir = args.out_dir or Path("test_result") / cfg.dataset_name / cfg.exp_name

    if not args.evaluate_only:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        run_inference(cfg, checkpoint_path, output_dir, args.mode, device)

    evaluate(cfg, output_dir, device)


if __name__ == "__main__":
    main()
