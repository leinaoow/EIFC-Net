"""Fuse paired infrared and visible images with a trained EIFC-Net checkpoint."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from modules import Fuse
from utils import utils


def _fused_tensor(model_output):
    """Return the fused image tensor for tensor or tuple-style model outputs."""
    if isinstance(model_output, (tuple, list)):
        if not model_output:
            raise RuntimeError("The model returned an empty output sequence.")
        return model_output[0]
    return model_output


def load_model(checkpoint_path: Path, device: torch.device) -> Fuse:
    model = Fuse()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("fuse_net", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def fuse_pair(
    model: Fuse,
    ir_path: Path,
    vi_path: Path,
    output_path: Path,
    device: torch.device,
) -> None:
    ir_image = utils.get_train_images(
        str(ir_path), height=None, width=None, flag=False
    ).to(device)
    vi_image, vi_cb, vi_cr = utils.get_test_images_color(
        str(vi_path), height=None, width=None, flag=True
    )
    vi_image = vi_image.to(device)

    fused_image = _fused_tensor(model(ir_image, vi_image)).clamp(0.0, 1.0)
    utils.save_image_color(fused_image, vi_cb, vi_cr, str(output_path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EIFC-Net image fusion.")
    parser.add_argument(
        "--model_path",
        type=Path,
        default=Path("models/EIFC-Net.pth"),
        help="Path to the trained checkpoint.",
    )
    parser.add_argument(
        "--ir_dir",
        type=Path,
        default=Path("test_imgs/ir"),
        help="Directory containing infrared images.",
    )
    parser.add_argument(
        "--vi_dir",
        type=Path,
        default=Path("test_imgs/vi"),
        help="Directory containing visible images with matching filenames.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("test_output"),
        help="Directory used to save fused images.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="PyTorch device, for example 'cuda', 'cuda:0', or 'cpu'.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    if not args.model_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.model_path}")
    if not args.ir_dir.is_dir():
        raise FileNotFoundError(f"Infrared image directory not found: {args.ir_dir}")
    if not args.vi_dir.is_dir():
        raise FileNotFoundError(f"Visible image directory not found: {args.vi_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = load_model(args.model_path, device)

    ir_paths, ir_names = utils.list_images_test(str(args.ir_dir))
    missing_pairs = 0

    with torch.inference_mode():
        for ir_path, image_name in zip(ir_paths, ir_names):
            vi_path = args.vi_dir / image_name
            if not vi_path.is_file():
                logging.warning("Visible image not found for %s", image_name)
                missing_pairs += 1
                continue

            output_path = args.output_dir / image_name
            fuse_pair(model, Path(ir_path), vi_path, output_path, device)
            logging.info("Saved fused image: %s", output_path)

    logging.info("Fusion completed. Missing pairs: %d", missing_pairs)


if __name__ == "__main__":
    main()
