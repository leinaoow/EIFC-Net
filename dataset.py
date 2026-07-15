"""Dataset definitions for paired infrared and visible image fusion."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal, Sequence

import torch
from torch.utils.data import Dataset
from torchvision.transforms import Compose, Resize

from configs import ConfigDict
from utils.img_read import img_read


def _read_split_file(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset split file not found: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _list_image_names(directory: Path) -> list[str]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    return sorted(path.name for path in directory.iterdir() if path.is_file())


def _crop_to_even_size(*images: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
    reference = next((image for image in images if torch.is_tensor(image)), None)
    if reference is None:
        return images

    height, width = reference.shape[-2:]
    even_height = height - height % 2
    even_width = width - width % 2

    cropped: list[torch.Tensor | None] = []
    for image in images:
        if torch.is_tensor(image):
            cropped.append(image[..., :even_height, :even_width])
        else:
            cropped.append(image)
    return tuple(cropped)


class _PairedFusionDataset(Dataset):
    """Base dataset for aligned infrared and visible image pairs."""

    def __init__(self, cfg: ConfigDict, mode: str) -> None:
        super().__init__()
        self.cfg = cfg
        self.mode = mode
        self.resize = Compose([Resize((cfg.img_size, cfg.img_size))])
        self.img_list: Sequence[str] = []
        self.ir_path = Path()
        self.vi_path = Path()

    def __len__(self) -> int:
        return len(self.img_list)

    def __getitem__(self, index: int):
        image_name = self.img_list[index]
        ir_image = img_read(str(self.ir_path / image_name), mode="L")
        vi_image, vi_cbcr = img_read(str(self.vi_path / image_name), mode="YCbCr")

        if self.mode == "train":
            ir_image = self.resize(ir_image)
            vi_image = self.resize(vi_image)
            vi_cbcr = None
        else:
            ir_image, vi_image, vi_cbcr = _crop_to_even_size(ir_image, vi_image, vi_cbcr)

        return ir_image, vi_image, vi_cbcr, image_name

    @staticmethod
    def collate_fn(batch):
        ir_images, vi_images, vi_cbcr_images, image_names = zip(*batch)
        ir_batch = torch.stack(ir_images, dim=0)
        vi_batch = torch.stack(vi_images, dim=0)

        if all(torch.is_tensor(image) for image in vi_cbcr_images):
            vi_cbcr_batch = torch.stack(vi_cbcr_images, dim=0)
        elif all(image is None for image in vi_cbcr_images):
            vi_cbcr_batch = None
        else:
            vi_cbcr_batch = vi_cbcr_images

        return ir_batch, vi_batch, vi_cbcr_batch, image_names

    # Kept as an alias for compatibility with earlier configuration files.
    __collate_fn__ = collate_fn


class M3FD(_PairedFusionDataset):
    """M3FD paired-image dataset."""

    def __init__(self, cfg: ConfigDict, mode: Literal["train", "val", "test"]) -> None:
        if mode not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported M3FD mode: {mode}")
        super().__init__(cfg, mode)

        root = Path(cfg.dataset_root)
        self.img_list = _read_split_file(root / "meta" / f"{mode}.txt")
        if mode in {"train", "val"}:
            self.ir_path = root / "ir"
            self.vi_path = root / "vi"
        else:
            self.ir_path = root / "test" / "ir"
            self.vi_path = root / "test" / "vi"

        logging.info("M3FD (%s): loaded %d image pairs", mode, len(self.img_list))


class MSRS(_PairedFusionDataset):
    """MSRS paired-image dataset."""

    def __init__(self, cfg: ConfigDict, mode: Literal["train", "test"]) -> None:
        if mode not in {"train", "test"}:
            raise ValueError(f"Unsupported MSRS mode: {mode}")
        super().__init__(cfg, mode)

        root = Path(cfg.dataset_root) / mode
        self.ir_path = root / "ir"
        self.vi_path = root / "vi"
        self.img_list = _list_image_names(self.ir_path)

        logging.info("MSRS (%s): loaded %d image pairs", mode, len(self.img_list))


class RoadScene(_PairedFusionDataset):
    """RoadScene paired-image dataset."""

    def __init__(self, cfg: ConfigDict, mode: Literal["train", "val", "test"]) -> None:
        if mode not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported RoadScene mode: {mode}")
        super().__init__(cfg, mode)

        root = Path(cfg.dataset_root)
        if mode in {"train", "val"}:
            self.ir_path = root / "ir"
            self.vi_path = root / "vi"
        else:
            self.ir_path = root / "test" / "ir"
            self.vi_path = root / "test" / "vi"

        split_file = root / f"{mode}.txt"
        self.img_list = (
            _read_split_file(split_file)
            if split_file.is_file()
            else _list_image_names(self.ir_path)
        )

        logging.info("RoadScene (%s): loaded %d image pairs", mode, len(self.img_list))


class TNO(_PairedFusionDataset):
    """TNO paired-image test dataset."""

    def __init__(self, cfg: ConfigDict, mode: Literal["test"] = "test") -> None:
        if mode != "test":
            raise ValueError("TNO is configured as a test-only dataset.")
        super().__init__(cfg, mode)

        root = Path(cfg.dataset_root)
        test_root = root / "test" if (root / "test" / "ir").is_dir() else root
        self.ir_path = test_root / "ir"
        self.vi_path = test_root / "vi"
        self.img_list = _list_image_names(self.ir_path)

        logging.info("TNO (%s): loaded %d image pairs", mode, len(self.img_list))
