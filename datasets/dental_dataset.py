"""
DentalDataset — unified COCO-format dataset for all three data sources
(DENTEX, Rehman et al., UFBA).

Returns batches compatible with the DentalRTDETRv2 forward() interface:
    images:   FloatTensor (B, 3, H, W)   normalised to [0,1]
    targets:  list[dict] with keys:
        'boxes':    FloatTensor (N, 4)  cxcywh normalised [0, 1]
        'labels':   LongTensor  (N,)
        'masks':    BoolTensor  (N, H, W)   [only when segmentation annotations exist]
        'disease':  LongTensor  (N,)        [only for DENTEX disease split]
        'image_id': int
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pycocotools import mask as maskUtils
from pycocotools.coco import COCO


# ─────────────────────────────────────────────────────────────────────────────
# Augmentation pipelines
# ─────────────────────────────────────────────────────────────────────────────
def build_transforms(split: str, img_size: tuple[int, int] = (1280, 640)) -> A.Compose:
    """
    Args:
        split: 'train' or 'val'
        img_size: (width, height)
    """
    W, H = img_size
    bbox_params = A.BboxParams(
        format="coco",           # [x, y, w, h] absolute
        label_fields=["labels", "ann_ids"],
        min_visibility=0.3,
    )
    if split == "train":
        return A.Compose([
            A.LongestMaxSize(max_size=max(W, H)),
            A.PadIfNeeded(min_height=H, min_width=W, border_mode=cv2.BORDER_CONSTANT),
            A.Rotate(limit=5, p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.GaussNoise(var_limit=(5, 30), p=0.3),
            A.CLAHE(clip_limit=2.0, p=0.3),
            A.HorizontalFlip(p=0.5),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ], bbox_params=bbox_params)
    else:
        return A.Compose([
            A.LongestMaxSize(max_size=max(W, H)),
            A.PadIfNeeded(min_height=H, min_width=W, border_mode=cv2.BORDER_CONSTANT),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ], bbox_params=bbox_params)


# ─────────────────────────────────────────────────────────────────────────────
class DentalDataset(Dataset):
    """
    Unified COCO-style dataset for dental panoramic X-rays.

    Args:
        ann_file:   path to processed COCO JSON
        img_dir:    directory containing images (can be symlink)
        split:      'train' | 'val'
        img_size:   (W, H) in pixels
        with_masks: load and return segmentation masks
        with_disease: load and return 'disease' field
    """

    def __init__(
        self,
        ann_file: str | Path,
        img_dir:  str | Path,
        split:    str = "train",
        img_size: tuple[int, int] = (1280, 640),
        with_masks: bool = False,
        with_disease: bool = False,
    ):
        self.img_dir      = Path(img_dir)
        self.img_size     = img_size  # (W, H)
        self.with_masks   = with_masks
        self.with_disease = with_disease

        self.coco = COCO(str(ann_file))
        self.ids  = list(self.coco.imgs.keys())
        self.transforms = build_transforms(split, img_size)

    # ─────────────────────────────────────────────────────────────────────────
    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        img_id   = self.ids[idx]
        img_info = self.coco.imgs[img_id]
        ann_ids  = self.coco.getAnnIds(imgIds=img_id)
        anns     = self.coco.loadAnns(ann_ids)

        # Load image (grayscale panoramic → convert to 3-ch)
        img_path = self.img_dir / img_info["file_name"]
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img.shape[:2]

        # Build per-annotation arrays
        bboxes   = [a["bbox"] for a in anns]          # [x,y,w,h] absolute
        labels   = [a["category_id"] for a in anns]
        ids_list = [a["id"] for a in anns]

        # ── Augmentation ──────────────────────────────────────────────────────
        transformed = self.transforms(
            image=img,
            bboxes=bboxes,
            labels=labels,
            ann_ids=ids_list,
        )
        img_t     = transformed["image"]            # (3, H, W) float32
        bboxes_t  = transformed["bboxes"]           # list of (x,y,w,h) in augmented image
        labels_t  = transformed["labels"]
        ids_t     = transformed["ann_ids"]

        _, tH, tW = img_t.shape

        # Convert COCO [x,y,w,h] → cxcywh normalised [0,1]
        boxes_norm = []
        for (x, y, w, h) in bboxes_t:
            cx = (x + w / 2) / tW
            cy = (y + h / 2) / tH
            boxes_norm.append([cx, cy, w / tW, h / tH])

        target: dict = {
            "image_id": img_id,
            "boxes":    torch.tensor(boxes_norm, dtype=torch.float32).reshape(-1, 4),
            "labels":   torch.tensor(labels_t,  dtype=torch.long),
            "orig_size": (orig_h, orig_w),
            "size":      (tH, tW),
        }

        # ── Masks ─────────────────────────────────────────────────────────────
        if self.with_masks and anns:
            masks = []
            ann_by_id = {a["id"]: a for a in anns}
            for aid in ids_t:
                a = ann_by_id[aid]
                if a.get("segmentation"):
                    rle = maskUtils.frPyObjects(
                        a["segmentation"], orig_h, orig_w
                    )
                    m = maskUtils.decode(maskUtils.merge(rle)).astype(bool)
                    # Resize mask to match transformed image size
                    m = cv2.resize(
                        m.astype(np.uint8), (tW, tH), interpolation=cv2.INTER_NEAREST
                    ).astype(bool)
                    masks.append(m)
                else:
                    masks.append(np.zeros((tH, tW), dtype=bool))
            target["masks"] = torch.from_numpy(np.stack(masks)) if masks else torch.zeros(0, tH, tW, dtype=torch.bool)

        # ── Disease labels ─────────────────────────────────────────────────────
        if self.with_disease:
            disease = []
            ann_by_id = {a["id"]: a for a in anns}
            for aid in ids_t:
                a = ann_by_id.get(aid, {})
                disease.append(a.get("disease_category_id", 0))
            target["disease"] = torch.tensor(disease, dtype=torch.long)

        return img_t, target


# ─────────────────────────────────────────────────────────────────────────────
def collate_fn(batch: list[tuple]) -> tuple[torch.Tensor, list[dict]]:
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def build_dataloader(
    ann_file: str,
    img_dir: str,
    split: str = "train",
    img_size: tuple = (1280, 640),
    batch_size: int = 4,
    num_workers: int = 4,
    with_masks: bool = False,
    with_disease: bool = False,
) -> DataLoader:
    ds = DentalDataset(
        ann_file=ann_file,
        img_dir=img_dir,
        split=split,
        img_size=img_size,
        with_masks=with_masks,
        with_disease=with_disease,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=(split == "train"),
    )
