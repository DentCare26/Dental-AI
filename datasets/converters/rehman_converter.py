"""
Rehman et al. Dataset Converter.
Reference: Rehman et al., "Hybrid Approach for Dental X-Ray Tooth Segmentation"

Expected raw directory layout:
    data/raw/rehman/
    ├── images/          (panoramic X-rays, JPEG/PNG)
    └── masks/           (binary instance masks OR per-tooth polygon JSONs)
       OR
    └── annotations.json  (COCO-style, if provided)

The Rehman dataset provides tooth-level binary masks with FDI annotations.
This converter builds a COCO-instance-segmentation JSON.

Output:  data/processed/rehman/{train,val}.json
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


# Reuse FDI mapping from dentex converter
FDI_TO_IDX: dict[int, int] = {}
_idx = 0
for _q in range(1, 5):
    for _p in range(1, 9):
        FDI_TO_IDX[_q * 10 + _p] = _idx
        _idx += 1


class RehmanConverter:
    """
    Converts Rehman et al. annotations to COCO-instance-segmentation JSON.

    Supports two formats:
      A) Pre-existing COCO JSON → just re-split
      B) Raw mask images + CSV/TXT metadata → build from scratch
    """

    def __init__(self, raw_root: str | Path, out_root: str | Path, val_ratio: float = 0.15):
        self.raw_root  = Path(raw_root)
        self.out_root  = Path(out_root)
        self.val_ratio = val_ratio
        self.out_root.mkdir(parents=True, exist_ok=True)

    def convert(self) -> None:
        coco_json = self.raw_root / "annotations.json"
        if coco_json.exists():
            self._convert_from_coco(coco_json)
        else:
            self._convert_from_masks()

    # ── Format A: existing COCO JSON ─────────────────────────────────────────
    def _convert_from_coco(self, json_path: Path) -> None:
        with open(json_path) as f:
            coco = json.load(f)

        # Standardise categories to 0-based FDI index
        cat_remap = {}
        new_cats  = []
        for cat in coco["categories"]:
            fdi  = cat.get("fdi") or int(cat["name"])
            idx  = FDI_TO_IDX.get(fdi, cat["id"] - 1)
            cat_remap[cat["id"]] = idx
            new_cats.append({"id": idx, "name": str(fdi), "fdi": fdi})
        for ann in coco["annotations"]:
            ann["category_id"] = cat_remap.get(ann["category_id"], ann["category_id"])
        coco["categories"] = new_cats

        self._split_and_save(coco)

    # ── Format B: raw binary mask files ──────────────────────────────────────
    def _convert_from_masks(self) -> None:
        images_dir = self.raw_root / "images"
        masks_dir  = self.raw_root / "masks"

        if not images_dir.exists():
            print(f"[RehmanConverter] images/ not found at {images_dir}")
            return

        images, annotations = [], []
        ann_id  = 1

        image_files = sorted(
            f for f in images_dir.iterdir()
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )

        for img_id, img_path in enumerate(tqdm(image_files, desc="Rehman masks"), start=1):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            images.append({
                "id": img_id,
                "file_name": img_path.name,
                "height": h,
                "width": w,
            })

            # Look for corresponding mask directory or file
            mask_path = masks_dir / img_path.stem
            if mask_path.is_dir():
                mask_files = sorted(mask_path.glob("*.png"))
            else:
                single = masks_dir / (img_path.stem + ".png")
                mask_files = [single] if single.exists() else []

            for mask_file in mask_files:
                # Try to parse FDI from filename  e.g. "11_mask.png"
                try:
                    fdi = int(mask_file.stem.split("_")[0])
                except ValueError:
                    fdi = 11  # fallback

                mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    continue

                contours, _ = cv2.findContours(
                    (mask > 127).astype(np.uint8),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                if not contours:
                    continue

                # Merge all contours (tooth may have small holes)
                cnt = max(contours, key=cv2.contourArea)
                area = float(cv2.contourArea(cnt))
                if area < 10:
                    continue

                x, y, bw, bh = cv2.boundingRect(cnt)
                seg = cnt.flatten().tolist()

                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": FDI_TO_IDX.get(fdi, 0),
                    "fdi": fdi,
                    "bbox": [x, y, bw, bh],
                    "area": area,
                    "segmentation": [seg],
                    "iscrowd": 0,
                })
                ann_id += 1

        cats = [{"id": v, "name": str(k), "fdi": k} for k, v in FDI_TO_IDX.items()]
        coco = {"images": images, "annotations": annotations, "categories": cats}
        self._split_and_save(coco)

    # ── split & save ──────────────────────────────────────────────────────────
    def _split_and_save(self, coco: dict) -> None:
        np.random.seed(42)
        all_ids  = [img["id"] for img in coco["images"]]
        val_n    = max(1, int(len(all_ids) * self.val_ratio))
        val_ids  = set(np.random.choice(all_ids, val_n, replace=False).tolist())
        train_ids = set(all_ids) - val_ids

        for split_name, id_set in [("train", train_ids), ("val", val_ids)]:
            imgs = [i for i in coco["images"] if i["id"] in id_set]
            anns = [a for a in coco["annotations"] if a["image_id"] in id_set]
            out  = {"images": imgs, "annotations": anns, "categories": coco["categories"]}
            out_file = self.out_root / f"{split_name}.json"
            with open(out_file, "w") as f:
                json.dump(out, f)
            print(f"[RehmanConverter] {split_name}: {len(imgs)} images, {len(anns)} anns → {out_file}")

        # Symlink images
        img_src = self.raw_root / "images"
        img_dst = self.out_root / "images"
        if img_src.exists() and not img_dst.exists():
            img_dst.symlink_to(img_src.resolve())


def run(raw_root: str, out_root: str, val_ratio: float = 0.15) -> None:
    RehmanConverter(raw_root, out_root, val_ratio).convert()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--raw_root", default="data/raw/rehman")
    p.add_argument("--out_root", default="data/processed/rehman")
    p.add_argument("--val_ratio", type=float, default=0.15)
    args = p.parse_args()
    run(args.raw_root, args.out_root, args.val_ratio)
