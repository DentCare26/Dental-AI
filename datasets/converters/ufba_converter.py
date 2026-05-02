"""
UFBA Dataset Converter.
Reference: UFBA-UESC Dental Images dataset (panoramic X-rays with caries labels)

Expected raw directory layout:
    data/raw/ufba/
    ├── images/           (panoramic X-rays)
    ├── labels/           (YOLO .txt files  OR  COCO JSON)
    │   └── *.txt         (class_id cx cy w h  — normalised)
    OR
    └── annotations.json  (COCO-style)

UFBA disease classes mapped:
    0 → Caries (primary annotation)

Output:  data/processed/ufba/{train,val}.json
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


UFBA_CATEGORIES = [
    {"id": 0, "name": "caries"},
    {"id": 1, "name": "periapical"},
    {"id": 2, "name": "deep_caries"},
]


class UFBAConverter:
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
            self._convert_from_yolo_labels()

    # ── COCO JSON ─────────────────────────────────────────────────────────────
    def _convert_from_coco(self, json_path: Path) -> None:
        with open(json_path) as f:
            coco = json.load(f)
        self._split_and_save(coco)

    # ── YOLO label format (.txt) ───────────────────────────────────────────────
    def _convert_from_yolo_labels(self) -> None:
        images_dir = self.raw_root / "images"
        labels_dir = self.raw_root / "labels"

        if not images_dir.exists():
            print(f"[UFBAConverter] images/ not found: {images_dir}")
            return

        images, annotations = [], []
        ann_id = 1

        img_files = sorted(
            f for f in images_dir.iterdir()
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )

        for img_id, img_path in enumerate(tqdm(img_files, desc="UFBA labels"), start=1):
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

            label_file = labels_dir / (img_path.stem + ".txt")
            if not label_file.exists():
                continue

            with open(label_file) as f:
                lines = f.read().strip().splitlines()

            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id          = int(parts[0])
                cx, cy, bw, bh  = map(float, parts[1:5])

                # Convert YOLO normalised→pixel absolute
                x1 = (cx - bw / 2) * w
                y1 = (cy - bh / 2) * h
                abs_w = bw * w
                abs_h = bh * h

                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls_id,
                    "bbox": [round(x1, 2), round(y1, 2), round(abs_w, 2), round(abs_h, 2)],
                    "area": round(abs_w * abs_h, 2),
                    "segmentation": [],
                    "iscrowd": 0,
                })
                ann_id += 1

        coco = {
            "images": images,
            "annotations": annotations,
            "categories": UFBA_CATEGORIES,
        }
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
            print(f"[UFBAConverter] {split_name}: {len(imgs)} images, {len(anns)} anns → {out_file}")

        img_src = self.raw_root / "images"
        img_dst = self.out_root / "images"
        if img_src.exists() and not img_dst.exists():
            img_dst.symlink_to(img_src.resolve())


def run(raw_root: str, out_root: str, val_ratio: float = 0.15) -> None:
    UFBAConverter(raw_root, out_root, val_ratio).convert()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--raw_root", default="data/raw/ufba")
    p.add_argument("--out_root", default="data/processed/ufba")
    p.add_argument("--val_ratio", type=float, default=0.15)
    args = p.parse_args()
    run(args.raw_root, args.out_root, args.val_ratio)
