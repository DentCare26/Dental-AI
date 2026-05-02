"""
DENTEX Dataset Converter.
Converts DENTEX challenge annotations (JSON / NIfTI) → COCO-style JSON.

DENTEX provides three annotation levels:
  - Quadrant:  4-class bounding boxes  (dentex_quadrant/)
  - Enumeration: Quadrant+Tooth,  32-class FDI boxes + instance masks
  - Disease:     Quadrant+Tooth+Disease, 5 pathology classes per tooth

Expected raw directory layout:
    data/raw/dentex/
    ├── quadrant/
    │   ├── images/               (panoramic X-rays, JPEG/PNG)
    │   └── annotations.json      (COCO-style from DENTEX official)
    ├── enumeration/
    │   ├── images/
    │   └── annotations.json
    └── disease/
        ├── images/
        └── annotations.json

Output:  data/processed/dentex/{quadrant,enumeration,disease}/{train,val}.json
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Literal

import numpy as np
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# FDI to 0-based index mapping
# ─────────────────────────────────────────────────────────────────────────────
FDI_TO_IDX: dict[int, int] = {}
idx = 0
for q in range(1, 5):
    for p in range(1, 9):
        FDI_TO_IDX[q * 10 + p] = idx
        idx += 1
IDX_TO_FDI: dict[int, int] = {v: k for k, v in FDI_TO_IDX.items()}

DISEASE_MAP: dict[str, int] = {
    "healthy": 0,
    "caries": 1,
    "periapical": 2,
    "deep_caries": 3,
    "other": 4,
}

QUADRANT_NAMES = {1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4"}


# ─────────────────────────────────────────────────────────────────────────────
class DentexConverter:
    """
    Converts DENTEX annotations to a normalised COCO-style JSON.
    All box coordinates are kept in COCO format: [x, y, w, h] (pixel-absolute).
    An extra field 'fdi' is added to each annotation for tooth enumeration tasks.
    Disease class stored in 'disease_category_id'.
    """

    def __init__(self, raw_root: str | Path, out_root: str | Path, val_ratio: float = 0.15):
        self.raw_root  = Path(raw_root)
        self.out_root  = Path(out_root)
        self.val_ratio = val_ratio

    # ── public API ────────────────────────────────────────────────────────────
    def convert_all(self) -> None:
        for level in ("quadrant", "enumeration", "disease"):
            src = self.raw_root / level
            if src.exists():
                self._convert_level(level, src)
            else:
                print(f"[DentexConverter] Skipping {level} — directory not found: {src}")

    # ── private ───────────────────────────────────────────────────────────────
    def _convert_level(
        self,
        level: Literal["quadrant", "enumeration", "disease"],
        src_dir: Path,
    ) -> None:
        ann_file = src_dir / "annotations.json"
        if not ann_file.exists():
            print(f"[DentexConverter] {ann_file} missing — skipping {level}")
            return

        with open(ann_file) as f:
            coco = json.load(f)

        images      = coco["images"]
        annotations = coco["annotations"]
        categories  = coco.get("categories", [])

        # Remap to standardised categories per task
        if level == "quadrant":
            categories = [{"id": i, "name": f"Q{i+1}"} for i in range(4)]
            for ann in annotations:
                # Support source labels in {1..4} or {0..3}
                if ann.get("category_id", 0) in [1, 2, 3, 4]:
                    ann["category_id"] = int(ann["category_id"]) - 1
                else:
                    ann["category_id"] = int(ann.get("category_id", 0))
        elif level == "enumeration":
            categories = [{"id": i, "name": str(IDX_TO_FDI[i])} for i in range(32)]
        elif level == "disease":
            categories = [{"id": v, "name": k} for k, v in DISEASE_MAP.items()]

        # Add fdi / disease fields
        for ann in annotations:
            if level == "enumeration":
                fdi = ann.get("attribute", {}).get("fdi") or ann.get("fdi")
                ann["fdi"] = fdi
                ann["category_id"] = FDI_TO_IDX.get(fdi, ann["category_id"])
            elif level == "disease":
                disease = ann.get("attribute", {}).get("disease", "healthy")
                ann["disease_category_id"] = DISEASE_MAP.get(disease.lower(), 0)

        # Train / val split
        np.random.seed(42)
        all_ids   = [img["id"] for img in images]
        val_n     = max(1, int(len(all_ids) * self.val_ratio))
        val_ids   = set(np.random.choice(all_ids, val_n, replace=False).tolist())
        train_ids = set(all_ids) - val_ids

        def _split(id_set):
            img_subset  = [i for i in images if i["id"] in id_set]
            ann_subset  = [a for a in annotations if a["image_id"] in id_set]
            return {"images": img_subset, "annotations": ann_subset, "categories": categories}

        out_dir = self.out_root / level
        out_dir.mkdir(parents=True, exist_ok=True)

        for split_name, id_set in [("train", train_ids), ("val", val_ids)]:
            split_data = _split(id_set)
            out_file   = out_dir / f"{split_name}.json"
            with open(out_file, "w") as f:
                json.dump(split_data, f)
            print(f"[DentexConverter] {level}/{split_name}: {len(split_data['images'])} images, "
                  f"{len(split_data['annotations'])} annotations → {out_file}")

        # Copy / symlink images
        img_src  = src_dir / "images"
        img_dst  = out_dir / "images"
        if img_src.exists() and not img_dst.exists():
            img_dst.symlink_to(img_src.resolve())
            print(f"[DentexConverter] Symlinked images: {img_dst}")


def run(raw_root: str, out_root: str, val_ratio: float = 0.15) -> None:
    conv = DentexConverter(raw_root, out_root, val_ratio)
    conv.convert_all()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_root", default="data/raw/dentex")
    parser.add_argument("--out_root", default="data/processed/dentex")
    parser.add_argument("--val_ratio", type=float, default=0.15)
    args = parser.parse_args()
    run(args.raw_root, args.out_root, args.val_ratio)
