from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from models import DentalRTDETRv2
from utils import box_cxcywh_to_xyxy, load_yaml


DISEASE_NAMES = ["Healthy", "Caries", "Periapical", "DeepCaries", "Other"]


def parse_args():
    p = argparse.ArgumentParser("Dental RT-DETRv2 inference")
    p.add_argument("--model-config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--output", default="outputs/predict.jpg")
    p.add_argument("--stage", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--img-size", nargs=2, type=int, default=[1280, 640], metavar=("W", "H"))
    p.add_argument("--score-thresh", type=float, default=0.35)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def letterbox(img: np.ndarray, size: tuple[int, int]):
    target_w, target_h = size
    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))

    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    pad_x = (target_w - nw) // 2
    pad_y = (target_h - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


def to_tensor(img_rgb: np.ndarray) -> torch.Tensor:
    x = img_rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = (x - mean) / std
    x = np.transpose(x, (2, 0, 1))
    return torch.from_numpy(x)


def label_from_class(stage: int, cls_id: int) -> str:
    if stage == 1:
        return f"Q{cls_id + 1}"
    return f"Tooth:{cls_id}"


def main():
    args = parse_args()

    model_cfg = load_yaml(args.model_config)
    model = DentalRTDETRv2(model_cfg, stage=args.stage)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=False)
    model.to(args.device).eval()

    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        raise FileNotFoundError(args.image)
    orig_h, orig_w = img_bgr.shape[:2]

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    inp, scale, pad_x, pad_y = letterbox(img_rgb, tuple(args.img_size))

    x = to_tensor(inp).unsqueeze(0).to(args.device)

    with torch.no_grad():
        out = model(x, targets=None)

    logits = out["pred_logits"].sigmoid()[0]   # (Nq, C)
    boxes  = out["pred_boxes"][0]              # (Nq, 4), normalized on padded image
    scores, labels = logits.max(dim=-1)

    keep = scores > args.score_thresh
    if keep.sum() == 0:
        print("No detections above threshold.")
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.output, img_bgr)
        return

    scores = scores[keep]
    labels = labels[keep]
    boxes  = boxes[keep]

    # convert to pixel coordinates in padded image
    pad_h, pad_w = args.img_size[1], args.img_size[0]
    boxes_xyxy = box_cxcywh_to_xyxy(boxes)
    boxes_xyxy[:, [0, 2]] *= pad_w
    boxes_xyxy[:, [1, 3]] *= pad_h

    vis = img_bgr.copy()
    for i in range(boxes_xyxy.shape[0]):
        x1, y1, x2, y2 = boxes_xyxy[i].tolist()

        # undo padding + scale
        x1 = (x1 - pad_x) / max(scale, 1e-6)
        y1 = (y1 - pad_y) / max(scale, 1e-6)
        x2 = (x2 - pad_x) / max(scale, 1e-6)
        y2 = (y2 - pad_y) / max(scale, 1e-6)

        x1 = int(np.clip(x1, 0, orig_w - 1))
        y1 = int(np.clip(y1, 0, orig_h - 1))
        x2 = int(np.clip(x2, 0, orig_w - 1))
        y2 = int(np.clip(y2, 0, orig_h - 1))

        cls_id = int(labels[i].item())
        score = float(scores[i].item())
        label = f"{label_from_class(args.stage, cls_id)} {score:.2f}"

        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis, label, (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)
    print(f"Saved prediction to: {out_path}")


if __name__ == "__main__":
    main()
