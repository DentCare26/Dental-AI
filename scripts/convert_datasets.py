from __future__ import annotations

import argparse

from datasets.converters import DentexConverter, RehmanConverter, UFBAConverter


def parse_args():
    p = argparse.ArgumentParser("Convert dental datasets to COCO")
    p.add_argument("--dataset", choices=["dentex", "rehman", "ufba", "all"], default="all")
    p.add_argument("--raw-root", default="data/raw")
    p.add_argument("--out-root", default="data/processed")
    p.add_argument("--val-ratio", type=float, default=0.15)
    return p.parse_args()


def main():
    args = parse_args()

    if args.dataset in {"dentex", "all"}:
        DentexConverter(f"{args.raw_root}/dentex", f"{args.out_root}/dentex", args.val_ratio).convert_all()
    if args.dataset in {"rehman", "all"}:
        RehmanConverter(f"{args.raw_root}/rehman", f"{args.out_root}/rehman", args.val_ratio).convert()
    if args.dataset in {"ufba", "all"}:
        UFBAConverter(f"{args.raw_root}/ufba", f"{args.out_root}/ufba", args.val_ratio).convert()


if __name__ == "__main__":
    main()
