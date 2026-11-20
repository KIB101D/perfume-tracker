#!/usr/bin/env python3
"""Turn labeled folders (from label_with_gemini.py) into a YOLO training dataset.

    python build_dataset.py raw/demo raw/web -o dataset
    python build_dataset.py raw/demo -o dataset --openimages 800   # + 800 photos of the Open Images class "Perfume"

Validation split: whole sources go to val when there are several; with a single video,
blocks of consecutive frames do, so near-identical neighbouring frames never sit on both sides.
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path


def pairs(raw: Path):
    for lbl in sorted((raw / "labels").glob("*.txt")):
        img = raw / "images" / f"{lbl.stem}.jpg"
        if img.exists():
            yield img, lbl


def split(items: list[tuple[Path, Path]], val_share: float, block: int, seed: int):
    by_src = defaultdict(list)
    for img, lbl in items:
        by_src[img.stem.split("__")[0]].append((img, lbl))
    rnd = random.Random(seed)
    train, val = [], []
    if len(by_src) >= 3:
        srcs = sorted(by_src)
        rnd.shuffle(srcs)
        n_val = max(1, round(len(srcs) * val_share))
        for i, s in enumerate(srcs):
            (val if i < n_val else train).extend(by_src[s])
    else:
        every = max(2, round(1 / val_share))
        for s, rows in by_src.items():
            rows.sort(key=lambda r: r[0].stem)
            for b in range(0, len(rows), block):
                (val if (b // block) % every == every - 1 else train).extend(rows[b:b + block])
    return train, val


def put(rows, root: Path, part: str, prefix: str = ""):
    (root / "images" / part).mkdir(parents=True, exist_ok=True)
    (root / "labels" / part).mkdir(parents=True, exist_ok=True)
    for img, lbl in rows:
        shutil.copy2(img, root / "images" / part / f"{prefix}{img.name}")
        # single class: every label line becomes class 0
        lines = [("0 " + ln.split(maxsplit=1)[1]) for ln in lbl.read_text().splitlines() if ln.strip()]
        (root / "labels" / part / f"{prefix}{lbl.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


def add_openimages(root: Path, n: int, seed: int):
    """Downloads n train + n//5 validation photos of the Open Images V7 class 'Perfume' via FiftyOne."""
    try:
        import fiftyone as fo
        import fiftyone.zoo as foz
    except ImportError:
        sys.exit("--openimages needs FiftyOne: pip install fiftyone")
    for split_name, part, count in (("train", "train", n), ("validation", "val", max(1, n // 5))):
        ds = foz.load_zoo_dataset(
            "open-images-v7", split=split_name, label_types=["detections"], classes=["Perfume"],
            max_samples=count, shuffle=True, seed=seed, only_matching=True,
            dataset_name=f"perfume-oi-{split_name}-{count}",
        )
        tmp = root / f"_oi_{split_name}"
        ds.export(export_dir=str(tmp), dataset_type=fo.types.YOLOv5Dataset, label_field="ground_truth",
                  classes=["Perfume"], split="val")
        rows = [(img, tmp / "labels" / "val" / f"{img.stem}.txt") for img in sorted((tmp / "images" / "val").glob("*"))]
        for img, lbl in rows:
            if not lbl.exists():
                lbl.write_text("")
        put(rows, root, part, prefix="oi_")
        shutil.rmtree(tmp)
        print(f"  Open Images {split_name}: {len(rows)} photos")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Build a YOLO dataset from labeled folders.")
    p.add_argument("raw", nargs="+", help="folders made by label_with_gemini.py")
    p.add_argument("-o", "--out", default="dataset")
    p.add_argument("--val", type=float, default=0.2, help="share of data for validation (default 0.2)")
    p.add_argument("--block", type=int, default=6, help="consecutive frames kept together in one split (default 6)")
    p.add_argument("--openimages", type=int, default=0, help="add N Open Images 'Perfume' photos (needs fiftyone)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    root = Path(a.out)
    if root.exists():
        shutil.rmtree(root)
    items = [pr for r in a.raw for pr in pairs(Path(r))]
    if not items:
        print("No labeled frames found.", file=sys.stderr)
        return 1
    train, val = split(items, a.val, a.block, a.seed)
    put(train, root, "train")
    put(val, root, "val")
    if a.openimages:
        add_openimages(root, a.openimages, a.seed)

    (root / "data.yaml").write_text(f"path: {root.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: perfume\n")
    n_tr = len(list((root / "images" / "train").iterdir()))
    n_va = len(list((root / "images" / "val").iterdir()))
    empty = sum(1 for f in (root / "labels").rglob("*.txt") if not f.read_text().strip())
    print(f"Dataset: {root.resolve()}  train {n_tr}, val {n_va}, frames without a bottle {empty}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
