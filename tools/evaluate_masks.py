"""Evaluate binary PV masks (paper Eqs. 19-25) using global pixel counts.

Match PNG predictions to PNG/TIFF labels by relative path without extension.
Use 0/1 or 0/255 (255 means foreground). No ignored pixels are supported.
Use 3x3 square erosion for one-pixel inner boundaries, with background
outside each tile. Dilate by a Euclidean disk of radius r, clipped to the
image. Scores are percentages. Undefined ratios are JSON null. A score of
zero is used for F1 if only one mask set contains positives or no hits occur.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


RADII = {"pv01": 3, "hrpvs": 2, "pv03": 1}
FORMATS = {".png": "PNG", ".tif": "TIFF", ".tiff": "TIFF"}


def read_mask(path):
    # Read palette indices directly, without converting them to RGB colors.
    with Image.open(path) as image:
        if image.format != FORMATS[path.suffix.lower()] or image.n_frames != 1:
            raise ValueError(f"{path}: expected one PNG or TIFF image matching the extension")
        mask = np.asarray(image)
    if mask.ndim != 2:
        raise ValueError(f"{path}: expected a single-channel or indexed mask")
    if not (np.all((mask == 0) | (mask == 1)) or np.all((mask == 0) | (mask == 255))):
        raise ValueError(f"{path}: expected 0/1 or 0/255 labels")
    return (mask != 0).astype(np.uint8)


def paired_paths(pred, gt, subset):
    def listing(root, suffixes):
        if not root.is_dir():
            raise NotADirectoryError(root)
        files = {}
        for path in root.rglob("*"):
            if path.suffix.lower() in suffixes and path.is_file():
                key = path.relative_to(root).with_suffix("").as_posix()
                if key in files:
                    raise ValueError(f"Ambiguous masks: {files[key]} and {path}")
                files[key] = path
        return files

    predictions, labels = listing(pred, {".png"}), listing(gt, FORMATS)
    if subset is None:
        names = predictions.keys() | labels.keys()
    else:
        rows = subset.read_text(encoding="utf-8-sig").splitlines()
        entries = [Path(line.strip()) for line in rows if line.strip()]
        names = {p.with_suffix("").as_posix() if p.suffix.lower() in FORMATS
                 else p.as_posix() for p in entries}
        if len(names) != len(entries):
            raise ValueError(f"{subset}: duplicate filenames")
    if not names:
        raise ValueError("No masks found for evaluation")
    for root, files in ((pred, predictions), (gt, labels)):
        missing = names - files.keys()
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} masks in {root}, e.g. {min(missing)}")
    return [(predictions[name], labels[name]) for name in sorted(names)]


def boundaries(mask, disk):
    interior = cv2.erode(mask, np.ones((3, 3), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0)
    edge = mask - interior
    return edge, cv2.dilate(edge, disk)


def percent(num, den):
    return 100 * num / den if den else None


def evaluate(pred, gt, dataset, subset=None):
    pairs = paired_paths(pred, gt, subset)
    r = RADII[dataset]
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    disk = (x * x + y * y <= r * r).astype(np.uint8)
    count = np.count_nonzero
    total = Counter()
    for pred_path, label_path in pairs:
        p, g = read_mask(pred_path), read_mask(label_path)
        if p.shape != g.shape:
            raise ValueError(f"{pred_path}: prediction {p.shape} != label {g.shape}")
        bp, dp = boundaries(p, disk)
        bg, dg = boundaries(g, disk)
        total.update(p=count(p), g=count(g), tp=count(p & g),
                     bp=count(bp), bg=count(bg), p_hit=count(bp & dg),
                     g_hit=count(bg & dp), intersection=count(dp & dg),
                     union=count(dp | dg))

    p, g, tp = total["p"], total["g"], total["tp"]
    bp, bg = total["bp"], total["bg"]
    ph, gh = total["p_hit"], total["g_hit"]
    bf1 = percent(2 * ph * gh, ph * bg + gh * bp)
    if bf1 is None and bp + bg:
        bf1 = 0.0
    return {
        "dataset": dataset,
        "images": len(pairs),
        "radius_px": r,
        "scores_percent": {
            "IoU": percent(tp, p + g - tp),
            "Precision": percent(tp, p),
            "Recall": percent(tp, g),
            "F1": percent(2 * tp, p + g),
            "Boundary_F1": bf1,
            "Boundary_IoU": percent(total["intersection"], total["union"]),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", type=Path, required=True, help="Prediction directory")
    parser.add_argument("--gt", type=Path, required=True, help="Label directory")
    parser.add_argument("--dataset", choices=RADII, required=True)
    parser.add_argument("--subset", type=Path,
                        help="UTF-8 file, one relative path per line, with or without extension")
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(**vars(args)), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
