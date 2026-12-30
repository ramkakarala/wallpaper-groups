"""Accuracy on labelled image files:  python evaluate_images.py images/real/holdout ...

The label is read from the file name: 'Wallpaper_group-p4m-1.jpg' or 'p4m_seed1.jpg'.
"""
import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from wallpaper_classifier import classify, focal_from_exif
from wallpaper_groups import GROUPS


def label(path):
    """Wallpaper group given in the file name, or None (such files are skipped)."""
    # The Wikimedia prefix is optional; the group name ends at the first '-' or '_'.
    m = re.match(r"(?:Wallpaper_group-)?(\w+?)[-_]", path.name)
    return m[1] if m and m[1] in GROUPS else None


def run(job):
    """Classify one file; returns (answer, note about the least certain decision)."""
    path, rectify = job
    cv2.setNumThreads(1)
    try:
        r = classify(cv2.imread(str(path)), focal_from_exif(path), rectify)
        return r.group, f"{r.runner_up} (margin {r.margin:.2f})"
    except ValueError as e:
        return "none", str(e)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--no-rectify", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    for d in a.folders:
        files = [f for f in sorted(d.iterdir()) if f.suffix.lower() in (".jpg", ".jpeg", ".png")
                 and label(f)]
        with ProcessPoolExecutor(a.workers) as ex:
            out = list(ex.map(run, [(f, not a.no_rectify) for f in files]))
        print(f"{d}: {sum(g == label(f) for f, (g, _) in zip(files, out))}/{len(files)} correct")
        for f, (g, note) in zip(files, out):
            if g != label(f):
                print(f"  {f.name}: got {g}; closest call {note}")
