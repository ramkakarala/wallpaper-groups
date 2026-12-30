"""Accuracy on synthetic photographs:  python evaluate.py [--seeds 5] [--tilts 0 25]"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import cv2

from synthetic import make_pattern, photograph
from wallpaper_classifier import classify
from wallpaper_groups import GROUPS


def run(job):
    """Generate one photo, classify it; returns (job, answer, result, seconds)."""
    # One thread per process, because the processes already use the cores.
    cv2.setNumThreads(1)
    name, seed, tilt, color, first = job
    seed += first
    # A tilted camera sees more of the surface, so tilted photos need a larger pattern.
    flat = make_pattern(name, size=3000 if tilt else 1600, seed=seed, color=color)
    img = photograph(flat, tilt, seed)
    t = time.time()
    try:
        r = classify(img)
        return job, r.group, r, time.time() - t
    except ValueError as e:
        return job, f"error: {e}", None, time.time() - t


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--tilts", type=float, nargs="+", default=[0, 25])
    p.add_argument("--colors", nargs="+", default=["random"], choices=["random", "mono"])
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    # Every combination of colouring, tilt, group and seed.
    jobs = [(n, s, t, c, a.first_seed) for c in a.colors for t in a.tilts
            for n in GROUPS for s in range(a.seeds)]
    with ProcessPoolExecutor(a.workers) as ex:
        out = list(ex.map(run, jobs))
    for c in a.colors:
        for t in a.tilts:
            sub = [o for o in out if o[0][2] == t and o[0][3] == c]
            ok = sum(o[1] == o[0][0] for o in sub)
            print(f"color={c} tilt={t:g}: {ok}/{len(sub)} correct, "
                  f"{sum(o[3] for o in sub) / len(sub):.1f} s/image")
    # List the mistakes, with the figures that help to explain them.
    for job, got, r, _ in out:
        if got != job[0]:
            print(f"  {job[0]:5s} seed={job[1] + job[4]} tilt={job[2]:g} -> {got}", end="")
            if r:
                v = r.scores[job[0]]
                print(f"  true group scored {'-' if v is None else round(v, 2)}, "
                      f"margin {r.margin:.2f}, tilt found {r.tilt_deg:.1f}, "
                      f"periodicity {r.periodicity:.2f}", end="")
            print()
