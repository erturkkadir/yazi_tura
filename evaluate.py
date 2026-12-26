"""Accuracy of the predictor on simulated flips, by camera fps and coin spin.

For every flip the prediction is made four times, using only the frames from
the first 25 / 50 / 75 / 100 % of the flight. Chance level is 50 %.

    python evaluate.py --flips 150
"""
from __future__ import annotations

import argparse
import csv
from multiprocessing import Pool

import cv2
import numpy as np

import sim
from flipcore import CoinTracker, FlipPredictor

CUTS = (0.25, 0.5, 0.75, 1.0)


def run_config(args):
    fps, rev, flips, seed, sense = args
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    cv2.setNumThreads(1)
    bg = sim.make_background(rng)
    tracker = CoinTracker()
    rows = []
    for _ in range(flips):
        flip = sim.sample_flip(rng, fps, rev, sense=sense)
        samples = [(t, tracker(f)) for t, f in sim.frames(flip, bg, rng)]
        samples = [(t, o) for t, o in samples if o is not None]
        for cut in CUTS:
            p = None
            if samples:
                t_end = flip.clock0 + cut * flip.t_land
                pred = FlipPredictor(sim.LAND_ROW, sim.h_prior())
                for t, o in samples:
                    if t <= t_end:
                        pred.add(t, o)
                r = pred.predict()
                p = r.p_heads(sense) if r else None
            rows.append((fps, rev, cut, p, flip.heads_up))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flips", type=int, default=150, help="flips per fps/spin combination")
    ap.add_argument("--fps", type=float, nargs="+", default=[30, 60, 120, 240])
    ap.add_argument("--rev", type=float, nargs="+", default=[8, 15, 25, 38])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--csv", default="eval_results.csv")
    a = ap.parse_args()

    jobs = [(f, r, a.flips, a.seed + 1000 * i, 1)
            for i, (f, r) in enumerate((f, r) for f in a.fps for r in a.rev)]
    with Pool() as pool:
        rows = [row for part in pool.map(run_config, jobs) for row in part]

    with open(a.csv, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["fps", "rev_s", "cut", "p_heads", "heads_up"])
        wr.writerows(rows)

    print(f"accuracy %, {a.flips} flips per cell (no prediction counts as a 50/50 guess)\n")
    print(f"{'fps':>5} {'rev/s':>6} " + " ".join(f"{int(100 * c):>4}%" for c in CUTS) + "   no-pred@100%")
    for f in a.fps:
        for r in a.rev:
            cells, miss = [], 0.0
            for c in CUTS:
                sel = [(p, hu) for ff, rr, cc, p, hu in rows if (ff, rr, cc) == (f, r, c)]
                score = sum(0.5 if p is None else float((p >= 0.5) == hu) for p, hu in sel)
                cells.append(100 * score / len(sel))
                if c == 1.0:
                    miss = 100 * sum(p is None for p, _ in sel) / len(sel)
            print(f"{f:>5.0f} {r:>6.0f} " + " ".join(f"{v:>5.0f}" for v in cells) + f"   {miss:>5.0f}%")

    print("\ncalibration (all predictions): stated confidence -> how often right")
    conf = [(max(p, 1 - p), (p >= 0.5) == hu) for *_, p, hu in rows if p is not None]
    for lo, hi in ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)):
        sel = [ok for c, ok in conf if lo <= c < hi]
        if sel:
            print(f"  {int(100 * lo)}-{min(100, int(100 * hi))}%: {100 * sum(sel) / len(sel):5.1f}% right  (n={len(sel)})")


if __name__ == "__main__":
    main()
