"""Realtime yazi/tura prediction from a camera.

    python live.py --device 0 --width 640 --height 480 --fps 120

Setup: camera at coin height looking sideways at the flip, coin faces marked
with two different saturated colours, a soft landing surface (cloth/towel).

Keys
  1 / 2   hold the HEADS / TAILS colour inside the centre box, press to learn it
  l       coin resting on the landing surface -> store the landing row and scale
  h / t   after a flip: what actually came up (TURA / YAZI); logged to flips.csv
  r       reset the learned spin direction
  q       quit
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time

import cv2
import numpy as np

from flipcore import G, HEADS_HSV, TAILS_HSV, CoinTracker, FlipPredictor, draw_overlay

COIN_D = 0.026  # m, change with --coin-mm


def load_config(path):
    cfg = {"heads": HEADS_HSV, "tails": TAILS_HSV, "land_y": None, "px_per_m": None,
           "polarity_score": 0}
    if os.path.exists(path):
        with open(path) as fh:
            cfg.update(json.load(fh))
    return cfg


def save_config(path, cfg):
    with open(path, "w") as fh:
        json.dump(cfg, fh, indent=2)


def learn_colour(frame):
    """HSV range around the median colour of the centre box."""
    h, w = frame.shape[:2]
    box = cv2.cvtColor(frame[h // 2 - 15:h // 2 + 15, w // 2 - 15:w // 2 + 15], cv2.COLOR_BGR2HSV)
    hue, sat, val = (int(np.median(box[..., i])) for i in range(3))
    lo = (max(0, hue - 12), max(40, sat - 80), max(40, val - 90))
    hi = (min(179, hue + 12), 255, 255)
    return [list(lo), list(hi)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="0", help="camera index or path")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=float, default=120)
    ap.add_argument("--exposure", type=float, default=None,
                    help="manual exposure in the driver's units (short = less blur)")
    ap.add_argument("--coin-mm", type=float, default=26.0)
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--log", default="flips.csv")
    a = ap.parse_args()

    cfg = load_config(a.config)
    dev = int(a.device) if a.device.isdigit() else a.device
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    cap.set(cv2.CAP_PROP_FPS, a.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if a.exposure is not None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)       # 1 = manual on V4L2
        cap.set(cv2.CAP_PROP_EXPOSURE, a.exposure)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {a.device}")

    def make_tracker():
        return CoinTracker(tuple(map(tuple, cfg["heads"])), tuple(map(tuple, cfg["tails"])))

    tracker = make_tracker()
    recent: list[tuple[float, object]] = []      # last detections while idle
    pred: FlipPredictor | None = None
    current = None            # latest Prediction of the flight in progress
    apex = None               # prediction frozen at the top of the flight
    final = None              # last finished flip: dict waiting for its h/t label
    lost_since = None
    last_xy = None
    n_ok = n_all = 0
    fps_meas, t_prev = 0.0, time.perf_counter()

    while True:
        ok, frame = cap.read()
        t = time.perf_counter()
        if not ok:
            break
        fps_meas = 0.9 * fps_meas + 0.1 / max(t - t_prev, 1e-6)
        t_prev = t
        obs = tracker(frame, near=last_xy if pred is not None else None)
        if obs is not None:
            last_xy = (obs.cx, obs.cy)
        land_y = cfg["land_y"]
        polarity = 1 if cfg["polarity_score"] >= 0 else -1
        h_prior = 0.5 * G * cfg["px_per_m"] if cfg["px_per_m"] else None

        if pred is None:                              # idle: wait for a launch
            if obs is not None:
                recent.append((t, obs))
                recent = recent[-4:]
                if land_y and len(recent) == 4:
                    dt = recent[-1][0] - recent[0][0]
                    rise = recent[0][1].cy - recent[-1][1].cy
                    steps = [recent[i][1].cy - recent[i + 1][1].cy for i in range(3)]
                    if dt > 0 and rise / dt > frame.shape[0] and min(steps) > 0:
                        pred = FlipPredictor(land_y, h_prior)
                        for ts, o in recent[1:]:
                            pred.add(ts, o)
                        current = apex = None
                        lost_since = None
            else:
                recent = []
        else:                                         # in flight
            if obs is not None:
                lost_since = None
                pred.add(t, obs)
                current = pred.predict() or current
                tr = pred.trajectory()
                if apex is None and current is not None and tr is not None:
                    t0, (_, v, hh), _ = tr
                    if v + 2 * hh * (t - t0) > 0:     # moving down: passed the top
                        apex = (current, t)
            elif lost_since is None:
                lost_since = t
            landed = obs is not None and land_y and obs.cy >= land_y - 3 and len(pred) > 6
            timeout = (lost_since is not None and t - lost_since > 0.15) or \
                      (current is not None and t > current.t_land + 0.05)
            if landed or timeout:
                if current is not None:
                    final = {"p_raw": current.p_raw, "rev_s": current.rev_s, "n": current.n,
                             "p_raw_apex": apex[0].p_raw if apex else None,
                             "lead_ms": 1000 * (current.t_land - apex[1]) if apex else None}
                pred, recent = None, []

        shown = current if pred is not None else None
        p_show = shown.p_heads(polarity) if shown else (
            (final["p_raw"] if polarity > 0 else 1 - final["p_raw"]) if final else None)
        lines = [f"{fps_meas:5.0f} fps   polarity {polarity:+d} ({cfg['polarity_score']:+d})"
                 f"   score {n_ok}/{n_all}"]
        if final and pred is None:
            lines.append(f"spin {final['rev_s']:.1f} rev/s, {final['n']} frames  ->  h = TURA, t = YAZI")
        if not land_y:
            lines.append("put the coin on the landing surface and press l")
        hh_, ww_ = frame.shape[:2]
        cv2.rectangle(frame, (ww_ // 2 - 15, hh_ // 2 - 15), (ww_ // 2 + 15, hh_ // 2 + 15),
                      (255, 255, 255), 1)
        draw_overlay(frame, p_show, obs, land_y, lines)
        cv2.imshow("yazi_tura", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key in (ord("1"), ord("2")):
            cfg["heads" if key == ord("1") else "tails"] = learn_colour(frame)
            tracker = make_tracker()
            save_config(a.config, cfg)
        elif key == ord("l") and obs is not None:
            cfg["land_y"] = obs.cy
            # a face-on coin covers pi/4 * D^2 pixels -> scale from its area
            d_px = math.sqrt(4 * obs.area / math.pi)
            if d_px > 6:
                cfg["px_per_m"] = d_px / (a.coin_mm / 1000)
            save_config(a.config, cfg)
        elif key == ord("r"):
            cfg["polarity_score"] = 0
            save_config(a.config, cfg)
        elif key in (ord("h"), ord("t")) and final is not None:
            truth = 1 if key == ord("h") else -1
            raw = 1 if final["p_raw"] >= 0.5 else -1
            n_all += 1
            n_ok += raw * polarity == truth
            cfg["polarity_score"] += raw * truth      # learns the spin direction
            save_config(a.config, cfg)
            new = not os.path.exists(a.log)
            with open(a.log, "a", newline="") as fh:
                wr = csv.writer(fh)
                if new:
                    wr.writerow(["time", "truth", "p_raw", "p_raw_apex", "lead_ms", "rev_s",
                                 "frames", "polarity_used", "fps"])
                wr.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), "H" if truth > 0 else "T",
                             f"{final['p_raw']:.3f}",
                             "" if final["p_raw_apex"] is None else f"{final['p_raw_apex']:.3f}",
                             "" if final["lead_ms"] is None else f"{final['lead_ms']:.0f}",
                             f"{final['rev_s']:.2f}", final["n"], polarity, f"{fps_meas:.0f}"])
            final = None

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
