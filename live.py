"""Realtime yazi/tura prediction from a camera.

    python live.py --device 0 --width 640 --height 480 --fps 120

Setup: camera at coin height looking sideways at the flip, coin faces marked
with two different saturated colours, a soft landing surface (cloth/towel).

The call comes from the trained network (flipnet.pt). The physics code takes over
for the first frames, when the camera does not run near 120 fps, when the scale is
unknown (key l), or when PyTorch is not installed; --no-ai uses physics only.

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
from collections import deque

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


class FrameClock:
    """Turns jittery arrival times into the camera's steady frame times."""

    def __init__(self, fps):
        self.gaps = deque([1 / fps], maxlen=120)
        self.period = 1 / fps
        self.raw = self.clean = None

    def __call__(self, t):
        if self.raw is None:
            self.raw = self.clean = t
            return t
        self.gaps.append(max(t - self.raw, 0.0))
        self.raw = t
        mid = max(float(np.median(self.gaps)), 1e-6)
        self.period = max(sum(self.gaps) / sum(max(1, int(g / mid + 0.35)) for g in self.gaps), 1e-6)
        # a late frame counts as "one was lost" only when it is clearly late
        steps = max(1, int((t - self.clean) / self.period + 0.35))
        c = self.clean + steps * self.period
        c += 0.05 * (t - c)
        self.clean = t if abs(t - c) > 3 * self.period else c
        return self.clean


def has_camera_clock(cap):
    """True if the driver stamps the frames itself (V4L2 does); better than our own clock."""
    cam, own = [], []
    for _ in range(12):
        if not cap.read()[0]:
            return False
        cam.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        own.append(time.perf_counter())
    span = own[-1] - own[2]
    return all(b > a for a, b in zip(cam, cam[1:])) and 0.7 * span < cam[-1] - cam[2] < 1.4 * span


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
    ap.add_argument("--no-ai", action="store_true", help="physics only, no neural network")
    a = ap.parse_args()

    net, fps_range, ai_note = None, (0, 0), "AI off"
    if not a.no_ai:
        try:
            from flipnet import FPS_RANGE as fps_range, LiveNet
            net = LiveNet()
        except (ImportError, OSError) as e:
            ai_note = "AI off: no PyTorch or flipnet.pt"
            print(f"{ai_note} ({e}); using physics only")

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
    n_ai = n_ai_ok = n_ph_ok = 0                 # flips where both methods answered
    p_ai = p_ai_apex = None   # network output for the flight in progress
    use_ai = False
    cam_clock = has_camera_clock(cap)
    clock = FrameClock(a.fps)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = clock(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 if cam_clock else time.perf_counter())
        period = clock.period
        fps_meas = 1 / period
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
                        current = apex = p_ai = p_ai_apex = None
                        use_ai = bool(net and cfg["px_per_m"]
                                      and fps_range[0] <= fps_meas <= fps_range[1])
                        if use_ai:
                            net.start(land_y, cfg["px_per_m"], period)
                        for ts, o in recent[1:]:
                            pred.add(ts, o)
                            if use_ai:
                                net.add(ts, o)
                        lost_since = None
            else:
                recent = []
        else:                                         # in flight
            if obs is not None:
                lost_since = None
                pred.add(t, obs)
                if use_ai:
                    p_ai = net.add(t, obs)
                current = pred.predict() or current
                tr = pred.trajectory()
                if apex is None and current is not None and tr is not None:
                    t0, (_, v, hh), _ = tr
                    if v + 2 * hh * (t - t0) > 0:     # moving down: passed the top
                        apex = (current, t)
                        p_ai_apex = p_ai
            elif lost_since is None:
                lost_since = t
            landed = obs is not None and land_y and obs.cy >= land_y - 3 and len(pred) > 6
            timeout = (lost_since is not None and t - lost_since > 0.15) or \
                      (current is not None and t > current.t_land + 0.05)
            if landed or timeout:
                if current is not None:
                    final = {"p_raw": current.p_raw, "p_ai": p_ai, "p_ai_apex": p_ai_apex, "rev_s": current.rev_s, "n": current.n,
                             "p_raw_apex": apex[0].p_raw if apex else None,
                             "lead_ms": 1000 * (current.t_land - apex[1]) if apex else None}
                pred, recent = None, []

        if pred is not None:
            p_phys, p_net = current.p_raw if current else None, p_ai
        else:
            p_phys, p_net = (final["p_raw"], final["p_ai"]) if final else (None, None)
        p_show = p_phys if p_net is None else p_net
        if p_show is not None and polarity < 0:
            p_show = 1 - p_show
        lines = [f"{fps_meas:5.0f} fps   polarity {polarity:+d} ({cfg['polarity_score']:+d})"
                 f"   score {n_ok}/{n_all}"]
        if net is None:
            lines.append(ai_note)
        elif not cfg["px_per_m"]:
            lines.append("AI waiting for the scale (key l), physics only")
        elif not fps_range[0] <= fps_meas <= fps_range[1]:
            lines.append(f"AI needs {fps_range[0]}-{fps_range[1]} fps, physics only")
        else:
            lines.append(f"AI on   AI {n_ai_ok}/{n_ai}   physics {n_ph_ok}/{n_ai}")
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
            phys = 1 if final["p_raw"] >= 0.5 else -1
            raw = phys if final["p_ai"] is None else (1 if final["p_ai"] >= 0.5 else -1)
            n_all += 1
            if final["p_ai"] is not None:
                n_ai += 1
                n_ai_ok += raw * polarity == truth
                n_ph_ok += phys * polarity == truth
            n_ok += raw * polarity == truth
            cfg["polarity_score"] += raw * truth      # learns the spin direction
            save_config(a.config, cfg)
            new = not os.path.exists(a.log)
            with open(a.log, "a", newline="") as fh:
                wr = csv.writer(fh)
                if new:
                    wr.writerow(["time", "truth", "p_raw", "p_raw_apex", "lead_ms", "rev_s",
                                 "frames", "polarity_used", "fps", "p_ai", "p_ai_apex"])
                wr.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), "H" if truth > 0 else "T",
                             f"{final['p_raw']:.3f}",
                             "" if final["p_raw_apex"] is None else f"{final['p_raw_apex']:.3f}",
                             "" if final["lead_ms"] is None else f"{final['lead_ms']:.0f}",
                             f"{final['rev_s']:.2f}", final["n"], polarity, f"{fps_meas:.0f}",
                             "" if final["p_ai"] is None else f"{final['p_ai']:.3f}",
                             "" if final["p_ai_apex"] is None else f"{final['p_ai_apex']:.3f}"])
            final = None

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
