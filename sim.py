"""Synthetic coin flips: rigid-body physics rendered as camera frames.

Used to test the tracker/predictor without hardware and to answer
"how many fps does the camera need?" before buying or mounting anything.

    python sim.py --demo demo.mp4 --fps 240 --rev 20 --flips 5
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import cv2
import numpy as np

from flipcore import G, CoinTracker, FlipPredictor, draw_overlay

W, H = 640, 480
PX_PER_M = 700.0
LAND_ROW = 450
COIN_D = 0.026       # m (1 TL is 26.15 mm)
COIN_THICK = 0.002   # m
HEADS_BGR = (60, 200, 60)
TAILS_BGR = (200, 60, 200)
RIM_BGR = (150, 150, 150)


def make_background(rng) -> np.ndarray:
    """Dull, cluttered backdrop with a table edge; nothing saturated."""
    base = rng.normal(110, 25, (H // 8, W // 8)).astype(np.float32)
    base = cv2.resize(base, (W, H), interpolation=cv2.INTER_CUBIC)
    base += np.linspace(-20, 20, W, dtype=np.float32)[None, :]
    bg = cv2.merge([base * 0.97, base, base * 1.03])
    bg[LAND_ROW + 9:] *= 0.6
    return np.clip(bg, 0, 255).astype(np.uint8)


@dataclass
class Flip:
    fps: float
    exposure: float
    omega: float        # rad/s
    v_up: float         # m/s
    h0: float           # release height above the landing surface, m
    x0: float           # px
    vx: float           # m/s
    alpha: float        # tilt of the spin axis in the image plane, rad
    beta: float         # yaw of the spin axis towards the camera, rad
    cone: float         # angle between spin axis and coin normal (pi/2 = clean flip)
    sense: int          # +1: heads tips towards the camera first
    t_off: float        # sub-frame offset of the first frame, s
    clock0: float       # arbitrary camera clock offset, s
    edge_zone: float    # |n_y| below this at landing -> the bounce decides (random)
    edge_coin: float    # uniform(0,1) draw used in that case

    @property
    def t_land(self) -> float:
        return (self.v_up + math.sqrt(self.v_up ** 2 + 2 * G * self.h0)) / G

    def _basis(self):
        m = np.array([math.cos(self.alpha) * math.cos(self.beta), math.sin(self.alpha),
                      math.cos(self.alpha) * math.sin(self.beta)])
        m /= np.linalg.norm(m)
        up = np.array([0.0, 1.0, 0.0])
        e1 = up - (up @ m) * m
        e1 /= np.linalg.norm(e1)
        return m, e1, self.sense * np.cross(m, e1)

    def normal(self, t: float) -> np.ndarray:
        """Heads-face normal in world axes (x right, y up, z towards the camera)."""
        m, e1, e2 = self._basis()
        a = self.omega * t
        return math.cos(self.cone) * m + math.sin(self.cone) * (e1 * math.cos(a) + e2 * math.sin(a))

    def centre(self, t: float):
        y_m = self.h0 + self.v_up * t - 0.5 * G * t * t
        return self.x0 + self.vx * t * PX_PER_M, LAND_ROW - y_m * PX_PER_M

    @property
    def heads_up(self) -> bool:
        ny = self.normal(self.t_land)[1]
        if abs(ny) < self.edge_zone:
            return self.edge_coin < 0.5
        return ny > 0


def sample_flip(rng, fps, rev_s, exposure=0.001, sense=1, edge_zone=0.12) -> Flip:
    return Flip(fps=fps, exposure=exposure,
                omega=2 * math.pi * rev_s * rng.uniform(0.85, 1.15),
                v_up=rng.uniform(2.0, 2.8), h0=rng.uniform(0.10, 0.20),
                x0=rng.uniform(260, 380), vx=rng.uniform(-0.15, 0.15),
                alpha=math.radians(rng.normal(0, 8)), beta=math.radians(rng.normal(0, 12)),
                cone=math.radians(90 + rng.normal(0, 6)), sense=sense,
                t_off=rng.uniform(0, 1 / fps), clock0=rng.uniform(0, 100),
                edge_zone=edge_zone, edge_coin=rng.uniform())


def _draw_coin(img, cx, cy, n):
    r = 0.5 * COIN_D * PX_PER_M
    nz = float(n[2])
    ang = math.degrees(math.atan2(-n[1], n[0])) + 90.0     # major-axis direction
    sh = 4
    c = (int(round(cx * 16)), int(round(cy * 16)))
    minor_face = r * abs(nz)
    minor_rim = minor_face + 0.5 * COIN_THICK * PX_PER_M * math.sqrt(max(0.0, 1 - nz * nz))
    cv2.ellipse(img, c, (int(r * 16), max(1, int(minor_rim * 16))), ang, 0, 360,
                RIM_BGR, -1, cv2.LINE_AA, sh)
    if minor_face >= 0.3:
        cv2.ellipse(img, c, (int(r * 16), int(minor_face * 16)), ang, 0, 360,
                    HEADS_BGR if nz > 0 else TAILS_BGR, -1, cv2.LINE_AA, sh)


def render(flip: Flip, t: float, bg, rng, noise=4.0, sub=4) -> np.ndarray:
    """One frame whose exposure is centred on time t (motion blur included)."""
    frame = bg.copy()
    cx, cy = flip.centre(t)
    half = 40
    x0 = int(np.clip(cx - half, 0, W - 2 * half))
    y0 = int(np.clip(cy - half, 0, H - 2 * half))
    roi = bg[y0:y0 + 2 * half, x0:x0 + 2 * half]
    acc = np.zeros(roi.shape, np.float32)
    for k in range(sub):
        tk = t + ((k + 0.5) / sub - 0.5) * flip.exposure
        layer = roi.copy()
        px, py = flip.centre(tk)
        _draw_coin(layer, px - x0, py - y0, flip.normal(tk))
        acc += layer
    frame[y0:y0 + 2 * half, x0:x0 + 2 * half] = (acc / sub).astype(np.uint8)
    if noise > 0:
        nz = np.empty(frame.shape, np.int16)
        cv2.randn(nz, 0, noise)
        frame = cv2.add(frame.astype(np.int16), nz)
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return frame


def frames(flip: Flip, bg, rng, noise=4.0):
    """Yields (camera timestamp, frame) from release until just before landing."""
    k = 0
    while True:
        t = flip.t_off + k / flip.fps
        if t >= flip.t_land:
            return
        yield flip.clock0 + t, render(flip, t, bg, rng, noise)
        k += 1


def h_prior() -> float:
    return 0.5 * G * PX_PER_M


def demo(path, fps, rev_s, flips, seed):
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    bg = make_background(rng)
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    tracker = CoinTracker()
    hits = 0
    for i in range(flips):
        flip = sample_flip(rng, fps, rev_s)
        pred = FlipPredictor(LAND_ROW, h_prior())
        last = None
        frame = bg
        for t, frame in frames(flip, bg, rng):
            obs = tracker(frame)
            if obs is not None:
                pred.add(t, obs)
                last = pred.predict() or last
            left = flip.clock0 + flip.t_land - t
            draw_overlay(frame, last.p_heads() if last else None, obs, LAND_ROW,
                         [f"flip {i + 1}/{flips}  {fps:.0f} fps  spin {flip.omega / 2 / math.pi:.1f} rev/s",
                          f"landing in {1000 * left:4.0f} ms"])
            out.write(frame)
        guess = last is not None and last.p_heads() >= 0.5
        ok = last is not None and guess == flip.heads_up
        hits += ok
        end = frame.copy()
        text = f"result: {'TURA' if flip.heads_up else 'YAZI'}  -> {'CORRECT' if ok else 'WRONG'}"
        cv2.putText(end, text, (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (60, 255, 60) if ok else (60, 60, 255), 2, cv2.LINE_AA)
        for _ in range(30):
            out.write(end)
    out.release()
    print(f"{path}: {hits}/{flips} correct")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", default="demo.mp4", help="output video")
    ap.add_argument("--fps", type=float, default=240)
    ap.add_argument("--rev", type=float, default=20, help="mean spin, rev/s")
    ap.add_argument("--flips", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    demo(a.demo, a.fps, a.rev, a.flips, a.seed)
