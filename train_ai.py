"""Trains a small neural network to call the flip, and compares it with the physics code.

The network (a causal GRU) reads the tracker output frame by frame and gives a
TURA probability after every frame, so it can run live. From the frames it learns
to estimate the coin's angle, its spin and the time left; the output layer turns
those into cos(angle + spin * time left), i.e. which face ends up on top.

    python train_ai.py --flips 100000 --minutes 4
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool

import cv2
import numpy as np
import torch
from torch import nn

import sim
from flipcore import CoinTracker, FlipPredictor

FPS = 120
REV = (8, 38)        # mean spin range, rev/s
MAXLEN = 96
CUTS = (0.25, 0.5, 0.75, 1.0)
SWAP = [0, 1, 2, 3, 5, 4, 6]                           # exchanges the two faces
SIGN = np.array([1, 1, 1, 1, 1, 1, -1], np.float32)
FACE_AREA = np.pi / 4 * (sim.COIN_D * sim.PX_PER_M) ** 2


def features(samples):
    """(t, cx, cy, area_h, area_t) rows -> network input, one row per frame."""
    a = np.asarray(samples, np.float32)
    t = a[:, 0] - a[0, 0]
    dt = np.diff(t, prepend=t[:1])
    y = (sim.LAND_ROW - a[:, 2]) / sim.PX_PER_M          # metres above landing
    dy = np.diff(y, prepend=y[:1])
    h, tl = a[:, 3] / FACE_AREA, a[:, 4] / FACE_AREA
    return np.stack([t * 2, dt * 100, y * 2, dy * 20, h, tl, h - tl], 1).astype(np.float32)


def fast_flip(rng, bg, tracker):
    """Like sim.frames + tracker, but renders only the window around the coin."""
    flip = sim.sample_flip(rng, FPS, rng.uniform(*REV))
    rows, k, half = [], 0, 20
    m, e1, e2 = flip._basis()                            # once per flip: much faster
    cc, sc = np.cos(flip.cone), np.sin(flip.cone)
    while (t := flip.t_off + k / FPS) < flip.t_land:
        k += 1
        cx, cy = flip.centre(t)
        x0 = int(np.clip(cx - half, 0, sim.W - 2 * half))
        y0 = int(np.clip(cy - half, 0, sim.H - 2 * half))
        roi = bg[y0:y0 + 2 * half, x0:x0 + 2 * half]
        acc = np.zeros(roi.shape, np.float32)
        for j in range(4):
            tj = t + ((j + 0.5) / 4 - 0.5) * flip.exposure
            layer = roi.copy()
            px, py = flip.centre(tj)
            sim._draw_coin(layer, px - x0, py - y0, cc * m + sc * (
                e1 * np.cos(flip.omega * tj) + e2 * np.sin(flip.omega * tj)))
            acc += layer
        img = np.clip(acc / 4 + rng.normal(0, 4, roi.shape), 0, 255).astype(np.uint8)
        o = tracker(img)
        if o is not None:
            rows.append((t, o.cx + x0, o.cy + y0, o.area_h, o.area_t))
    return rows, flip


def make_chunk(args):
    seed, n = args
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    bg, tracker = sim.make_background(rng), CoinTracker()
    X = np.zeros((n, MAXLEN, 7), np.float32)
    L, Y = np.zeros(n, np.int64), np.zeros((n, 4), np.float32)
    for i in range(n):
        rows, flip = fast_flip(rng, bg, tracker)
        f = features(rows[:MAXLEN])
        X[i, :len(f)], L[i] = f, len(f)
        Y[i] = flip.heads_up, flip.omega, flip.t_land, flip.t_land - rows[0][0]
    return X, L, Y


def test_chunk(args):
    """Full camera frames, same flips for both methods."""
    seed, n = args
    cv2.setNumThreads(1)
    cv2.setRNGSeed(seed)
    rng = np.random.default_rng(seed)
    bg, tracker = sim.make_background(rng), CoinTracker()
    out = []
    for _ in range(n):
        flip = sim.sample_flip(rng, FPS, rng.uniform(*REV))
        seen = [(t, tracker(f)) for t, f in sim.frames(flip, bg, rng)]
        seen = [(t, o) for t, o in seen if o is not None]
        rows = [(t - flip.clock0, o.cx, o.cy, o.area_h, o.area_t) for t, o in seen][:MAXLEN]
        counts, phys = [], []
        for cut in CUTS:
            pred = FlipPredictor(sim.LAND_ROW, sim.h_prior())
            for t, o in seen:
                if t - flip.clock0 <= cut * flip.t_land:
                    pred.add(t, o)
            r = pred.predict()
            counts.append(min(len(pred), MAXLEN))
            phys.append(np.nan if r is None else r.p_heads())
        f, up = features(rows), flip.heads_up
        if rng.uniform() < 0.5:                          # same flip started tails up
            f, up, phys = f[:, SWAP] * SIGN, not up, [1 - v for v in phys]
        out.append((f, counts, phys, up))
    return out


class FlipNet(nn.Module):
    def __init__(self, hidden=256, layers=3):
        super().__init__()
        self.inp = nn.Linear(7, hidden)
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True)
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 5))

    def parts(self, x, state=None):
        h, state = self.gru(torch.tanh(self.inp(x)), state)
        a, b, w, t, k = self.out(h).unbind(-1)
        phase = torch.atan2(b, a + 1e-6)
        return phase, 150 + 60 * w, 0.25 + 0.15 * t, nn.functional.softplus(k), (a, b), state

    def forward(self, x, state=None):
        phase, spin, left, k, _, state = self.parts(x, state)
        return k * torch.cos(phase + spin * left), state


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flips", type=int, default=100000)
    ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--minutes", type=float, default=4)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--cache", help="training data .npz: reused if it exists, else written")
    ap.add_argument("--out", default="flipnet.pt")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    t0 = time.time()
    chunk = 250
    with Pool(a.workers) as pool:                       # test seeds never overlap training
        test_job = pool.map_async(test_chunk, [(10**6 + i, 25) for i in range(a.test // 25)], 1)
        if a.cache and os.path.exists(a.cache):
            with np.load(a.cache) as z:
                parts = [tuple(z[k] for k in z.files)]
        else:
            parts = pool.map(make_chunk, [(i, chunk) for i in range(a.flips // chunk)], 1)
        test = [r for p in test_job.get() for r in p]
    if a.cache and not os.path.exists(a.cache):
        np.savez(a.cache, *(np.concatenate(v) for v in zip(*parts)))
    X, L, Y = (torch.from_numpy(np.concatenate(v)).to(dev) for v in zip(*parts))
    print(f"{len(X)} training flips, {len(test)} test flips, {time.time() - t0:.0f} s", flush=True)

    net = FlipNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    steps_idx = torch.arange(MAXLEN, device=dev)
    n_val = 2000
    sign = torch.from_numpy(SIGN).to(dev)
    t0, step, budget, best = time.time(), 0, a.minutes * 60, 9.9
    while (frac := (time.time() - t0) / budget) < 1:
        for g in opt.param_groups:
            g["lr"] = 1e-3 * min(1, step / 300 + 0.01) * (0.5 + 0.5 * np.cos(np.pi * frac))
        i = torch.randint(n_val, len(X), (512,), device=dev)
        # the camera often catches the coin late: drop the first 0..12 frames
        drop = (torch.randint(-6, 13, (len(i), 1), device=dev)).clamp(min=0)
        n = L[i, None] - drop
        x = X[i].gather(1, (steps_idx + drop).clamp(max=MAXLEN - 1)[..., None].expand(-1, -1, 7)).clone()
        (up, w, t_land, left0) = Y[i].T[:, :, None]
        left0 = left0 - x[:, :1, 0] / 2
        x[..., 0] -= x[:, :1, 0].clone()
        x[:, 0, 1] = x[:, 0, 3] = 0
        mask = (steps_idx >= 8) & (steps_idx < n)
        swap = torch.rand(len(i), 1, device=dev) < 0.5       # tails-up start: other faces
        x = torch.where(swap[..., None], x[..., SWAP] * sign, x)
        up = torch.where(swap, 1 - up, up)
        left = left0 - x[..., 0] / 2
        phase = w * (t_land - left) + torch.pi * swap
        ph, w_, left_, k, (ca, cb), _ = net.parts(x)
        sl1 = nn.functional.smooth_l1_loss                   # all errors in radians at landing
        logit = k * torch.cos(ph + w_ * left_)
        loss = (nn.functional.binary_cross_entropy_with_logits(logit[mask], up.expand(-1, MAXLEN)[mask])
                + sl1(ca[mask], torch.cos(phase)[mask]) + sl1(cb[mask], torch.sin(phase)[mask])
                + 0.3 * sl1(((w_ - w) * left)[mask], torch.zeros_like(left[mask]))
                + 0.3 * sl1(((left_ - left) * w)[mask], torch.zeros_like(left[mask])))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 500 == 0:
            with torch.no_grad():
                lg, _ = net(X[:n_val])
                half = (L[:n_val] // 2).clamp(min=8)
                p = lg.gather(1, half[:, None])[:, 0]
                last = lg.gather(1, L[:n_val, None] - 1)[:, 0]
                y = Y[:n_val, 0] > 0.5
                print(f"step {step:6d}  {time.time() - t0:4.0f} s  loss {loss.item():.3f}  "
                      f"val 50%: {((p > 0) == y).float().mean():.3f}  100%: {((last > 0) == y).float().mean():.3f}",
                      flush=True)
    torch.save(net.state_dict(), a.out)

    net.eval()
    ok_ai, ok_ph = np.zeros(len(CUTS)), np.zeros(len(CUTS))
    with torch.no_grad():
        for f, counts, phys, up in test:
            lg = net(torch.from_numpy(f)[None].to(dev))[0][0].cpu().numpy()
            for c, (n, ph) in enumerate(zip(counts, phys)):
                ok_ai[c] += 0.5 if n < 1 else float((lg[n - 1] > 0) == up)
                ok_ph[c] += 0.5 if np.isnan(ph) else float((ph >= 0.5) == up)
        net.cpu()
        torch.set_num_threads(1)
        st, x1 = None, torch.zeros(1, 1, 7)
        t1 = time.perf_counter()
        for _ in range(200):
            _, st = net(x1, st)
        ms = (time.perf_counter() - t1) * 5
    print(f"\naccuracy % on {len(test)} unseen flips, {FPS} fps, spin {REV[0]}-{REV[1]} rev/s (chance 50)")
    print("flight seen   " + " ".join(f"{int(100 * c):>5}%" for c in CUTS))
    print("neural net    " + " ".join(f"{100 * v / len(test):6.1f}" for v in ok_ai))
    print("physics       " + " ".join(f"{100 * v / len(test):6.1f}" for v in ok_ph))
    print(f"neural net: {sum(p.numel() for p in net.parameters())} parameters, {ms:.2f} ms per frame on one CPU core")


if __name__ == "__main__":
    main()
