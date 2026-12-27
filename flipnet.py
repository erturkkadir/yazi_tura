"""The trained network: definition, input features and the frame-by-frame live version."""
from __future__ import annotations

import os

import numpy as np
import torch
from torch import nn

import sim

FACE_AREA = np.pi / 4 * (sim.COIN_D * sim.PX_PER_M) ** 2
FPS_RANGE = (105, 135)      # the network was trained at 120 fps
MIN_FRAMES = 9              # it was never trained to answer earlier than this


def features(samples):
    """(t, cx, cy, area_h, area_t) rows -> network input, one row per frame."""
    a = np.asarray(samples, np.float32)
    t = a[:, 0] - a[0, 0]
    dt = np.diff(t, prepend=t[:1])
    y = (sim.LAND_ROW - a[:, 2]) / sim.PX_PER_M          # metres above landing
    dy = np.diff(y, prepend=y[:1])
    h, tl = a[:, 3] / FACE_AREA, a[:, 4] / FACE_AREA
    return np.stack([t * 2, dt * 100, y * 2, dy * 20, h, tl, h - tl], 1).astype(np.float32)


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


class LiveNet:
    """Feeds one flip to the network frame by frame.

    Camera timestamps jitter, but frames are taken at a steady rate, so time is
    counted in whole frame periods. Pixels are rescaled to the training setup.
    """

    def __init__(self, path=None):
        path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "flipnet.pt")
        torch.set_num_threads(1)
        self.net = FlipNet()
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.net.eval()
        with torch.no_grad():
            self.net(torch.zeros(1, 1, 7))               # the first call is slow
        self.start(1, 1, 1)

    def start(self, land_y, px_per_m, period):
        self.land_y, self.scale, self.period = land_y, sim.PX_PER_M / px_per_m, period
        self.state = self.last = None
        self.n = 0

    def add(self, t, obs):
        """Returns P(cos(angle at landing) > 0) like Prediction.p_raw, or None if too early."""
        clock = 0.0
        if self.last is not None:
            steps = max(1, round((t - self.last[0]) / self.period))
            clock = self.last[1][0] + steps * self.period
        k = self.scale
        row = (clock, obs.cx * k, sim.LAND_ROW - (self.land_y - obs.cy) * k,
               obs.area_h * k * k, obs.area_t * k * k)
        x = features([row] if self.last is None else [self.last[1], row])[-1]
        x[0] = clock * 2
        self.last = (t, row)
        self.n += 1
        with torch.no_grad():
            logit, self.state = self.net(torch.from_numpy(x)[None, None], self.state)
        if self.n < MIN_FRAMES:
            return None
        return min(0.98, max(0.02, float(torch.sigmoid(logit[0, 0]))))
