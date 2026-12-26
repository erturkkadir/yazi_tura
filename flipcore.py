"""Core of yazi_tura: colour tracker + physics predictor for a two-tone coin.

Setup assumed by the maths
--------------------------
* The camera looks horizontally at the flip (side view).
* The two faces of the coin have different, saturated colours (stickers or
  marker paint), so the camera can tell which face is turned towards it.
* The coin lands on a soft surface at a known image row (``land_y``).

Per frame the tracker returns the coin centre and a signed area
``s = heads_pixels - tails_pixels``. For a flipping coin ``s`` is a sinusoid
of the flip angle, and the centre follows a parabola. Fitting both and
extrapolating to the landing time gives the face that ends up on top.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

G = 9.81  # m/s^2

# Default face colours in OpenCV HSV (H: 0..179). Green = heads, magenta = tails.
HEADS_HSV = ((45, 90, 60), (75, 255, 255))
TAILS_HSV = ((140, 90, 60), (170, 255, 255))


@dataclass
class Obs:
    """One detection of the coin in one frame."""
    cx: float
    cy: float
    area_h: int
    area_t: int

    @property
    def s(self) -> float:
        return float(self.area_h - self.area_t)

    @property
    def area(self) -> int:
        return self.area_h + self.area_t


class CoinTracker:
    """Finds the two-tone coin by colour and measures how much of each face shows."""

    def __init__(self, heads=HEADS_HSV, tails=TAILS_HSV, min_area=4, max_area=6000):
        self.h_lo, self.h_hi = (np.array(v, np.uint8) for v in heads)
        self.t_lo, self.t_hi = (np.array(v, np.uint8) for v in tails)
        self.min_area = min_area
        self.max_area = max_area

    def masks(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        return (cv2.inRange(hsv, self.h_lo, self.h_hi),
                cv2.inRange(hsv, self.t_lo, self.t_hi))

    def __call__(self, bgr, near=None, win=96) -> Obs | None:
        """Detects the coin. With near=(x, y) only a window around that point is
        searched first (much faster); the full frame is the fallback."""
        if near is not None:
            h, w = bgr.shape[:2]
            x0 = int(min(max(near[0] - win, 0), max(w - 2 * win, 0)))
            y0 = int(min(max(near[1] - win, 0), max(h - 2 * win, 0)))
            obs = self._detect(bgr[y0:y0 + 2 * win, x0:x0 + 2 * win])
            if obs is not None:
                obs.cx += x0
                obs.cy += y0
                return obs
        return self._detect(bgr)

    def _detect(self, bgr) -> Obs | None:
        mh, mt = self.masks(bgr)
        both = cv2.bitwise_or(mh, mt)
        n, _, stats, _ = cv2.connectedComponentsWithStats(both, connectivity=8)
        if n <= 1:
            return None
        areas = stats[1:, cv2.CC_STAT_AREA]
        ok = (areas >= self.min_area) & (areas <= self.max_area)
        if not ok.any():
            return None
        i = 1 + int(np.argmax(np.where(ok, areas, 0)))
        x, y, w, h = (int(v) for v in stats[i, :4])
        pad = 3
        y0, y1 = max(0, y - pad), min(both.shape[0], y + h + pad)
        x0, x1 = max(0, x - pad), min(both.shape[1], x + w + pad)
        m = cv2.moments(both[y0:y1, x0:x1], binaryImage=True)
        if m["m00"] <= 0:
            return None
        return Obs(cx=x0 + m["m10"] / m["m00"],
                   cy=y0 + m["m01"] / m["m00"],
                   area_h=cv2.countNonZero(mh[y0:y1, x0:x1]),
                   area_t=cv2.countNonZero(mt[y0:y1, x0:x1]))


@dataclass
class Prediction:
    p_raw: float        # P(cos(angle at landing) > 0), before the polarity sign
    t_land: float       # predicted landing time (same clock as the samples)
    rev_s: float        # spin, revolutions per second
    sigma_theta: float  # 1-sigma uncertainty of the landing angle, radians
    n: int              # samples used

    def p_heads(self, polarity: int = 1) -> float:
        return self.p_raw if polarity >= 0 else 1.0 - self.p_raw


def _fit_rotation(t, s, w_max):
    """Least-squares fit s(t) = c + A sin(w (t - mean t) + phi) over a grid of w."""
    n = len(t)
    tm = float(t.mean())
    tc = t - tm
    span = float(t[-1] - t[0])
    if n < 6 or span <= 0:
        return None
    w_min = 2 * math.pi * 1.25 / span      # need at least 1.25 turns in view
    if w_min >= w_max:
        return None
    step = 1.0 / span
    ws = np.arange(w_min, w_max, step)
    ss, s_sum = float(s @ s), float(s.sum())

    def solve(wv):
        S = np.sin(wv[:, None] * tc)
        C = np.cos(wv[:, None] * tc)
        A = np.empty((len(wv), 3, 3))
        A[:, 0, 0] = n * (1 + 1e-9)
        A[:, 0, 1] = A[:, 1, 0] = S.sum(1)
        A[:, 0, 2] = A[:, 2, 0] = C.sum(1)
        A[:, 1, 1] = (S * S).sum(1) + 1e-9 * n
        A[:, 1, 2] = A[:, 2, 1] = (S * C).sum(1)
        A[:, 2, 2] = (C * C).sum(1) + 1e-9 * n
        b = np.stack([np.full(len(wv), s_sum), S @ s, C @ s], axis=1)
        sol = np.linalg.solve(A, b[..., None])[..., 0]
        return sol, ss - (b * sol).sum(1)

    _, rss = solve(ws)
    w = float(ws[int(np.argmin(rss))])
    fine = np.linspace(max(w - step, w_min), min(w + step, w_max), 33)   # zoom in
    _, rss = solve(fine)
    k = int(np.argmin(rss))
    w = float(fine[k])
    if 0 < k < len(fine) - 1:              # parabolic refinement of the minimum
        r0, r1, r2 = rss[k - 1], rss[k], rss[k + 1]
        den = r0 - 2 * r1 + r2
        if den > 0:
            w += 0.5 * (r0 - r2) / den * float(fine[1] - fine[0])
    sol, rss1 = solve(np.array([w]))
    _, a_s, a_c = sol[0]
    amp = math.hypot(a_s, a_c)
    sigma = math.sqrt(max(float(rss1[0]), 0.0) / max(n - 4, 1))
    if amp <= 2 * sigma / math.sqrt(n) or amp <= 0:
        return None
    t_eff = math.sqrt(12 * float(tc.var())) or span
    var_w = 24 * sigma ** 2 / (amp ** 2 * n * t_eff ** 2)
    var_phi = 2 * sigma ** 2 / (amp ** 2 * n)
    return w, math.atan2(a_c, a_s), tm, var_w, var_phi


def _p_cos_positive(theta, var):
    """P(cos(x) > 0) for x ~ N(theta, var), via the Fourier series of a square wave."""
    e = 0.0
    for k in range(25):
        m = 2 * k + 1
        e += (-1) ** k / m * math.cos(m * theta) * math.exp(-0.5 * m * m * var)
    return min(0.98, max(0.02, 0.5 * (1 + 4 / math.pi * e)))


class FlipPredictor:
    """Collects samples of one flip and predicts the face that lands on top.

    land_y   image row of the landing surface (rows grow downwards)
    h_prior  optional 0.5 * g in px/s^2 (0.5 * 9.81 * pixels_per_metre); with it
             the landing time is usable much earlier in the flight
    inflate  multiplies the angle uncertainty to cover what the model leaves out
    """

    def __init__(self, land_y, h_prior=None, h_rel_sigma=0.03, sigma_y=0.4, inflate=1.5):
        self.land_y = float(land_y)
        self.h_prior = h_prior
        self.h_rel_sigma = h_rel_sigma
        self.sigma_y = sigma_y
        self.inflate = inflate
        self.t: list[float] = []
        self.x: list[float] = []
        self.y: list[float] = []
        self.s: list[float] = []

    def add(self, t: float, obs: Obs) -> None:
        self.t.append(t)
        self.x.append(obs.cx)
        self.y.append(obs.cy)
        self.s.append(obs.s)

    def __len__(self):
        return len(self.t)

    def trajectory(self):
        """Fit y = y0 + v*tau + h*tau^2. Returns (t0, coeffs, cov) or None."""
        n = len(self.t)
        if n < (4 if self.h_prior else 6):
            return None
        t = np.asarray(self.t)
        y = np.asarray(self.y)
        tau = t - t[0]
        X = np.stack([np.ones(n), tau, tau ** 2], axis=1)
        yy = y
        if self.h_prior:
            wgt = self.sigma_y / (self.h_rel_sigma * self.h_prior)
            X = np.vstack([X, [0.0, 0.0, wgt]])
            yy = np.append(y, wgt * self.h_prior)
        coef, *_ = np.linalg.lstsq(X, yy, rcond=None)
        res = y - X[:n] @ coef
        sig = max(self.sigma_y, float(np.sqrt((res @ res) / max(n - 3, 1))))
        try:
            cov = sig ** 2 * np.linalg.inv(X.T @ X)
        except np.linalg.LinAlgError:
            return None
        return float(t[0]), coef, cov

    def predict(self) -> Prediction | None:
        tr = self.trajectory()
        if tr is None:
            return None
        t0, (y0, v, h), cov = tr
        if h <= 0:
            return None
        disc = v * v - 4 * h * (y0 - self.land_y)
        if disc <= 0:
            return None
        ydot = math.sqrt(disc)                       # downward speed at landing
        tau_l = (-v + ydot) / (2 * h)
        jac = np.array([1.0, tau_l, tau_l ** 2])
        sigma_t = math.sqrt(max(float(jac @ cov @ jac), 0.0)) / ydot

        t = np.asarray(self.t)
        dt = float(np.median(np.diff(t)))
        if dt <= 0:
            return None
        rot = _fit_rotation(t, np.asarray(self.s), 0.95 * math.pi / dt)
        if rot is None:
            return None
        w, phi, tm, var_w, var_phi = rot
        t_land = t0 + tau_l
        theta = w * (t_land - tm) + phi
        var = (var_phi + (t_land - tm) ** 2 * var_w + (w * sigma_t) ** 2) * self.inflate ** 2
        # s = A sin(theta)  ->  the face on top follows cos(theta)
        return Prediction(p_raw=_p_cos_positive(theta, var), t_land=t_land,
                          rev_s=w / (2 * math.pi), sigma_theta=math.sqrt(var), n=len(t))


def draw_overlay(frame, p_heads=None, obs=None, land_y=None, lines=()):
    """Draws the landing line, the coin marker and a TURA/YAZI probability bar."""
    h, w = frame.shape[:2]
    if land_y is not None:
        cv2.line(frame, (0, int(land_y)), (w, int(land_y)), (80, 80, 255), 1)
    if obs is not None:
        cv2.circle(frame, (int(obs.cx), int(obs.cy)), 14, (0, 255, 255), 1, cv2.LINE_AA)
    x0, x1, y0, y1 = 20, w - 20, 14, 38
    cv2.rectangle(frame, (x0, y0), (x1, y1), (40, 40, 40), -1)
    if p_heads is not None:
        mid = int(x0 + (x1 - x0) * p_heads)
        cv2.rectangle(frame, (x0, y0), (mid, y1), (60, 200, 60), -1)
        cv2.rectangle(frame, (mid, y0), (x1, y1), (200, 60, 200), -1)
        label = ("TURA" if p_heads >= 0.5 else "YAZI") + f" %{100 * max(p_heads, 1 - p_heads):.0f}"
        cv2.putText(frame, label, (x0 + 6, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2, cv2.LINE_AA)
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (x0, h - 12 - 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return frame
