"""Local vision model vs. the physics predictor on the same simulated flips.

Both see only the first part of the flight (--cut). The model gets a contact
sheet of 8 coin crops with timestamps; the physics predictor gets every frame.

    python vlm_test.py --host http://127.0.0.1:11434 --flips 20
"""
from __future__ import annotations

import argparse
import base64
import json
import time
import urllib.request

import cv2
import numpy as np

import sim
from flipcore import CoinTracker, FlipPredictor

PROMPT = ("8 crops (left to right, top to bottom) of one flipping coin seen from the side, "
          "taken {times} ms after release. Green face = HEADS, magenta face = TAILS. "
          "The coin lands flat at {land:.0f} ms. Which face points up after landing? "
          "Answer with one word: HEADS or TAILS.")


def chat(host, model, prompt, image=None, timeout=120, num_predict=8, num_gpu=None):
    msg = {"role": "user", "content": prompt}
    if image is not None:
        msg["images"] = [base64.b64encode(cv2.imencode(".png", image)[1]).decode()]
    body = {"model": model, "stream": False, "think": False, "messages": [msg],
            "options": {"temperature": 0, "num_predict": num_predict, "num_ctx": 4096}}
    if num_gpu is not None:
        body["options"]["num_gpu"] = num_gpu
    req = urllib.request.Request(host.rstrip("/") + "/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        text = json.load(r)["message"]["content"]
    return text, time.perf_counter() - t


def chat_openai(host, model, prompt, image=None, timeout=180, num_predict=12, num_gpu=None):
    """Same call for llama-server and other OpenAI-compatible servers."""
    content = [{"type": "text", "text": prompt}]
    if image is not None:
        b64 = base64.b64encode(cv2.imencode(".png", image)[1]).decode()
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}})
    body = {"model": model, "temperature": 0, "max_tokens": num_predict,
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "low"},
            # the started answer skips the model's thinking phase
            "messages": [{"role": "user", "content": content},
                         {"role": "assistant", "content": "Answer:"}]}
    req = urllib.request.Request(host.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        msg = json.load(r)["choices"][0]["message"]
    return (msg.get("content") or "").removeprefix("Answer:"), time.perf_counter() - t


def contact_sheet(flip, seen):
    pick = [seen[int(k)] for k in np.linspace(0, len(seen) - 1, 8)]
    tiles = []
    for t, im in pick:
        cx, cy = flip.centre(t - flip.clock0)
        x = int(np.clip(cx - 40, 0, sim.W - 80))
        y = int(np.clip(cy - 40, 0, sim.H - 80))
        tiles.append(cv2.resize(im[y:y + 80, x:x + 80], (240, 240)))
    times = ", ".join(f"{1000 * (t - flip.clock0):.0f}" for t, _ in pick)
    return np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]), times


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--model", default="muse-glimmer-1.5:latest")
    ap.add_argument("--flips", type=int, default=20)
    ap.add_argument("--fps", type=float, default=120)
    ap.add_argument("--rev", type=float, default=15)
    ap.add_argument("--cut", type=float, default=0.5, help="fraction of the flight shown")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--num-gpu", type=int, default=None,
                    help="layers on the GPU; lower it if the model runs out of VRAM while loading")
    ap.add_argument("--api", choices=("ollama", "openai"), default="ollama",
                    help="openai = llama-server or another OpenAI-compatible server")
    a = ap.parse_args()
    ask = chat if a.api == "ollama" else chat_openai

    # the first image is much slower than the rest, so load and warm up with one
    _, dt = ask(a.host, a.model, "Say OK.", np.zeros((480, 960, 3), np.uint8), timeout=600,
                num_gpu=a.num_gpu)
    print(f"model ready after {dt:.1f} s", flush=True)

    rng = np.random.default_rng(a.seed)
    cv2.setRNGSeed(a.seed)
    bg = sim.make_background(rng)
    tracker = CoinTracker()
    model_ok = physics_ok = heads = said_heads = unclear = 0
    lat = []
    for i in range(a.flips):
        flip = sim.sample_flip(rng, a.fps, a.rev)
        seen = [(t, f) for t, f in sim.frames(flip, bg, rng)
                if t - flip.clock0 <= a.cut * flip.t_land]
        pred = FlipPredictor(sim.LAND_ROW, sim.h_prior())
        for t, f in seen:
            obs = tracker(f)
            if obs is not None:
                pred.add(t, obs)
        r = pred.predict()
        physics = r is not None and (r.p_heads() >= 0.5) == flip.heads_up
        sheet, times = contact_sheet(flip, seen)
        text, dt = ask(a.host, a.model, PROMPT.format(times=times, land=1000 * flip.t_land), sheet,
                       num_gpu=a.num_gpu)
        up = text.upper()
        answer = None if ("HEADS" in up) == ("TAILS" in up) else "HEADS" in up
        model = answer is not None and answer == flip.heads_up
        lat.append(dt)
        model_ok += model
        physics_ok += physics
        heads += flip.heads_up
        said_heads += answer is True
        unclear += answer is None
        print(f"{i + 1:3d}  truth={'HEADS' if flip.heads_up else 'TAILS'}  model={text.strip()!r:10}"
              f"  {'ok ' if model else 'BAD'}  physics={'ok' if physics else 'BAD'}  {dt:.2f} s", flush=True)
    n = a.flips
    print(f"\nmodel {model_ok}/{n}   physics {physics_ok}/{n}   chance {n / 2:.0f}/{n}")
    print(f"truth HEADS {heads}/{n}, model said HEADS {said_heads}/{n}, unclear {unclear}")
    print(f"model latency median {np.median(lat):.2f} s, min {min(lat):.2f} s, max {max(lat):.2f} s")


if __name__ == "__main__":
    main()
