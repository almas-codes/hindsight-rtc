"""Experiment 2: concealment-aware selective protection (invention #2).

Idea: the sender runs the receiver's concealment on every frame *before* sending
it. Frames that concealment would rebuild badly get a redundant copy in a later
packet; frames concealment handles well get none. Same bandwidth, better use.

Policies at equal redundancy budget B (share of frames given a copy):
  random   - copy a random B of frames
  energy   - copy the loudest frames (VAD-style protection; known practice)
  onset    - copy frames where energy rises most (speech-property FEC; known)
  conceal  - copy frames with the largest concealment error (the invention)
References: none = no copies, full = every frame copied (100% overhead).
Late packets (from the jitter buffer) and lost packets both need concealment.

Pass bar (fixed before running): at B=20%, conceal recovers >= 10 percentage
points more of the none->full quality gap than the better of energy/onset,
with the 95% CI of the paired difference above 0, in >= 3 of 4 scenarios.
Quality = mean log-spectral distance over active speech frames (lower is
better). LSD is not a perceptual score; PESQ/ViSQOL would be the next check.

Usage: py protect.py [--seeds 10] [--seed-offset 0] [--offset 1]
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "inv01_jitter_buffer"))

from buffers import Histogram  # noqa: E402
from run import boot_ci, playout  # noqa: E402
from traces import SCENARIOS, make_trace  # noqa: E402
from plc import FRAME, HIST, active_frames, conceal, decode, load_wav, lsd_per_frame  # noqa: E402

SECONDS = 180
N = SECONDS * 50
WARM = 500
BUDGETS = [0.1, 0.2, 0.3]
POLICIES = ["random", "energy", "onset", "conceal"]
WINDOW = 250
_cache = {}


def speech():
    if "x" not in _cache:
        x = np.concatenate([load_wav(os.path.join(HERE, f)) for f in ("speech_david.wav", "speech_zira.wav")])
        x = np.resize(x, N * FRAME)
        fr = x.reshape(N, FRAME)
        loud = 10 * np.log10(np.mean(fr**2, axis=1) + 1e-10)
        err = np.empty(N)
        hist = np.zeros(HIST)
        for i in range(N):  # sender-side: conceal each frame as if only it were lost
            c, _ = conceal(hist, 1)
            err[i] = 10 * np.log10(np.mean((c[:FRAME] - fr[i]) ** 2) + 1e-10)
            hist = np.concatenate((hist[FRAME:], fr[i]))
        _cache["x"] = x
        _cache["score"] = {"energy": loud, "onset": np.diff(loud, prepend=loud[0]), "conceal": err}
        _cache["active"] = active_frames(x, N)
    return _cache["x"], _cache["score"], _cache["active"]


def select(score, budget):
    """Online: protect a frame if its score is in the top `budget` of the last WINDOW frames."""
    out = np.zeros(N, dtype=bool)
    for i in range(50, N):
        past = score[max(0, i - WINDOW):i]
        out[i] = score[i] >= np.quantile(past, 1 - budget)
    return out


def run_one(job):
    scenario, seed, k = job
    x, scores, active = speech()
    send, arrival = make_trace(scenario, seed, SECONDS)
    play = playout(Histogram(0.99), send, arrival, slew=2.0, cap=None)
    ok = ~np.isnan(arrival) & (np.nan_to_num(arrival, nan=np.inf) <= play)
    copy_arr = np.full(N, np.inf)
    copy_arr[:-k] = np.nan_to_num(arrival[k:], nan=np.inf)
    copy_ok = copy_arr <= play  # the packet carrying the copy arrived in time
    ev = active.copy()
    ev[:WARM] = False
    rng = np.random.default_rng(seed + 7)

    def quality(protect):
        y = decode(x, ok | (protect & copy_ok))
        return float(lsd_per_frame(x, y, N)[ev].mean())

    res = {("none", 0): quality(np.zeros(N, bool)), ("full", 1): quality(np.ones(N, bool))}
    used = {}
    for b in BUDGETS:
        for p in POLICIES:
            prot = rng.random(N) < b if p == "random" else select(scores[p], b)
            res[(p, b)] = quality(prot)
            used[(p, b)] = float(prot.mean())
    return scenario, seed, res, used, float(1 - ok[WARM:].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--offset", type=int, default=1, help="copy rides k packets later")
    a = ap.parse_args()
    seeds = list(range(a.seed_offset, a.seed_offset + a.seeds))
    with Pool() as pool:
        runs = pool.map(run_one, [(s, x, a.offset) for s in SCENARIOS for x in seeds])

    rng = np.random.default_rng(0)
    L = [f"seeds={seeds[0]}..{seeds[-1]}  copy offset={a.offset} packet(s)  quality = mean LSD dB on active speech (lower = better)", ""]
    for sc in SCENARIOS:
        R = [r for r in runs if r[0] == sc]
        none = np.array([r[2][("none", 0)] for r in R])
        full = np.array([r[2][("full", 1)] for r in R])
        L.append(f"{sc}: frames needing concealment {100 * np.mean([r[4] for r in R]):.1f}%   "
                 f"LSD none {none.mean():.3f}  full {full.mean():.3f}")
        for b in BUDGETS:
            share = {p: (none - np.array([r[2][(p, b)] for r in R])) / (none - full) for p in POLICIES}
            used = {p: np.mean([r[3][(p, b)] for r in R]) for p in POLICIES}
            prior = max(["energy", "onset"], key=lambda p: share[p].mean())
            m, lo, hi = boot_ci(100 * (share["conceal"] - share[prior]), rng)
            L.append(f"  B={int(b * 100):2d}%  gap recovered: " + "  ".join(
                f"{p} {100 * share[p].mean():5.1f}% (uses {100 * used[p]:.0f}%)" for p in POLICIES)
                + f"   conceal - {prior}: {m:+.1f} pts [{lo:+.1f},{hi:+.1f}]")
        L.append("")
    text = "\n".join(L)
    print(text)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"protect_seeds{a.seed_offset}_k{a.offset}.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
