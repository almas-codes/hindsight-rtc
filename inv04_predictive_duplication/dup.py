"""Experiment 4: predict-before-drop duplication over a second path (invention #4).

Setup: a call runs on Wi-Fi (path A). A mobile link (path B) is available but
costs data, so a frame is copied onto B only when a policy says so. The
receiver plays whichever copy arrives first, through the WebRTC-like buffer
(Histogram 0.99) from experiment 1, and is scored with the E-model.

Wi-Fi model: hidden good/bad states (bad ~10% of the time, ~3 s episodes);
spikes and loss are much more frequent in bad state. A warning signal (think
signal strength / retry counters) reflects the bad state `lead` ms early, plus
Gaussian noise `sigma`. lead=0,sigma=inf means no warning at all (control).

Policies, compared at equal duplication budget (share of frames copied to B):
  random     - copy a random share of frames
  reactive   - after receiver feedback shows a late/lost packet, copy for
               `hold` ms (what multipath/redundancy schedulers do today)
  predictive - copy while the warning signal is below a threshold
  combined   - predictive OR reactive  (the invention)
Known related work: Apple Wi-Fi Assist, MPTCP backup/redundant schedulers,
signal-strength-triggered handover. Novelty is uncertain, at best in the
budgeted combination for real-time audio.

Pass bar (fixed before running): at a 10% budget with a realistic warning
(lead 300 ms, sigma 1.0), combined beats reactive by >= 0.05 MOS with the
95% CI above 0; and with no warning, predictive is no better than random
(sanity check that the simulator does not leak the future).

Usage: py dup.py [--seeds 10] [--seed-offset 0]
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "inv01_jitter_buffer"))

from buffers import Histogram  # noqa: E402
from quality import score  # noqa: E402
from run import boot_ci, playout  # noqa: E402
from traces import PKT_MS, _gilbert_loss, _spikes  # noqa: E402

SECONDS = 180
N = int(SECONDS * 1000 / PKT_MS)
FB_LAG = 60.0       # ms until the sender learns a packet's fate
LOSS_TIMEOUT = 150  # ms after send a missing packet is declared lost
WARNINGS = [("none", 0, np.inf), ("now, clear", 0, 0.5), ("300ms, clear", 300, 0.5), ("300ms, noisy", 300, 1.0)]
BUDGETS = [0.05, 0.1, 0.2]


def make_paths(seed):
    rng = np.random.default_rng(seed)
    send = np.arange(N) * PKT_MS
    bad = np.zeros(N, dtype=bool)
    state = False
    for i in range(N):  # good->bad mean 27 s, bad->good mean 3 s
        state = (rng.random() >= 1 / 150) if state else (rng.random() < 1 / 1350)
        bad[i] = state
    a = 20 + rng.gamma(2.0, 1.5, N)
    a += np.where(bad, _spikes(rng, N, 0.04, 40, 200), _spikes(rng, N, 0.0005, 40, 160))
    lost_a = _gilbert_loss(rng, N, 0.003, 0.3, 0.5) | (bad & (rng.random(N) < 0.05))
    b = 45 + rng.gamma(2.0, 2.0, N) + _spikes(rng, N, 0.001, 30, 100)
    lost_b = _gilbert_loss(rng, N, 0.002, 0.3, 0.5)
    arr_a, arr_b = send + a, send + b
    arr_a[lost_a] = np.nan
    arr_b[lost_b] = np.nan
    return send, arr_a, arr_b, bad, rng


def warning_signal(bad, lead_ms, sigma, rng):
    k = int(lead_ms / PKT_MS)
    future = np.concatenate((bad[k:], np.repeat(bad[-1], k)))
    if not np.isfinite(sigma):
        return rng.normal(0, 1, len(bad))
    return np.where(future, -1.0, 0.0) + rng.normal(0, sigma, len(bad))


def reactive_mask(send, arr_a, thr, hold):
    delay = arr_a - send
    bad_evt = np.isnan(arr_a) | (delay > 20 + thr)
    t_obs = np.where(np.isnan(arr_a), send + LOSS_TIMEOUT, arr_a)[bad_evt] + FB_LAG
    t_obs.sort()
    idx = np.searchsorted(t_obs, send, side="right") - 1
    last = np.where(idx >= 0, t_obs[np.maximum(idx, 0)], -np.inf)
    return send - last <= hold


def evaluate(send, arr_a, arr_b, dup):
    eff = arr_a.copy()
    both = dup & ~np.isnan(arr_b)
    eff[both] = np.fmin(arr_a[both], arr_b[both])
    play = playout(Histogram(0.99), send, eff, slew=2.0, cap=None)
    mos = score(send, eff, play, 25.1)[0]
    warm = int(10 * 1000 / PKT_MS)
    return float(dup[warm:].mean()), mos


def run_one(job):
    label, lead, sigma, seed = job
    send, arr_a, arr_b, bad, rng = make_paths(seed)
    sig = warning_signal(bad, lead, sigma, rng)
    out = {"none": [evaluate(send, arr_a, arr_b, np.zeros(N, bool))],
           "always": [evaluate(send, arr_a, arr_b, np.ones(N, bool))]}
    out["random"] = [evaluate(send, arr_a, arr_b, rng.random(N) < p) for p in [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]]
    reacts = {(t, h): reactive_mask(send, arr_a, t, h) for t in [20, 40, 80, 150] for h in [60, 120, 250, 500, 1000, 2000, 4000, 8000]}
    out["reactive"] = [evaluate(send, arr_a, arr_b, m) for m in reacts.values()]
    thrs = [-3.0, -2.5, -2.0, -1.75, -1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0]
    out["predictive"] = [evaluate(send, arr_a, arr_b, sig < t) for t in thrs]
    out["combined"] = [evaluate(send, arr_a, arr_b, (sig < t) | reacts[(40, h)])
                       for t in [-3.0, -2.5, -2.0, -1.5, -1.0, -0.75, -0.5] for h in [60, 250, 1000, 4000]]
    return label, seed, out, float(bad.mean())


def mos_at(points, budget):
    pts = sorted(points)
    xs, ys, best = [], [], -np.inf
    for x, y in pts:
        if y > best:
            xs.append(x)
            ys.append(y)
            best = y
    if budget < xs[0]:
        return np.nan
    return float(np.interp(budget, xs, ys))  # beyond the last point: best seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-offset", type=int, default=0)
    a = ap.parse_args()
    seeds = list(range(a.seed_offset, a.seed_offset + a.seeds))
    jobs = [(lbl, lead, sg, s) for lbl, lead, sg in WARNINGS for s in seeds]
    with Pool() as pool:
        runs = pool.map(run_one, jobs)

    rng = np.random.default_rng(0)
    pol = ["random", "reactive", "predictive", "combined"]
    L = [f"seeds={seeds[0]}..{seeds[-1]}  E-model MOS (higher = better); Wi-Fi bad {100 * np.mean([r[3] for r in runs]):.0f}% of time", ""]
    for lbl, _, _ in WARNINGS:
        R = [r for r in runs if r[0] == lbl]
        none = np.mean([r[2]["none"][0][1] for r in R])
        alw = np.mean([r[2]["always"][0][1] for r in R])
        L.append(f"warning = {lbl}:   Wi-Fi only {none:.3f}   always duplicate (100%) {alw:.3f}")
        for b in BUDGETS:
            m = {p: np.array([mos_at(r[2][p], b) for r in R]) for p in pol}
            d1 = boot_ci(m["combined"] - m["reactive"], rng)
            d2 = boot_ci(m["predictive"] - m["random"], rng)
            L.append(f"  budget {int(b * 100):2d}%: " + "  ".join(f"{p} {np.nanmean(m[p]):.3f}" for p in pol)
                     + f"   combined-reactive {d1[0]:+.3f} [{d1[1]:+.3f},{d1[2]:+.3f}]"
                     + f"   predictive-random {d2[0]:+.3f} [{d2[1]:+.3f},{d2[2]:+.3f}]")
        L.append("")
    text = "\n".join(L)
    print(text)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"dup_seeds{a.seed_offset}.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
