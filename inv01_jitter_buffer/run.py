"""Experiment 1: does an adaptive-conformal jitter buffer beat standard buffers?

Questions (fixed before running):
  Q1 Efficiency : at equal late-packet rate, does Conformal need less delay
                  than the best baseline tuned per scenario (an oracle-favourable
                  comparison for the baselines)?
  Q2 Calibration: with ONE setting for all scenarios, does Conformal hit its
                  target late rate while baselines drift?
Kill criterion: Conformal is dropped if it loses on Q1 by >5 ms AND does not
beat the baselines on Q2. If it wins only because of the sliding window (it
ties the gamma=0 Window ablation), the conformal feedback is not the invention.

Usage: py run.py [--seeds 10] [--seconds 180] [--slew 2] [--cap MS]
"""
import argparse
import csv
import os
from multiprocessing import Pool

import numpy as np

from buffers import Conformal, Ewma, Fixed, Histogram, HistogramPeak, PatternAware, Selector, Selector41, SelectorMix, SpikeAware, Window
from traces import PKT_MS, SCENARIOS, make_trace

POLICIES = (
    [("Fixed", m, lambda m=m: Fixed(m)) for m in [5, 10, 15, 20, 30, 40, 60, 80, 120, 160, 200]]
    + [("Ewma", k, lambda k=k: Ewma(k)) for k in [1, 2, 3, 4, 6, 8, 12, 16, 24]]
    + [("Histogram", q, lambda q=q: Histogram(q)) for q in [0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999]]
    + [("Window", q, lambda q=q: Window(q)) for q in [0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999]]
    + [("Conformal", a, lambda a=a: Conformal(a)) for a in [0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002]]
    + [("SpikeAware", a, lambda a=a: SpikeAware(a)) for a in [0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002]]
    + [("HistogramPeak", q, lambda q=q: HistogramPeak(q)) for q in [0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999]]
    + [("PatternAware", a, lambda a=a: PatternAware(a)) for a in [0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002]]
    + [("Selector", m, lambda m=m: Selector(margin=m)) for m in [0.0, 100.0, 400.0]]
    + [("Selector41", m, lambda m=m: Selector41(margin=m)) for m in [0.0, 100.0, 400.0]]
    + [("SelectorMix", t, lambda t=t: SelectorMix(temp=t)) for t in [30.0, 100.0, 300.0]]
)
CANDIDATES = ["Conformal", "SpikeAware", "PatternAware"]
BASELINES = ["Fixed", "Ewma", "Histogram", "HistogramPeak"]
TARGETS = [0.05, 0.02, 0.01]
WARMUP_S = 10


def simulate(policy, send, arrival, slew, cap):
    play = playout(policy, send, arrival, slew, cap)
    n = len(send)
    got = ~np.isnan(arrival)
    m = np.arange(n) >= WARMUP_S * 1000 / PKT_MS
    g = got & m
    buf_delay = (play - send)[m]
    norm_late = policy.n_norm_late / policy.n_norm if getattr(policy, "n_norm", 0) else np.nan
    return (float(np.mean(arrival[g] > play[g])), float(buf_delay.mean()),
            float(np.percentile(buf_delay, 95)), float(norm_late))


def playout(policy, send, arrival, slew, cap):
    """Per-packet playout times (ms) chosen causally by the policy.

    Env NRP_SLEW overrides the max offset change per packet for every policy
    (used for the shift-speed sensitivity sweep)."""
    slew = float(os.environ.get("NRP_SLEW", slew))
    n = len(send)
    got = ~np.isnan(arrival)
    order = np.argsort(np.where(got, arrival, np.inf), kind="stable")[: int(got.sum())]
    play = np.empty(n)
    prev, ptr = 80.0, 0
    warm = int(WARMUP_S * 1000 / PKT_MS)
    for i in range(n):
        if i == warm and hasattr(policy, "reset_counters"):
            policy.reset_counters()
        t = send[i]
        while ptr < len(order) and arrival[order[ptr]] <= t:
            j = order[ptr]
            if getattr(policy, "wants_index", False):
                policy.on_arrival(arrival[j] - send[j], arrival[j] > play[j], int(j))
            else:
                policy.on_arrival(arrival[j] - send[j], arrival[j] > play[j])
            ptr += 1
        p = policy.propose()
        off = prev if p is None else min(max(p, prev - slew), prev + slew)
        if cap is not None:
            off = min(off, cap)
        play[i] = t + off
        prev = off
    return play


def run_one(args):
    scenario, seed, slew, cap, seconds = args
    send, arrival = make_trace(scenario, seed, seconds)
    rows = []
    for name, param, make in POLICIES:
        late, mean_d, p95_d, norm_late = simulate(make(), send, arrival, slew, cap)
        rows.append(dict(scenario=scenario, seed=seed, policy=name, param=param,
                         late=late, mean_delay=mean_d, p95_delay=p95_d, norm_late=norm_late))
    return rows


def delay_at(points, target):
    """Mean delay needed for a given late rate, from the policy's Pareto front."""
    pts = sorted(points, key=lambda p: p[1])
    front, best = [], np.inf
    for late, d in pts:
        if late < best:
            front.append((late, d))
            best = late
    front.sort()
    lates = np.array([max(l, 1e-5) for l, _ in front])
    if target < lates[0] or target > lates[-1]:
        return np.nan
    return float(np.interp(np.log(target), np.log(lates), [d for _, d in front]))


def boot_ci(x, rng, b=5000):
    x = np.asarray(x)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan
    means = rng.choice(x, (b, len(x))).mean(axis=1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seconds", type=int, default=180)
    ap.add_argument("--slew", type=float, default=2.0, help="max offset change per packet, ms")
    ap.add_argument("--seed-offset", type=int, default=0, help="use fresh seeds, e.g. 100")
    ap.add_argument("--cap", type=float, default=None, help="max playout offset, ms")
    a = ap.parse_args()

    jobs = [(s, seed, a.slew, a.cap, a.seconds) for s in SCENARIOS for seed in range(a.seed_offset, a.seed_offset + a.seeds)]
    with Pool() as pool:
        rows = [r for chunk in pool.map(run_one, jobs) for r in chunk]

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"raw_seeds{a.seed_offset}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    rng = np.random.default_rng(0)
    seeds = range(a.seed_offset, a.seed_offset + a.seeds)
    lines = [f"seeds={seeds.start}..{seeds.stop - 1} seconds={a.seconds} slew={a.slew}ms/pkt cap={a.cap}", ""]

    lines.append("Q1  Extra mean delay of candidate vs comparator at equal late rate (ms, negative = candidate better)")
    lines.append("    comparator 'best' = best baseline per seed, tuned with hindsight. 95% bootstrap CI over seeds.")
    for cand in CANDIDATES:
      lines.append(f"  -- {cand}")
      for sc in SCENARIOS:
        for tgt in TARGETS:
            diff_best, diff_win = [], []
            for seed in seeds:
                pts = lambda pol: [(r["late"], r["mean_delay"]) for r in rows
                                   if r["scenario"] == sc and r["seed"] == seed and r["policy"] == pol]
                c = delay_at(pts(cand), tgt)
                best = np.nanmin([delay_at(pts(b), tgt) for b in BASELINES] + [np.inf])
                diff_best.append(c - best if np.isfinite(best) else np.nan)
                diff_win.append(c - delay_at(pts("Window"), tgt))
            m, lo, hi = boot_ci(diff_best, rng)
            mw, low, hiw = boot_ci(diff_win, rng)
            lines.append(f"  {sc:10s} late={tgt:<5} vs best baseline {m:+7.1f} [{lo:+6.1f},{hi:+6.1f}]"
                         f"   vs Window {mw:+7.1f} [{low:+6.1f},{hiw:+6.1f}]")

    lines.append("")
    lines.append("Q2  Achieved late rate (%) with one fixed setting across all scenarios (mean over seeds)")
    probes = [("Conformal", 0.05), ("Conformal", 0.02), ("Conformal", 0.01),
              ("SpikeAware", 0.05), ("SpikeAware", 0.02), ("SpikeAware", 0.01),
              ("Window", 0.99), ("Histogram", 0.99), ("Ewma", 4), ("Fixed", 40)]
    lines.append("  " + f"{'policy':18s}" + "".join(f"{s:>11s}" for s in SCENARIOS) + "   mean delay ms | non-spike late % (SpikeAware only)")
    for name, param in probes:
        lates, delays, norms = [], [], []
        for sc in SCENARIOS:
            sel = [r for r in rows if r["policy"] == name and r["param"] == param and r["scenario"] == sc]
            lates.append(100 * np.mean([r["late"] for r in sel]))
            delays.append(np.mean([r["mean_delay"] for r in sel]))
            norms.append(100 * np.mean([r["norm_late"] for r in sel]))
        lines.append("  " + f"{name + ' ' + str(param):18s}" + "".join(f"{l:10.2f}%" for l in lates)
                     + "   " + " / ".join(f"{d:.0f}" for d in delays)
                     + ("" if np.isnan(norms[0]) else " | " + " / ".join(f"{x:.2f}" for x in norms)))

    text = "\n".join(lines)
    print(text)
    tag = f"seeds{a.seed_offset}_slew{a.slew}" + (f"_cap{a.cap:.0f}" if a.cap else "")
    with open(os.path.join(out, f"summary_{tag}.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
