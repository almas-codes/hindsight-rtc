"""Experiment 1c: which buffer gives the best *call quality*, not just fewest late packets?

Uses the ITU-T G.107 E-model, the standard planning model that combines
  - delay impairment Idd (mouth-to-ear delay above ~100 ms hurts conversation)
  - effective equipment impairment Ie-eff (loss, with a burst-ratio term, so
    a few long glitches and many short glitches are scored differently)
into R (0-100) and MOS (1-4.5). Late packets count as lost (concealed).

This is a parametric model, NOT a listening test: it does not hear audio,
time-stretching artefacts or the codec's actual concealment.
Assumptions (stated before running):
  OTHER_MS = 40  packetisation 20 ms + capture/codec/render ~20 ms
  Ie = 0, Bpl = 25.1 (G.113 value for G.711 with PLC; stand-in for Opus).
  Sensitivity: Bpl 10 (fragile codec) and 40 (robust codec) are also reported.
  Echo, sidetone and noise terms are left at defaults (R0 = 93.2).
Pass bar for v2: best-tuned SpikeAware MOS >= best-tuned baseline MOS
(CI not below -0.02) on every scenario, at all three Bpl values.

Usage: py quality.py [--seeds 10] [--seed-offset 0]
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np

from run import POLICIES, WARMUP_S, boot_ci, playout
from traces import PKT_MS, SCENARIOS, make_trace

OTHER_MS = 40.0
IE = 0.0
BPLS = [10.0, 25.1, 40.0]
METHODS = ["Fixed", "Ewma", "Histogram", "HistogramPeak", "Window", "Conformal", "SpikeAware", "PatternAware", "Selector", "Selector41", "SelectorMix"]
CAND = os.environ.get("NRP_CAND", "Selector")
BASELINES = ["Fixed", "Ewma", "Histogram", "HistogramPeak", "Window"]


def idd(ta):
    if ta <= 100:
        return 0.0
    x = np.log10(ta / 100) / np.log10(2)
    return 25 * ((1 + x**6) ** (1 / 6) - 3 * (1 + (x / 3) ** 6) ** (1 / 6) + 2)


def burst_ratio(loss):
    p = loss.mean()
    if p == 0 or p == 1:
        return 1.0
    edges = np.diff(np.concatenate(([0], loss.astype(int), [0])))
    mean_run = (np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).mean()
    return mean_run * (1 - p)  # random loss has expected run length 1/(1-p)


def mos(r):
    r = min(max(r, 0.0), 100.0)
    return 1 + 0.035 * r + r * (r - 60) * (100 - r) * 7e-6


def score(send, arrival, play, bpl):
    m = np.arange(len(send)) >= WARMUP_S * 1000 / PKT_MS
    loss = (np.isnan(arrival) | (arrival > play))[m]
    ppl = 100 * loss.mean()
    br = burst_ratio(loss)
    ie_eff = IE + (95 - IE) * ppl / (ppl / br + bpl)
    ta = float(np.mean((play - send)[m])) + OTHER_MS
    return mos(93.2 - idd(ta) - ie_eff), ppl, br, ta


def run_one(job):
    scenario, seed = job
    send, arrival = make_trace(scenario, seed)
    out = []
    for name, param, make in POLICIES:
        play = playout(make(), send, arrival, slew=2.0, cap=None)
        for bpl in BPLS:
            q, ppl, br, ta = score(send, arrival, play, bpl)
            out.append((scenario, seed, name, param, bpl, q, ppl, br, ta))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-offset", type=int, default=0)
    a = ap.parse_args()
    seeds = list(range(a.seed_offset, a.seed_offset + a.seeds))
    with Pool() as pool:
        rows = [r for c in pool.map(run_one, [(s, x) for s in SCENARIOS for x in seeds]) for r in c]

    def best(sc, seed, name, bpl):
        return max(r[5] for r in rows if r[0] == sc and r[1] == seed and r[2] == name and r[4] == bpl)

    rng = np.random.default_rng(0)
    L = [f"seeds={seeds[0]}..{seeds[-1]}  E-model MOS (1-4.5), late packets counted as lost", ""]
    L.append("A  Best MOS per method, setting tuned with hindsight per call (Bpl=25.1), mean over seeds")
    L.append("  " + f"{'scenario':10s}" + "".join(f"{m:>11s}" for m in METHODS))
    for sc in SCENARIOS:
        L.append("  " + f"{sc:10s}" + "".join(
            f"{np.mean([best(sc, s, m, 25.1) for s in seeds]):11.3f}" for m in METHODS))

    L.append("")
    L.append(f"B  {CAND} minus best baseline (both tuned with hindsight), MOS, 95% CI over seeds")
    for bpl in BPLS:
        for sc in SCENARIOS:
            d = [best(sc, s, CAND, bpl) - max(best(sc, s, b, bpl) for b in BASELINES) for s in seeds]
            m, lo, hi = boot_ci(d, rng)
            L.append(f"  Bpl={bpl:<5} {sc:10s} {m:+.3f} [{lo:+.3f},{hi:+.3f}]")

    L.append("")
    L.append("C  One fixed setting for all calls (Bpl=25.1): MOS | loss% | burst ratio | mouth-to-ear ms")
    probes = [("Selector41", 100.0), ("Selector", 100.0), ("PatternAware", 0.01), ("SpikeAware", 0.02), ("Conformal", 0.02),
              ("HistogramPeak", 0.99), ("HistogramPeak", 0.98),
              ("Histogram", 0.99), ("Histogram", 0.98), ("Ewma", 4), ("Window", 0.99)]
    for name, param in probes:
        cells = []
        for sc in SCENARIOS:
            sel = [r for r in rows if r[0] == sc and r[2] == name and r[3] == param and r[4] == 25.1]
            q, ppl, br, ta = (np.mean([r[k] for r in sel]) for k in (5, 6, 7, 8))
            cells.append(f"{sc}: {q:.2f} | {ppl:.1f} | {br:.1f} | {ta:.0f}")
        L.append(f"  {name + ' ' + str(param):16s} " + "   ".join(cells))

    text = "\n".join(L)
    print(text)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"quality_seeds{a.seed_offset}.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
