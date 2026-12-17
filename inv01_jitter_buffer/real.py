"""Experiment 1d: buffers on REAL Wi-Fi traces, with an honest train/test split.

Protocol (fixed before running):
  1. Train: each method's single setting is chosen by its mean E-model MOS on
     the synthetic scenarios (seeds 0-4). No real data is used for tuning.
  2. Test: that one setting runs unchanged on every real trace, both
     directions (upload = sawtooth Wi-Fi stalls, download = calm).
Pass bar for v3 (PatternAware): mean MOS >= every baseline (Fixed, Ewma,
Histogram, HistogramPeak) on real upload AND real download, and its paired
gain over HistogramPeak (closest to WebRTC) has a 95% CI above 0 on upload.
Caveats: 7 traces, one Wi-Fi network, one location; E-model, not listening.

Usage: py real.py
"""
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "collector"))

from quality import BASELINES, METHODS, run_one as synth_one, score  # noqa: E402
from run import POLICIES, boot_ci, playout  # noqa: E402
from trace_io import load_trace  # noqa: E402
from traces import SCENARIOS  # noqa: E402

TRACE_DIR = os.path.join(HERE, "..", "collector", "traces")
CAND = os.environ.get("NRP_CAND", "Selector")
SKIP = ["wifi_20261217-001751.csv"]  # contains the server-handover gap


def real_one(job):
    path, direction = job
    s, a = load_trace(path, direction)
    out = {}
    for name, param, make in POLICIES:
        play = playout(make(), s, a, slew=2.0, cap=None)
        out[(name, param)] = score(s, a, play, 25.1)[0]
    return direction, os.path.basename(path), out


def main():
    files = [p for p in sorted(glob.glob(os.path.join(TRACE_DIR, "wifi*.csv")))
             if os.path.basename(p) not in SKIP]
    with Pool() as pool:
        synth = pool.map(synth_one, [(sc, sd) for sc in SCENARIOS for sd in range(5)])
        real = pool.map(real_one, [(f, d) for f in files for d in ("up", "down")])

    train = {}
    for rows in synth:
        for sc, sd, name, param, bpl, q, *_ in rows:
            if bpl == 25.1:
                train.setdefault((name, param), []).append(q)
    chosen = {m: max((k for k in train if k[0] == m), key=lambda k: np.mean(train[k])) for m in METHODS}

    rng = np.random.default_rng(0)
    L = [f"{len(files)} real traces: " + ", ".join(os.path.basename(f) for f in files), "",
         "Setting per method chosen on synthetic data only, then frozen:",
         "  " + "  ".join(f"{m}={chosen[m][1]}" for m in METHODS), ""]
    for direction in ("up", "down"):
        R = [r for r in real if r[0] == direction]
        mos = {m: np.array([r[2][chosen[m]] for r in R]) for m in METHODS}
        hind = {m: np.mean([max(v for k, v in r[2].items() if k[0] == m) for r in R]) for m in METHODS}
        L.append(f"{direction.upper()}LOAD  frozen-setting MOS (mean, min over traces)  |  best-in-hindsight MOS")
        for m in METHODS:
            L.append(f"  {m:14s} {mos[m].mean():.3f} (min {mos[m].min():.3f})  |  {hind[m]:.3f}")
        best_base = max(BASELINES, key=lambda b: mos[b].mean())
        for ref in sorted({best_base, "HistogramPeak", "Selector"} - {CAND}):
            m_, lo, hi = boot_ci(mos[CAND] - mos[ref], rng)
            L.append(f"  {CAND} - {ref}: {m_:+.3f} [{lo:+.3f},{hi:+.3f}]")
        L.append("")
    text = "\n".join(L)
    print(text)
    with open(os.path.join(HERE, "results", f"real_wifi_{CAND}_slew{os.environ.get('NRP_SLEW', '2')}.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
