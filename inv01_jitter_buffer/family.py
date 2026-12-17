"""Experiment 1e: does v3 hold up across a FAMILY of networks built from the
stall pattern measured on real Wi-Fi (laptop -> router hop)?

Measured pattern: during an "episode", the link freezes every ~P ms; packets
sent during a freeze of H ms are released together when it ends (delay jumps
by ~H, then drains 20 ms per packet). Episodes come and go.
The generator varies:
  P (stall period)      100 / 200 / 400 ms
  H (stall length)      60 / 140 / 280 ms
  duty (episode share)  15% (as measured) / 40% / 100% of the time
  mobile spikes         off / on (handover-style spikes on top)
= 54 network variants x 3 seeds, 3 minutes each.

Protocol: each method keeps the single setting chosen on the ORIGINAL
synthetic scenarios (same frozen settings as real.py); nothing is tuned here.
Questions: in what share of variants is v3 the best or within 0.02 MOS of
the best? Where does it lose, and by how much?

Usage: py family.py [--check]   (--check: compare generator with real traces)
"""
import argparse
import glob
import os
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "collector"))

from quality import METHODS, run_one as synth_one, score  # noqa: E402
from run import POLICIES, playout  # noqa: E402
from traces import PKT_MS, SCENARIOS, _gilbert_loss, _spikes  # noqa: E402

SECONDS = 180
PERIODS, HEIGHTS, DUTIES, MOBILE = [100, 200, 400], [60, 140, 280], [0.15, 0.4, 1.0], [False, True]


def stall_trace(period, height, duty, mobile, seed, seconds=SECONDS):
    rng = np.random.default_rng(seed)
    n = int(seconds * 1000 / PKT_MS)
    send = np.arange(n) * PKT_MS
    d = 100 + rng.gamma(2.0, 1.5, n)
    # episodes: on/off with mean on-length 6 s, share of time on = duty
    on = np.ones(n, dtype=bool)
    if duty < 1:
        mean_on = 6000.0
        mean_off = mean_on * (1 - duty) / duty
        t, state, on[:] = 0.0, rng.random() < duty, False
        while t < seconds * 1000:
            length = rng.exponential(mean_on if state else mean_off)
            if state:
                on[(send >= t) & (send < t + length)] = True
            t, state = t + length, not state
    # freezes every ~period ms while an episode is on
    t = rng.uniform(0, period)
    end = seconds * 1000
    while t < end:
        k = int(t / PKT_MS)
        if k < n and on[k]:
            h = height * rng.uniform(0.7, 1.3)
            m = (send >= t) & (send < t + h)
            d[m] = np.maximum(d[m], t + h - send[m] + 100)
        t += period * rng.uniform(0.9, 1.1)
    if mobile:
        d += _spikes(rng, n, 0.002, 60, 250)
    arrival = send + d
    arrival[_gilbert_loss(rng, n, 0.003, 0.3, 0.5)] = np.nan
    return send, arrival


def frozen_settings():
    with Pool() as pool:
        synth = pool.map(synth_one, [(sc, sd) for sc in SCENARIOS for sd in range(5)])
    train = {}
    for rows in synth:
        for sc, sd, name, param, bpl, q, *_ in rows:
            if bpl == 25.1:
                train.setdefault((name, param), []).append(q)
    return {m: max((k for k in train if k[0] == m), key=lambda k: np.mean(train[k])) for m in METHODS}


def eval_one(job):
    (p, h, duty, mob, seed), chosen = job
    s, a = stall_trace(p, h, duty, mob, seed)
    make = {(n, prm): mk for n, prm, mk in POLICIES}
    return (p, h, duty, mob), {m: score(s, a, playout(make[k](), s, a, 2.0, None), 25.1)[0]
                               for m, k in chosen.items()}


def check():
    sys.path.insert(0, os.path.join(HERE, "..", "collector"))
    from trace_io import load_trace

    def stats(s, a):
        d = a - s
        bad = np.nan_to_num(d > np.nanmedian(d) + 30, nan=1).astype(float)
        b = bad - bad.mean()
        ac = np.correlate(b, b, "full")[len(b) - 1:]
        ac /= ac[0]
        lag = np.argmax(ac[5:100]) + 5
        return f"bad {100 * bad.mean():4.1f}%  p99 {np.nanpercentile(d, 99) - np.nanmin(d):4.0f} ms above min  period {lag * 20} ms r={ac[lag]:.2f}"
    for f in sorted(glob.glob(os.path.join(HERE, "..", "collector", "traces", "wifi_*.csv")))[1:]:
        print("real   ", os.path.basename(f)[:24], stats(*load_trace(f, "up")))
    for duty in (0.4, 1.0):
        print(f"model   P=200 H=140 duty={duty}     ", stats(*stall_trace(200, 140, duty, False, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check()
    chosen = frozen_settings()
    jobs = [((p, h, du, mo, sd), chosen) for p, h, du, mo in product(PERIODS, HEIGHTS, DUTIES, MOBILE) for sd in range(3)]
    with Pool() as pool:
        res = pool.map(eval_one, jobs)
    by = {}
    for key, mos in res:
        for m, v in mos.items():
            by.setdefault(key, {}).setdefault(m, []).append(v)
    base = ["Fixed", "Ewma", "Histogram", "HistogramPeak", "Window"]
    CAND = os.environ.get("NRP_CAND", "Selector")
    L = ["Frozen settings: " + "  ".join(f"{m}={chosen[m][1]}" for m in METHODS), "",
         f"{'P':>4} {'H':>4} {'duty':>5} {'mob':>4} | " + " ".join(f"{m[:9]:>9}" for m in METHODS) + " | v4-bestbase  v4 rank"]
    wins = near = 0
    diffs = []
    for key in sorted(by):
        mean = {m: np.mean(v) for m, v in by[key].items()}
        bb = max(mean[b] for b in base)
        rank = 1 + sum(mean[m] > mean[CAND] for m in METHODS)
        diff = mean[CAND] - bb
        diffs.append((diff, key))
        wins += diff >= 0
        near += diff >= -0.02
        L.append(f"{key[0]:4d} {key[1]:4d} {key[2]:5.1f} {str(key[3])[0]:>4} | "
                 + " ".join(f"{mean[m]:9.3f}" for m in METHODS) + f" | {diff:+.3f}        {rank}")
    d = np.array([x for x, _ in diffs])
    L += ["", f"v4 >= best baseline in {wins}/{len(by)} variants, within 0.02 in {near}/{len(by)}; "
          f"mean diff {d.mean():+.3f}, worst {d.min():+.3f} at P,H,duty,mobile={min(diffs)[1]}, best {d.max():+.3f} at {max(diffs)[1]}"]
    text = "\n".join(L)
    print(text)
    with open(os.path.join(HERE, "results", f"family_{os.environ.get('NRP_CAND', 'Selector')}_slew{os.environ.get('NRP_SLEW', '2')}.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
