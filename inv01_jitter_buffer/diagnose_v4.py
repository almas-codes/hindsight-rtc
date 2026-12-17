"""Why does v4 (Selector) lose where it loses? Splits its shortfall into parts.

For each case:
  actual    MOS of v4 as run (real offset may only move 2 ms/packet)
  virtual   MOS if playback had followed the chosen expert's offsets exactly
            -> actual vs virtual  = cost of SWITCHING LAG            (cause 1)
  best      MOS of the best single expert in hindsight
            -> virtual vs best    = cost of PICKING the wrong expert
  memory    actual MOS with score memory ~2 s / 5 s / 10 s (default) / 20 s (cause 2)
  cost-pick MOS of the expert v4's simplified cost ranks best over the
            whole call -> best vs cost-pick = SCORE MISMATCH           (cause 3)
Cases: the 7 real upload traces and the 4 worst stall variants (3 seeds each).

Usage: py diagnose_v4.py
"""
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "collector"))

from buffers import Selector, Selector41, _idd  # noqa: E402
from family import stall_trace  # noqa: E402
from quality import score  # noqa: E402
from run import WARMUP_S, playout  # noqa: E402
from trace_io import load_trace  # noqa: E402
from traces import PKT_MS  # noqa: E402

DECAYS = [0.99, 0.996, 0.998, 0.999]  # ~2 s, 5 s, 10 s (default), 20 s memory
V41 = "--v41" in sys.argv
WORST = [(100, 280, 0.4, True), (200, 280, 0.4, False), (100, 140, 0.4, True), (200, 60, 0.4, True)]


def mos(s, a, play):
    return score(s, a, play, 25.1)[0]


def case(job):
    kind, arg = job
    s, a = load_trace(arg, "up") if kind == "real" else stall_trace(*arg)
    sel = Selector41() if V41 else Selector()
    actual = mos(s, a, playout(sel, s, a, 2.0, None))
    trail = np.array(sel.trail)                     # experts x packets
    ch = np.array(sel.choice)
    virtual = mos(s, a, s + trail[ch, np.arange(len(s))])
    alone = np.array([mos(s, a, s + trail[e]) for e in range(len(trail))])
    m = np.arange(len(s)) >= WARMUP_S * 1000 / PKT_MS
    d = a - s
    late = (~np.isnan(d))[None, :] & (np.nan_to_num(d, nan=-1)[None, :] > trail)
    cost = (late[:, m] * Selector.LATE_COST).sum(1) + np.vectorize(_idd)(trail[:, m] + Selector.OTHER_MS).sum(1)
    mem = [mos(s, a, playout((Selector41 if V41 else Selector)(decay=dc), s, a, 2.0, None)) for dc in DECAYS]
    switches = int((np.diff(ch) != 0).sum())
    names = [type(x).__name__ for x in sel.experts]
    return kind, dict(actual=actual, virtual=virtual, best=alone.max(), cost_pick=alone[np.argmin(cost)],
                      mem=mem, switches=switches, best_name=names[int(alone.argmax())],
                      cost_name=names[int(np.argmin(cost))])


def main():
    real = [p for p in sorted(glob.glob(os.path.join(HERE, "..", "collector", "traces", "wifi*.csv")))
            if not p.endswith("wifi_20261217-001751.csv")]
    jobs = [("real", p) for p in real] + [("worst", w + (sd,)) for w in WORST for sd in range(3)]
    with Pool() as pool:
        res = pool.map(case, jobs)
    L = []
    for kind in ("real", "worst"):
        R = [r for k, r in res if k == kind]
        g = lambda key: np.mean([r[key] for r in R])
        mem = np.mean([r["mem"] for r in R], axis=0)
        L += [f"{'REAL UPLOAD' if kind == 'real' else 'WORST STALL VARIANTS'} ({len(R)} cases)",
              f"  actual v4            {g('actual'):.3f}",
              f"  virtual (no lag)     {g('virtual'):.3f}   -> switching lag costs        {g('virtual') - g('actual'):+.3f}",
              f"  best single expert   {g('best'):.3f}   -> picking costs              {g('best') - g('virtual'):+.3f}",
              f"  cost-ranked expert   {g('cost_pick'):.3f}   -> score mismatch costs       {g('best') - g('cost_pick'):+.3f}",
              f"  memory 2s/5s/10s/20s " + " / ".join(f"{x:.3f}" for x in mem),
              f"  switches per call    {g('switches'):.0f}",
              "  best expert per case: " + ", ".join(r["best_name"] for r in R),
              "  cost-ranked per case: " + ", ".join(r["cost_name"] for r in R), ""]
    text = "\n".join(L)
    print(text)
    with open(os.path.join(HERE, "results", "diagnose_v41.txt" if V41 else "diagnose_v4.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
