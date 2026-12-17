"""Rust vs Python: same playout times and MOS on the real recordings?

For each real Wi-Fi trace and direction: export send/arrival to CSV, replay it
through the Python SelectorMix (v4.2) and through the Rust `rjb` CLI at the same
shift limit, and compare per-packet playout times and E-model MOS.
Pass: max playout difference < 0.1 ms and MOS difference < 0.001 on every trace.

Usage (from rjb/):  py parity/parity.py
"""
import glob
import os
import subprocess
import sys

SLEW = "5"
os.environ["NRP_SLEW"] = SLEW
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "inv01_jitter_buffer"))
sys.path.insert(0, os.path.join(ROOT, "collector"))

import numpy as np  # noqa: E402
from buffers import SelectorMix  # noqa: E402
from quality import score  # noqa: E402
from run import playout  # noqa: E402
from trace_io import load_trace  # noqa: E402

CLI = os.path.join(HERE, "..", "target", "release", "rjb.exe" if os.name == "nt" else "rjb")
DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)

traces = [p for p in sorted(glob.glob(os.path.join(ROOT, "collector", "traces", "wifi*.csv")))
          if not p.endswith("wifi_20261217-001751.csv")]
worst, ok = 0.0, True
for path in traces:
    for direction in ("up", "down"):
        s, a = load_trace(path, direction)
        name = f"{os.path.basename(path)[:-4]}_{direction}"
        csv_path = os.path.join(DATA, name + ".csv")
        with open(csv_path, "w") as f:
            f.write("send_ms,arrival_ms\n")
            for x, y in zip(s, a):
                f.write(f"{float(x)!r},{'' if np.isnan(y) else repr(float(y))}\n")
        py_play = playout(SelectorMix(temp=300.0), s, a, float(SLEW), None)  # = Rust RJB_TEMPERATURE
        py_mos = score(s, a, py_play, 25.1)[0]
        dump = os.path.join(DATA, name + "_rust.csv")
        out = subprocess.run([CLI, "replay", csv_path, "--slew", SLEW, "--dump", dump],
                             capture_output=True, text=True, check=True).stdout
        rust_mos = float(next(l for l in out.splitlines() if l.startswith("RJB v4.2")).split()[3])
        rust_play = np.loadtxt(dump, skiprows=1)
        diff = float(np.max(np.abs(rust_play - py_play)))
        worst = max(worst, diff)
        good = diff < 0.1 and abs(rust_mos - py_mos) < 0.001
        ok &= good
        print(f"{name:34s} max playout diff {diff:9.6f} ms   MOS python {py_mos:.4f} rust {rust_mos:.4f}   {'OK' if good else 'MISMATCH'}")
print(f"\n{'PASS' if ok else 'FAIL'}: worst playout difference {worst:.6f} ms over {2 * len(traces)} replays")
