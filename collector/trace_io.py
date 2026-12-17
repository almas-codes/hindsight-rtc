"""Load and summarise traces recorded by udp_probe.py.

load_trace returns (send_ms, arrival_ms) in the same form as the synthetic
traces in inv01_jitter_buffer/traces.py, so every experiment can run on it.

Usage: py trace_io.py traces/*.csv
"""
import csv
import glob
import sys

import numpy as np


def read(path):
    with open(path) as f:
        all_lines = f.readlines()
    meta = " ".join(ln[1:].strip() for ln in all_lines if ln.startswith("#"))
    rows = []
    for r in csv.DictReader(ln for ln in all_lines if not ln.startswith("#")):
        rows.append([float(r[k]) if r[k] else np.nan for k in ("client_tx_ms", "server_rx_ms", "client_rx_ms")])
    a = np.array(rows)
    return meta, a[:, 0], a[:, 1], a[:, 2]


def _remove_drift(t, d, win_ms=10_000):
    """Clock drift tilts the minimum delay over time; fit and remove that slope."""
    ok = ~np.isnan(d)
    centers, mins = [], []
    for start in np.arange(t[0], t[-1], win_ms):
        m = ok & (t >= start) & (t < start + win_ms)
        if m.sum() > 10:
            centers.append(start + win_ms / 2)
            mins.append(d[m].min())
    if len(centers) >= 3:
        slope = np.polyfit(centers, mins, 1)[0]
        d = d - slope * (t - t[0])
    return d


def load_trace(path, direction="up"):
    """direction: 'up' (client->server) or 'down' (server->client).

    One-way delays are offset so the minimum equals half the minimum RTT
    (the true split is unknowable without synchronised clocks).
    Note: 'down' packets leave when the upload packet arrived, so their send
    times inherit upload jitter.
    """
    _, ctx, srx, crx = read(path)
    if direction == "up":
        send, d = ctx, srx - ctx
    else:
        send, d = srx, crx - srx
    keep = ~np.isnan(send)
    send, d = send[keep], d[keep]
    d = _remove_drift(send, d)
    rtt_min = np.nanmin(crx - ctx)
    d = d - np.nanmin(d) + rtt_min / 2
    t0 = send[0]
    return send - t0, send - t0 + d


def summarise(path):
    meta, ctx, srx, crx = read(path)
    gaps = np.diff(ctx)
    out = [f"{path}\n  {meta}",
           f"  pacing: interval mean {gaps.mean():.2f} ms, p99 {np.percentile(gaps, 99):.2f} ms"]
    for direction in ("up", "down"):
        send, arr = load_trace(path, direction)
        d = arr - send
        lost = np.isnan(d)
        med = np.nanmedian(d)
        bad = lost | (d > med + 30)
        edges = np.diff(np.concatenate(([0], bad.astype(int), [0])))
        runs = (np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)) * 20
        buckets = [(0, 100), (100, 500), (500, 2000), (2000, np.inf)]
        spell = "  ".join(f"{lo}-{hi if np.isfinite(hi) else ''}ms: {int(((runs > lo) & (runs <= hi)).sum())} spells"
                          f" ({100 * runs[(runs > lo) & (runs <= hi)].sum() / max(runs.sum(), 1):.0f}% of bad time)"
                          for lo, hi in buckets)
        out.append(f"  {direction:4s} loss {100 * lost.mean():.2f}%  delay p50 {med:.1f}  p95 {np.nanpercentile(d, 95):.1f}"
                   f"  p99 {np.nanpercentile(d, 99):.1f}  max {np.nanmax(d):.0f} ms  |  bad (lost or +30ms): {100 * bad.mean():.2f}%")
        out.append(f"       bad spells: {spell}")
    return "\n".join(out)


if __name__ == "__main__":
    paths = [p for arg in sys.argv[1:] for p in glob.glob(arg)]
    for p in paths:
        print(summarise(p))
