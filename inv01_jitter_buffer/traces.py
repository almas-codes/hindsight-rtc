"""Synthetic one-way delay traces for a 20 ms audio stream.

Each trace returns (send_ms, arrival_ms) arrays; arrival is NaN for lost packets.
Scenarios model effects real calls see. They are synthetic, not measured:
replace with real captures (Stage 2) before trusting any conclusion.
"""
import numpy as np

PKT_MS = 20.0  # one Opus frame per packet


def _gilbert_loss(rng, n, p_good_to_bad, p_bad_to_good, loss_in_bad):
    lost = np.zeros(n, dtype=bool)
    bad = False
    for i in range(n):
        bad = (rng.random() >= p_bad_to_good) if bad else (rng.random() < p_good_to_bad)
        if bad and rng.random() < loss_in_bad:
            lost[i] = True
    return lost


def _spikes(rng, n, rate_per_pkt, height_lo, height_hi):
    """Wi-Fi style delay spikes: delay jumps, then queued packets drain at line rate."""
    extra = np.zeros(n)
    i = 0
    while i < n:
        if rng.random() < rate_per_pkt:
            h = rng.uniform(height_lo, height_hi)
            k = i
            while h > 0 and k < n:
                extra[k] = max(extra[k], h)
                h -= PKT_MS  # backlog drains one packet interval per packet
                k += 1
            i = k
        i += 1
    return extra


def _ar1(rng, n, phi, sigma):
    x = np.zeros(n)
    e = rng.normal(0, sigma, n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def make_trace(scenario, seed, seconds=180):
    rng = np.random.default_rng(seed)
    n = int(seconds * 1000 / PKT_MS)
    send = np.arange(n) * PKT_MS
    base = 40.0
    jitter = rng.gamma(2.0, 1.5, n)  # small per-packet jitter, mean 3 ms
    d = np.full(n, base) + jitter
    lost = _gilbert_loss(rng, n, 0.005, 0.3, 0.5)

    if scenario == "wifi":
        d += _spikes(rng, n, 0.004, 40, 160)
    elif scenario == "congested":
        # bufferbloat episodes: queue builds and drains slowly
        q = np.clip(_ar1(rng, n, 0.995, 3.0), 0, None)
        d += q
    elif scenario == "mobile":
        # handovers: base delay steps every ~30 s, each with a spike
        steps = np.zeros(n)
        level = 0.0
        for i in range(n):
            if rng.random() < 1 / 1500:
                level = rng.uniform(-10, 60)
                steps[i:] = level
        d += steps + _spikes(rng, n, 0.002, 60, 250) + rng.gamma(2.0, 4.0, n)
    elif scenario == "vpn":
        # periodic tunnel stalls (e.g. rekey / CPU), packets held until stall ends
        d += _spikes(rng, n, 0.001, 30, 80)
        period = int(rng.uniform(20, 40) * 1000 / PKT_MS)
        for start in range(rng.integers(0, period), n, period):
            stall_end = send[start] + rng.uniform(100, 200)
            k = start
            while k < n and send[k] < stall_end:
                d[k] = max(d[k], stall_end - send[k] + base)
                k += 1
    else:
        raise ValueError(scenario)

    arrival = send + d
    arrival[lost] = np.nan
    return send, arrival


SCENARIOS = ["wifi", "congested", "mobile", "vpn"]
