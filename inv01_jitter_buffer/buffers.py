"""Jitter buffer policies. Each proposes a playout offset (ms after send time).

All policies see the same causal information: delays of packets that have
already arrived, and whether each arrived after its scheduled playout time.

Baselines:
  Fixed      - running minimum delay + fixed margin
  Ewma       - classic mean + k * mean deviation (Ramjee et al. 1994, alg. 1)
  Histogram  - forgetting-factor delay histogram, play at quantile q (NetEQ-like)
  Window     - plain sliding-window quantile (ablation: Conformal with gamma=0)
Invention #1:
  Conformal  - sliding-window quantile whose level is steered by adaptive
               conformal inference (Gibbs & Candes 2021) toward a target late rate.
"""
import bisect
import os
from collections import deque

import numpy as np


class Fixed:
    def __init__(self, margin):
        self.margin = margin
        self.min_d = None

    def on_arrival(self, delay, late):
        self.min_d = delay if self.min_d is None else min(self.min_d, delay)

    def propose(self):
        return None if self.min_d is None else self.min_d + self.margin


class Ewma:
    def __init__(self, k, a=0.998):
        self.k, self.a = k, a
        self.d = None
        self.v = 0.0

    def on_arrival(self, delay, late):
        if self.d is None:
            self.d = delay
            return
        self.d = self.a * self.d + (1 - self.a) * delay
        self.v = self.a * self.v + (1 - self.a) * abs(self.d - delay)

    def propose(self):
        return None if self.d is None else self.d + self.k * self.v


class Histogram:
    BIN_MS, N_BINS = 1.0, 2000

    def __init__(self, q, forget=0.997):
        self.q, self.f = q, forget
        self.h = np.zeros(self.N_BINS)
        self.w = 1.0  # growing weight implements exponential forgetting cheaply
        self.any = False

    def on_arrival(self, delay, late):
        b = min(int(delay / self.BIN_MS), self.N_BINS - 1)
        self.w /= self.f
        self.h[b] += self.w
        if self.w > 1e100:
            self.h /= self.w
            self.w = 1.0
        self.any = True

    def propose(self):
        if not self.any:
            return None
        c = np.cumsum(self.h)
        b = int(np.searchsorted(c, self.q * c[-1]))
        return (b + 1) * self.BIN_MS


class Conformal:
    """Adaptive conformal playout. gamma=0 gives the plain Window baseline."""

    def __init__(self, alpha, gamma=0.005, window=500, overshoot_ms=20.0):
        self.alpha, self.gamma = alpha, gamma
        self.alpha_t = alpha
        self.window = window
        self.over = overshoot_ms
        self.buf = deque()
        self.sorted = []

    def on_arrival(self, delay, late):
        self.buf.append(delay)
        bisect.insort(self.sorted, delay)
        if len(self.buf) > self.window:
            old = self.buf.popleft()
            del self.sorted[bisect.bisect_left(self.sorted, old)]
        if late is not None:
            self.alpha_t += self.gamma * (self.alpha - (1.0 if late else 0.0))

    def propose(self):
        s = self.sorted
        if not s:
            return None
        if self.alpha_t <= 0:
            return s[-1] + self.over  # "infinite" quantile: cover everything seen
        if self.alpha_t >= 1:
            return s[0]
        idx = min(len(s) - 1, int(np.ceil((1 - self.alpha_t) * len(s))) - 1)
        return s[max(idx, 0)]


class SpikeAware(Conformal):
    """v2: the conformal guarantee covers ordinary jitter only.

    A delay spike (sudden jump that then drains, e.g. Wi-Fi retry burst or a
    tunnel stall) is detected on arrival. Spike packets are kept out of the
    quantile window and out of the conformal feedback, so one burst does not
    inflate the buffer for the whole call; they are left to audio concealment.
    A jump that stays high longer than max_len packets is a level shift
    (e.g. handover) and is treated as normal data again.
    Parameters were fixed before testing, not tuned on results.
    Closest known work: NetEQ's delay peak detector (it raises the target when
    peaks repeat; this does the opposite for isolated peaks).
    """

    def __init__(self, alpha, jump_min=25.0, jump_k=3.0, max_len=15, **kw):
        super().__init__(alpha, **kw)
        self.jump_min, self.jump_k, self.max_len = jump_min, jump_k, max_len
        self.in_spike, self.spike_len, self.thr = False, 0, jump_min
        self.held, self.cooldown = [], 0
        self.n_norm = self.n_norm_late = 0

    def _quant(self, q):
        s = self.sorted
        return s[min(len(s) - 1, int(q * len(s)))]

    def on_arrival(self, delay, late):
        if self.cooldown > 0:
            self.cooldown -= 1
        elif len(self.sorted) >= 50:
            med = self._quant(0.5)
            if not self.in_spike:
                self.thr = max(self.jump_min, self.jump_k * (self._quant(0.9) - med))
                if delay > med + self.thr:
                    self.in_spike, self.spike_len, self.held = True, 0, []
            if self.in_spike:
                self.spike_len += 1
                if delay <= med + self.thr / 2:
                    self.in_spike = False  # spike drained
                elif self.spike_len > self.max_len:
                    # level shift, not a spike: give the held samples back
                    self.in_spike, self.cooldown = False, 4 * self.max_len
                    for d, l in self.held:
                        self._accept(d, l)
                else:
                    self.held.append((delay, late))
                    return  # spike sample: excluded from window and feedback
        self._accept(delay, late)

    def _accept(self, delay, late):
        if late is not None:
            self.n_norm += 1
            self.n_norm_late += bool(late)
        super().on_arrival(delay, late)

    def reset_counters(self):
        self.n_norm = self.n_norm_late = 0


class HistogramPeak(Histogram):
    """Baseline closer to WebRTC NetEQ: histogram target plus a delay-peak detector.

    NetEQ raises its target to the peak height when delay peaks keep recurring
    (approximation of its DelayPeakDetector; not the real code).
    """

    def __init__(self, q, peak_ms=20.0, window=500, min_peaks=2):
        super().__init__(q)
        self.peak_ms, self.window, self.min_peaks = peak_ms, window, min_peaks
        self.n, self.peaks = 0, deque()

    def on_arrival(self, delay, late):
        base = Histogram.propose(self)
        super().on_arrival(delay, late)
        self.n += 1
        if base is not None and delay > base + self.peak_ms:
            self.peaks.append((self.n, delay))
        while self.peaks and self.peaks[0][0] < self.n - self.window:
            self.peaks.popleft()

    def propose(self):
        t = super().propose()
        if t is not None and len(self.peaks) >= self.min_peaks:
            t = max(t, max(h for _, h in self.peaks))
        return t


class PatternAware:
    """v3: pick the strategy from the stall pattern currently seen.

    Isolated spikes  -> v2 (SpikeAware): ignore them, keep delay low.
    Recurring stalls -> v1 (Conformal on all samples): cover them, keep the
                        late rate at its target.
    'Recurring' = at least `min_spikes` spike onsets within the last
    `episode_pkts` arrivals (default 5 s). Both estimators learn all the time,
    so switching needs no warm-up. Parameters fixed before testing.
    Closest known work: NetEQ's peak detector (switches to covering peak
    height); difference here is the calibrated late-rate target in both modes.
    """

    def __init__(self, alpha, episode_pkts=250, min_spikes=2):
        self.calm = SpikeAware(alpha)
        self.full = Conformal(alpha)
        self.episode, self.min_spikes = episode_pkts, min_spikes
        self.n, self.starts = 0, deque()

    def on_arrival(self, delay, late):
        was = self.calm.in_spike
        self.calm.on_arrival(delay, late)
        self.full.on_arrival(delay, late)
        self.n += 1
        if self.calm.in_spike and not was:
            self.starts.append(self.n)
        while self.starts and self.starts[0] < self.n - self.episode:
            self.starts.popleft()

    def propose(self):
        if len(self.starts) >= self.min_spikes:
            return self.full.propose()
        return self.calm.propose()


def Window(q, window=500):
    return Conformal(alpha=1 - q, gamma=0.0, window=window)


def _idd(ta):
    """ITU-T G.107 delay impairment for mouth-to-ear delay ta (ms)."""
    if ta <= 100:
        return 0.0
    x = np.log10(ta / 100) / np.log10(2)
    return 25 * ((1 + x**6) ** (1 / 6) - 3 * (1 + (x / 3) ** 6) ** (1 / 6) + 2)


class Selector:
    """v4: counterfactual expert selection.

    Key property: a jitter buffer's choice never changes when packets arrive.
    So the receiver can replay every candidate buffer on the exact same
    arrivals, each as if it were in control (its own offsets, slew limit and
    late feedback), and know precisely how each would have done. No guessing
    and no exploration cost, unlike typical adaptive or learning schemes.

    Each expert is scored per packet with a linearised E-model cost:
      late packet: 95/Bpl R-points per 1% of packets  (Bpl = 25.1)
      delay:       Idd(offset + other_ms)
    Scores decay with factor `decay` per packet (~10 s memory). Control moves
    to a challenger only if its score beats the current one by `margin`.
    Assumes the receiver knows one-way delay (in practice: RTT/2 estimate).
    Parameters fixed before testing.
    """

    wants_index = True
    LATE_COST = 95 / 25.1 * 100
    OTHER_MS = 40.0

    def __init__(self, margin=100.0, decay=0.998, slew=None, experts=None):
        self.experts = experts or default_experts()
        self.margin, self.decay = margin, decay
        self.slew = slew if slew is not None else float(os.environ.get("NRP_SLEW", 2.0))
        k = len(self.experts)
        self.prev = [80.0] * k
        self.offsets = [dict() for _ in range(k)]
        self.score = np.zeros(k)
        self.cur, self.i = 0, 0
        self.trail = [[] for _ in range(k)]  # each expert's offsets, for diagnosis
        self.choice = []                       # expert in control per packet

    def on_arrival(self, delay, late, index=None):
        for e, ex in enumerate(self.experts):
            off = self.offsets[e].pop(index, None)
            v_late = None if off is None else delay > off
            ex.on_arrival(delay, v_late)
            if v_late:
                self.score[e] += self.LATE_COST

    def propose(self):
        self.score *= self.decay
        for e, ex in enumerate(self.experts):
            p = ex.propose()
            off = self.prev[e] if p is None else min(max(p, self.prev[e] - self.slew), self.prev[e] + self.slew)
            self.prev[e] = off
            self.offsets[e][self.i] = off
            self.trail[e].append(off)
            self.score[e] += _idd(off + self.OTHER_MS)
            if len(self.offsets[e]) > 3000:  # forget packets that never arrived
                self.offsets[e].pop(next(iter(self.offsets[e])))
        best = int(np.argmin(self.score))
        if self.score[best] + self.margin < self.score[self.cur]:
            self.cur = best
        self.choice.append(self.cur)
        self.i += 1
        return self.prev[self.cur]


class Selector41(Selector):
    """v4.1: v4 without switching lag.

    v4's diagnosis: picking was good, but after a switch the real playout
    offset may move only `slew` ms per packet, so it spent seconds between
    buffers. v4.1 tracks the real offset and switches to a better expert only
      - at a crossing: the expert's offset is within `cross_ms` of the real one
        (switch is free), or
      - when the expert's lead exceeds margin + kappa * distance
        (worth paying the catch-up).
    Memory shortened to ~2 s (decay 0.99), which the diagnosis favoured.
    Parameters fixed before testing.
    """

    def __init__(self, margin=100.0, decay=0.99, cross_ms=5.0, kappa=20.0, **kw):
        super().__init__(margin=margin, decay=decay, **kw)
        self.cross_ms, self.kappa = cross_ms, kappa
        self.real = 80.0

    def propose(self):
        self.score *= self.decay
        for e, ex in enumerate(self.experts):
            p = ex.propose()
            off = self.prev[e] if p is None else min(max(p, self.prev[e] - self.slew), self.prev[e] + self.slew)
            self.prev[e] = off
            self.offsets[e][self.i] = off
            self.trail[e].append(off)
            self.score[e] += _idd(off + self.OTHER_MS)
            if len(self.offsets[e]) > 3000:
                self.offsets[e].pop(next(iter(self.offsets[e])))
        dist = np.abs(np.array(self.prev) - self.real)
        lead = self.score[self.cur] - self.score
        ok = ((dist <= self.cross_ms) & (lead > self.margin)) | (lead > self.margin + self.kappa * dist)
        if ok.any():
            cands = np.flatnonzero(ok)
            self.cur = int(cands[np.argmin(self.score[cands])])
        target = self.prev[self.cur]
        self.real = min(max(target, self.real - self.slew), self.real + self.slew)
        self.choice.append(self.cur)
        self.i += 1
        return target


class SelectorMix(Selector):
    """v4.2: blend instead of switch.

    v4 lost 0.13-0.19 MOS catching up after hard switches; v4.1's switch
    restrictions left it stuck. v4.2 never switches: playback offset is the
    weighted average of all experts' offsets, with weights
        w_e ~ exp(-(score_e - min score) / temp)
    (exponentially weighted forecaster, the standard "Hedge"-style mixture).
    As scores shift, weights - and so the offset - move gradually; the
    playout slew limit then rarely binds. temp = 100 (the same scale as v4's
    switch margin). Parameters fixed before testing.
    """

    def __init__(self, temp=100.0, **kw):
        super().__init__(**kw)
        self.temp = temp

    def propose(self):
        super().propose()  # updates every expert, its virtual offset and score
        z = -(self.score - self.score.min()) / self.temp
        w = np.exp(z)
        w /= w.sum()
        self.cur = int(np.argmax(w))
        return float(np.dot(w, self.prev))


def default_experts():
    return [Fixed(120), Ewma(8), Ewma(4), Histogram(0.995), Histogram(0.98), HistogramPeak(0.995),
            Window(0.999), Window(0.99), Conformal(0.002), Conformal(0.02), SpikeAware(0.002),
            PatternAware(0.002)]
