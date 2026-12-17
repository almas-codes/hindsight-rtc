//! Candidate jitter buffers ("experts"). Direct port of inv01_jitter_buffer/buffers.py.
//!
//! Every expert proposes a playout offset in ms after the packet's send time and
//! learns from arrivals: the packet's one-way delay and, when known, whether it
//! arrived after the offset this expert chose for it.

use std::collections::VecDeque;

pub trait Policy {
    fn on_arrival(&mut self, delay: f64, late: Option<bool>);
    fn propose(&mut self) -> Option<f64>;
}

/// Running minimum delay plus a fixed margin.
pub struct Fixed {
    margin: f64,
    min_d: Option<f64>,
}

impl Fixed {
    pub fn new(margin: f64) -> Self {
        Self { margin, min_d: None }
    }
}

impl Policy for Fixed {
    fn on_arrival(&mut self, delay: f64, _late: Option<bool>) {
        self.min_d = Some(match self.min_d {
            None => delay,
            Some(m) => m.min(delay),
        });
    }
    fn propose(&mut self) -> Option<f64> {
        self.min_d.map(|m| m + self.margin)
    }
}

/// Classic mean + k * mean deviation (Ramjee et al. 1994, algorithm 1).
pub struct Ewma {
    k: f64,
    a: f64,
    d: Option<f64>,
    v: f64,
}

impl Ewma {
    pub fn new(k: f64) -> Self {
        Self { k, a: 0.998, d: None, v: 0.0 }
    }
}

impl Policy for Ewma {
    fn on_arrival(&mut self, delay: f64, _late: Option<bool>) {
        match self.d {
            None => self.d = Some(delay),
            Some(d) => {
                let dn = self.a * d + (1.0 - self.a) * delay;
                self.d = Some(dn);
                self.v = self.a * self.v + (1.0 - self.a) * (dn - delay).abs();
            }
        }
    }
    fn propose(&mut self) -> Option<f64> {
        self.d.map(|d| d + self.k * self.v)
    }
}

const BIN_MS: f64 = 1.0;
const N_BINS: usize = 2000;

/// Forgetting-factor delay histogram, play at quantile q (NetEQ-like).
pub struct Histogram {
    q: f64,
    f: f64,
    h: Vec<f64>,
    w: f64,
    any: bool,
}

impl Histogram {
    pub fn new(q: f64) -> Self {
        Self { q, f: 0.997, h: vec![0.0; N_BINS], w: 1.0, any: false }
    }
}

impl Policy for Histogram {
    fn on_arrival(&mut self, delay: f64, _late: Option<bool>) {
        let b = ((delay / BIN_MS) as i64).clamp(0, N_BINS as i64 - 1) as usize;
        self.w /= self.f;
        self.h[b] += self.w;
        if self.w > 1e100 {
            let w = self.w;
            self.h.iter_mut().for_each(|x| *x /= w);
            self.w = 1.0;
        }
        self.any = true;
    }
    fn propose(&mut self) -> Option<f64> {
        if !self.any {
            return None;
        }
        let mut c = 0.0;
        let total: f64 = {
            let mut s = 0.0;
            for x in &self.h {
                s += x;
            }
            s
        };
        let target = self.q * total;
        for (i, x) in self.h.iter().enumerate() {
            c += x;
            if c >= target {
                return Some((i + 1) as f64 * BIN_MS);
            }
        }
        Some(N_BINS as f64 * BIN_MS)
    }
}

/// Histogram plus a recurring-peak detector (approximation of WebRTC NetEQ's).
pub struct HistogramPeak {
    hist: Histogram,
    peak_ms: f64,
    window: i64,
    min_peaks: usize,
    n: i64,
    peaks: VecDeque<(i64, f64)>,
}

impl HistogramPeak {
    pub fn new(q: f64) -> Self {
        Self { hist: Histogram::new(q), peak_ms: 20.0, window: 500, min_peaks: 2, n: 0, peaks: VecDeque::new() }
    }
}

impl Policy for HistogramPeak {
    fn on_arrival(&mut self, delay: f64, late: Option<bool>) {
        let base = self.hist.propose();
        self.hist.on_arrival(delay, late);
        self.n += 1;
        if let Some(b) = base {
            if delay > b + self.peak_ms {
                self.peaks.push_back((self.n, delay));
            }
        }
        while let Some(&(k, _)) = self.peaks.front() {
            if k < self.n - self.window {
                self.peaks.pop_front();
            } else {
                break;
            }
        }
    }
    fn propose(&mut self) -> Option<f64> {
        let t = self.hist.propose()?;
        if self.peaks.len() >= self.min_peaks {
            let m = self.peaks.iter().map(|&(_, h)| h).fold(f64::NEG_INFINITY, f64::max);
            return Some(t.max(m));
        }
        Some(t)
    }
}

/// Sliding-window quantile whose level is steered by adaptive conformal
/// inference toward a target late rate. gamma = 0 gives the plain Window buffer.
pub struct Conformal {
    alpha: f64,
    gamma: f64,
    alpha_t: f64,
    window: usize,
    over: f64,
    buf: VecDeque<f64>,
    pub(crate) sorted: Vec<f64>,
}

impl Conformal {
    pub fn new(alpha: f64) -> Self {
        Self::with(alpha, 0.005, 500)
    }
    pub fn window(q: f64) -> Self {
        Self::with(1.0 - q, 0.0, 500)
    }
    pub fn with(alpha: f64, gamma: f64, window: usize) -> Self {
        Self { alpha, gamma, alpha_t: alpha, window, over: 20.0, buf: VecDeque::new(), sorted: Vec::new() }
    }
}

impl Policy for Conformal {
    fn on_arrival(&mut self, delay: f64, late: Option<bool>) {
        self.buf.push_back(delay);
        let pos = self.sorted.partition_point(|&x| x <= delay); // bisect.insort (right)
        self.sorted.insert(pos, delay);
        if self.buf.len() > self.window {
            let old = self.buf.pop_front().unwrap();
            let pos = self.sorted.partition_point(|&x| x < old); // bisect_left
            self.sorted.remove(pos);
        }
        if let Some(l) = late {
            self.alpha_t += self.gamma * (self.alpha - if l { 1.0 } else { 0.0 });
        }
    }
    fn propose(&mut self) -> Option<f64> {
        let s = &self.sorted;
        if s.is_empty() {
            return None;
        }
        if self.alpha_t <= 0.0 {
            return Some(s[s.len() - 1] + self.over);
        }
        if self.alpha_t >= 1.0 {
            return Some(s[0]);
        }
        let n = s.len() as i64;
        let idx = (((1.0 - self.alpha_t) * n as f64).ceil() as i64 - 1).min(n - 1).max(0);
        Some(s[idx as usize])
    }
}

/// v2: conformal guarantee for ordinary jitter only; isolated spikes are skipped.
pub struct SpikeAware {
    conf: Conformal,
    jump_min: f64,
    jump_k: f64,
    max_len: usize,
    pub(crate) in_spike: bool,
    spike_len: usize,
    thr: f64,
    held: Vec<(f64, Option<bool>)>,
    cooldown: usize,
}

impl SpikeAware {
    pub fn new(alpha: f64) -> Self {
        Self {
            conf: Conformal::new(alpha),
            jump_min: 25.0,
            jump_k: 3.0,
            max_len: 15,
            in_spike: false,
            spike_len: 0,
            thr: 25.0,
            held: Vec::new(),
            cooldown: 0,
        }
    }
    fn quant(&self, q: f64) -> f64 {
        let s = &self.conf.sorted;
        s[((q * s.len() as f64) as usize).min(s.len() - 1)]
    }
}

impl Policy for SpikeAware {
    fn on_arrival(&mut self, delay: f64, late: Option<bool>) {
        if self.cooldown > 0 {
            self.cooldown -= 1;
        } else if self.conf.sorted.len() >= 50 {
            let med = self.quant(0.5);
            if !self.in_spike {
                self.thr = self.jump_min.max(self.jump_k * (self.quant(0.9) - med));
                if delay > med + self.thr {
                    self.in_spike = true;
                    self.spike_len = 0;
                    self.held.clear();
                }
            }
            if self.in_spike {
                self.spike_len += 1;
                if delay <= med + self.thr / 2.0 {
                    self.in_spike = false;
                } else if self.spike_len > self.max_len {
                    self.in_spike = false;
                    self.cooldown = 4 * self.max_len;
                    for (d, l) in std::mem::take(&mut self.held) {
                        self.conf.on_arrival(d, l);
                    }
                } else {
                    self.held.push((delay, late));
                    return;
                }
            }
        }
        self.conf.on_arrival(delay, late);
    }
    fn propose(&mut self) -> Option<f64> {
        self.conf.propose()
    }
}

/// v3: v2 for isolated spikes, v1 (conformal on everything) when stalls recur.
pub struct PatternAware {
    calm: SpikeAware,
    full: Conformal,
    episode: i64,
    min_spikes: usize,
    n: i64,
    starts: VecDeque<i64>,
}

impl PatternAware {
    pub fn new(alpha: f64) -> Self {
        Self { calm: SpikeAware::new(alpha), full: Conformal::new(alpha), episode: 250, min_spikes: 2, n: 0, starts: VecDeque::new() }
    }
}

impl Policy for PatternAware {
    fn on_arrival(&mut self, delay: f64, late: Option<bool>) {
        let was = self.calm.in_spike;
        self.calm.on_arrival(delay, late);
        self.full.on_arrival(delay, late);
        self.n += 1;
        if self.calm.in_spike && !was {
            self.starts.push_back(self.n);
        }
        while let Some(&k) = self.starts.front() {
            if k < self.n - self.episode {
                self.starts.pop_front();
            } else {
                break;
            }
        }
    }
    fn propose(&mut self) -> Option<f64> {
        if self.starts.len() >= self.min_spikes {
            self.full.propose()
        } else {
            self.calm.propose()
        }
    }
}

/// The 12 experts RJB blends (same list and settings as the Python research).
pub fn default_experts() -> Vec<Box<dyn Policy + Send>> {
    vec![
        Box::new(Fixed::new(120.0)),
        Box::new(Ewma::new(8.0)),
        Box::new(Ewma::new(4.0)),
        Box::new(Histogram::new(0.995)),
        Box::new(Histogram::new(0.98)),
        Box::new(HistogramPeak::new(0.995)),
        Box::new(Conformal::window(0.999)),
        Box::new(Conformal::window(0.99)),
        Box::new(Conformal::new(0.002)),
        Box::new(Conformal::new(0.02)),
        Box::new(SpikeAware::new(0.002)),
        Box::new(PatternAware::new(0.002)),
    ]
}

pub const EXPERT_NAMES: [&str; 12] = [
    "Fixed 120", "Ewma 8", "Ewma 4", "Histogram 0.995", "Histogram 0.98", "HistogramPeak 0.995",
    "Window 0.999", "Window 0.99", "Conformal 0.002", "Conformal 0.02", "SpikeAware 0.002", "PatternAware 0.002",
];
