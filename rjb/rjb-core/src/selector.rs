//! The Replay Jitter Buffer selector (port of `Selector` / `SelectorMix`).
//!
//! Every expert is replayed on the real arrivals as if it were in control (its own
//! offsets, slew limit and late feedback) and scored with a linearised E-model cost.
//! v4 follows the best expert; v4.2 ("RJB") plays a weighted blend of all of them.

use std::collections::BTreeMap;

use crate::emodel::idd;
use crate::experts::{default_experts, Policy};

pub const LATE_COST: f64 = 95.0 / 25.1 * 100.0;
pub const OTHER_MS: f64 = 40.0;
pub const START_OFFSET_MS: f64 = 80.0;
/// Blend temperature of RJB v4.2 (Python `SelectorMix(temp=300)`).
pub const RJB_TEMPERATURE: f64 = 300.0;

pub struct Selector {
    experts: Vec<Box<dyn Policy + Send>>,
    prev: Vec<f64>,
    offsets: Vec<BTreeMap<u64, f64>>,
    score: Vec<f64>,
    decay: f64,
    margin: f64,
    slew: f64,
    cur: usize,
    i: u64,
    /// Some(temp) = blend (v4.2, RJB); None = follow the best (v4).
    temp: Option<f64>,
}

impl Selector {
    /// RJB v4.2: blend with temperature 300 (the setting chosen by the research's
    /// tuning on simulated data and used for all reported results), ~10 s memory.
    pub fn rjb(slew: f64) -> Self {
        Self::new(slew, Some(RJB_TEMPERATURE))
    }
    /// v4: follow the best expert with margin 100.
    pub fn follow_best(slew: f64) -> Self {
        Self::new(slew, None)
    }
    fn new(slew: f64, temp: Option<f64>) -> Self {
        let experts = default_experts();
        let k = experts.len();
        Self {
            experts,
            prev: vec![START_OFFSET_MS; k],
            offsets: vec![BTreeMap::new(); k],
            score: vec![0.0; k],
            decay: 0.998,
            margin: 100.0,
            slew,
            cur: 0,
            i: 0,
            temp,
        }
    }

    /// A packet arrived: `index` is the decision index it was scheduled with.
    pub fn on_arrival(&mut self, delay: f64, index: u64) {
        for e in 0..self.experts.len() {
            let v_late = self.offsets[e].remove(&index).map(|o| delay > o);
            self.experts[e].on_arrival(delay, v_late);
            if v_late == Some(true) {
                self.score[e] += LATE_COST;
            }
        }
    }

    /// Decide the playout offset for the next packet in order.
    pub fn propose(&mut self) -> f64 {
        for s in self.score.iter_mut() {
            *s *= self.decay;
        }
        for e in 0..self.experts.len() {
            let off = match self.experts[e].propose() {
                None => self.prev[e],
                Some(p) => p.max(self.prev[e] - self.slew).min(self.prev[e] + self.slew),
            };
            self.prev[e] = off;
            self.offsets[e].insert(self.i, off);
            self.score[e] += idd(off + OTHER_MS);
            if self.offsets[e].len() > 3000 {
                self.offsets[e].pop_first(); // forget packets that never arrived
            }
        }
        let mut best = 0;
        for e in 1..self.score.len() {
            if self.score[e] < self.score[best] {
                best = e;
            }
        }
        if self.score[best] + self.margin < self.score[self.cur] {
            self.cur = best;
        }
        self.i += 1;
        match self.temp {
            None => self.prev[self.cur],
            Some(temp) => {
                let m = self.score[best];
                let w: Vec<f64> = self.score.iter().map(|s| (-(s - m) / temp).exp()).collect();
                let total: f64 = w.iter().sum();
                w.iter().zip(&self.prev).map(|(wi, p)| wi / total * p).sum()
            }
        }
    }

    /// Normalised blend weights per expert (for diagnostics and UI).
    pub fn weights(&self) -> Vec<f64> {
        let m = self.score.iter().cloned().fold(f64::INFINITY, f64::min);
        let temp = self.temp.unwrap_or(100.0);
        let w: Vec<f64> = self.score.iter().map(|s| (-(s - m) / temp).exp()).collect();
        let total: f64 = w.iter().sum();
        w.into_iter().map(|x| x / total).collect()
    }
}
