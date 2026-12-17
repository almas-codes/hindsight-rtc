//! Replay a recorded call through a buffer (port of `playout` in run.py).

use crate::experts::Policy;
use crate::selector::{Selector, START_OFFSET_MS};

/// Anything that can steer playout: a single expert or the selector.
pub trait Controller {
    /// `late` = whether the packet arrived after its real playout time.
    fn on_arrival(&mut self, delay: f64, late: bool, index: u64);
    fn propose(&mut self) -> Option<f64>;
}

impl Controller for Selector {
    fn on_arrival(&mut self, delay: f64, _late: bool, index: u64) {
        Selector::on_arrival(self, delay, index) // replays its own experts' lateness
    }
    fn propose(&mut self) -> Option<f64> {
        Some(Selector::propose(self))
    }
}

/// A single expert run alone, learning from real lateness.
pub struct Alone(pub Box<dyn Policy + Send>);

impl Controller for Alone {
    fn on_arrival(&mut self, delay: f64, late: bool, _index: u64) {
        self.0.on_arrival(delay, Some(late))
    }
    fn propose(&mut self) -> Option<f64> {
        self.0.propose()
    }
}

/// Per-packet playout times (ms). `arrival` is NaN for lost packets.
/// Decisions are causal: packet i's offset uses only arrivals up to its send time.
pub fn playout(ctrl: &mut dyn Controller, send: &[f64], arrival: &[f64], slew: f64) -> Vec<f64> {
    let n = send.len();
    let mut order: Vec<usize> = (0..n).filter(|&i| !arrival[i].is_nan()).collect();
    order.sort_by(|&a, &b| arrival[a].partial_cmp(&arrival[b]).unwrap()); // stable
    let mut play = vec![f64::NAN; n];
    let (mut prev, mut ptr) = (START_OFFSET_MS, 0usize);
    for i in 0..n {
        let t = send[i];
        while ptr < order.len() && arrival[order[ptr]] <= t {
            let j = order[ptr];
            ctrl.on_arrival(arrival[j] - send[j], arrival[j] > play[j], j as u64);
            ptr += 1;
        }
        let off = match ctrl.propose() {
            None => prev,
            Some(p) => p.max(prev - slew).min(prev + slew),
        };
        play[i] = t + off;
        prev = off;
    }
    play
}
