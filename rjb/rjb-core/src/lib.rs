//! Replay Jitter Buffer (RJB).
//!
//! A jitter buffer that runs 12 standard jitter buffers side by side on the real
//! packet arrivals, replays each as if it were in control, scores each with a
//! linearised ITU-T E-model cost, and plays a weighted blend of their delays.
//! Port of the Python research code in `inv01_jitter_buffer/` (`SelectorMix`).
//!
//! Live use (receiver side, any transport that carries a sequence number and a
//! sender timestamp):
//! ```
//! let mut rjb = rjb_core::Rjb::new(5.0);
//! rjb.on_packet(0, 112.5);            // packet seq 0 arrived 112.5 ms after it was sent
//! let offset = rjb.next_offset();     // play the next packet this many ms after its send time
//! assert!(offset > 0.0);
//! ```

pub mod emodel;
pub mod experts;
pub mod replay;
pub mod selector;

use selector::{Selector, START_OFFSET_MS};

/// Streaming RJB for live calls.
///
/// Call `on_packet` for each arriving packet and `next_offset` once per packet,
/// in sequence order, when that packet's playout time must be fixed. The returned
/// offset already respects the shift limit (`slew_ms` per packet), which audio
/// time-stretching on the playback side must be able to follow.
pub struct Rjb {
    sel: Selector,
    slew: f64,
    offset: f64,
}

impl Rjb {
    pub fn new(slew_ms: f64) -> Self {
        Self { sel: Selector::rjb(slew_ms), slew: slew_ms, offset: START_OFFSET_MS }
    }

    /// `seq` counts packets from 0 in the order `next_offset` is called for them.
    /// `delay_ms` = arrival time minus the sender's timestamp (a constant clock
    /// offset is fine for the experts, but the E-model delay cost assumes it
    /// approximates the true one-way delay, e.g. RTT/2 aligned).
    pub fn on_packet(&mut self, seq: u64, delay_ms: f64) {
        self.sel.on_arrival(delay_ms, seq);
    }

    /// Playout offset (ms after send time) for the next packet in sequence.
    pub fn next_offset(&mut self) -> f64 {
        let p = self.sel.propose();
        self.offset = p.max(self.offset - self.slew).min(self.offset + self.slew);
        self.offset
    }

    /// Current blend weight of each of the 12 experts (sums to 1).
    pub fn weights(&self) -> Vec<f64> {
        self.sel.weights()
    }
}
