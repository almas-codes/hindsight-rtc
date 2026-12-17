//! ITU-T G.107 E-model scoring (port of inv01_jitter_buffer/quality.py).

pub const WARMUP_PKTS: usize = 500; // 10 s of 20 ms packets
pub const OTHER_MS: f64 = 40.0;

/// Delay impairment Idd for mouth-to-ear delay `ta` in ms.
pub fn idd(ta: f64) -> f64 {
    if ta <= 100.0 {
        return 0.0;
    }
    let x = (ta / 100.0).log10() / 2f64.log10();
    25.0 * ((1.0 + x.powi(6)).powf(1.0 / 6.0) - 3.0 * (1.0 + (x / 3.0).powi(6)).powf(1.0 / 6.0) + 2.0)
}

pub fn mos(r: f64) -> f64 {
    let r = r.clamp(0.0, 100.0);
    1.0 + 0.035 * r + r * (r - 60.0) * (100.0 - r) * 7e-6
}

pub struct Score {
    pub mos: f64,
    pub loss_pct: f64,
    pub burst_ratio: f64,
    pub mouth_to_ear_ms: f64,
}

/// Score a call: late (arrived after playout) or missing packets count as lost.
pub fn score(send: &[f64], arrival: &[f64], play: &[f64], bpl: f64) -> Score {
    let idx: Vec<usize> = (WARMUP_PKTS..send.len()).collect();
    let loss: Vec<bool> = idx.iter().map(|&i| arrival[i].is_nan() || arrival[i] > play[i]).collect();
    let n = loss.len() as f64;
    let p = loss.iter().filter(|&&l| l).count() as f64 / n;
    let ppl = 100.0 * p;
    let br = if p == 0.0 || p == 1.0 {
        1.0
    } else {
        let (mut runs, mut total, mut cur) = (0usize, 0usize, 0usize);
        for &l in &loss {
            if l {
                cur += 1;
            } else if cur > 0 {
                runs += 1;
                total += cur;
                cur = 0;
            }
        }
        if cur > 0 {
            runs += 1;
            total += cur;
        }
        (total as f64 / runs as f64) * (1.0 - p)
    };
    let ie_eff = 95.0 * ppl / (ppl / br + bpl);
    let ta = idx.iter().map(|&i| play[i] - send[i]).sum::<f64>() / n + OTHER_MS;
    Score { mos: mos(93.2 - idd(ta) - ie_eff), loss_pct: ppl, burst_ratio: br, mouth_to_ear_ms: ta }
}
