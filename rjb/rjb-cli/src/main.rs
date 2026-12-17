//! rjb replay <trace.csv> [--slew MS] [--dump OUT.csv]
//!
//! Replays a recorded call through RJB, v4 and each of the 12 standard buffers and
//! prints E-model call quality. The trace is a CSV with header `send_ms,arrival_ms`
//! (empty arrival = lost packet). `--dump` writes RJB's per-packet playout times.

use std::env;
use std::fs;
use std::process::exit;

use rjb_core::emodel::score;
use rjb_core::experts::{default_experts, EXPERT_NAMES};
use rjb_core::replay::{playout, Alone};
use rjb_core::selector::Selector;

fn usage() -> ! {
    eprintln!("usage: rjb replay <trace.csv> [--slew MS] [--dump OUT.csv]");
    exit(2)
}

fn read_trace(path: &str) -> (Vec<f64>, Vec<f64>) {
    let text = fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("cannot read {path}: {e}");
        exit(1)
    });
    let (mut send, mut arr) = (Vec::new(), Vec::new());
    for (n, line) in text.lines().enumerate() {
        if n == 0 || line.trim().is_empty() {
            continue;
        }
        let mut parts = line.split(',');
        let s: f64 = parts.next().and_then(|x| x.trim().parse().ok()).unwrap_or_else(|| {
            eprintln!("bad send_ms on line {}", n + 1);
            exit(1)
        });
        let a = parts.next().map(str::trim).filter(|x| !x.is_empty()).and_then(|x| x.parse().ok()).unwrap_or(f64::NAN);
        send.push(s);
        arr.push(a);
    }
    (send, arr)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 || args[1] != "replay" {
        usage();
    }
    let path = &args[2];
    let (mut slew, mut dump) = (5.0, None);
    let mut k = 3;
    while k < args.len() {
        match args[k].as_str() {
            "--slew" => {
                slew = args.get(k + 1).and_then(|x| x.parse().ok()).unwrap_or_else(|| usage());
                k += 2;
            }
            "--dump" => {
                dump = Some(args.get(k + 1).cloned().unwrap_or_else(|| usage()));
                k += 2;
            }
            _ => usage(),
        }
    }
    let (send, arr) = read_trace(path);
    if send.len() <= 500 {
        eprintln!("trace too short: need more than 500 packets (10 s warm-up)");
        exit(1);
    }

    let mut rows: Vec<(String, rjb_core::emodel::Score)> = Vec::new();
    let mut rjb = Selector::rjb(slew);
    let play = playout(&mut rjb, &send, &arr, slew);
    rows.push(("RJB v4.2 (blend)".into(), score(&send, &arr, &play, 25.1)));
    if let Some(out) = dump {
        let body: String = std::iter::once("play_ms\n".to_string()).chain(play.iter().map(|p| format!("{p:.6}\n"))).collect();
        fs::write(&out, body).unwrap_or_else(|e| {
            eprintln!("cannot write {out}: {e}");
            exit(1)
        });
    }
    let mut v4 = Selector::follow_best(slew);
    let p4 = playout(&mut v4, &send, &arr, slew);
    rows.push(("v4 (follow best)".into(), score(&send, &arr, &p4, 25.1)));
    for (name, expert) in EXPERT_NAMES.iter().zip(default_experts()) {
        let mut a = Alone(expert);
        let p = playout(&mut a, &send, &arr, slew);
        rows.push((name.to_string(), score(&send, &arr, &p, 25.1)));
    }

    println!("{} packets, shift limit {slew} ms/packet, E-model MOS (Bpl 25.1)", send.len());
    println!("{:<22} {:>6} {:>8} {:>12}", "buffer", "MOS", "late %", "mouth-ear ms");
    for (name, s) in &rows {
        println!("{:<22} {:>6.3} {:>8.2} {:>12.0}", name, s.mos, s.loss_pct, s.mouth_to_ear_ms);
    }
}
