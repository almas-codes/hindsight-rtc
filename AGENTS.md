# AGENTS.md: guide for coding assistants and new contributors

Read this first, then [docs/RESEARCH_CONTEXT.md](docs/RESEARCH_CONTEXT.md) for the full research history, every result and every decision. Together they are the complete project knowledge; nothing important lives elsewhere.

## What this project is

Hindsight is research into clearer real-time voice calls on bad networks. Its main output is the **Replay Jitter Buffer (RJB)**: it runs 12 standard jitter buffers side by side on the real packet arrivals, replays each as if it were in control, scores each with a linearised ITU-T E-model cost, and plays a weighted blend of their playout delays. Python is the research reference; Rust (`rjb/`) is the production port and must match Python exactly.

Researcher and owner: Muhammad Almas Khan. License: MIT.

## Map

| Path | What it is |
| --- | --- |
| `inv01_jitter_buffer/buffers.py` | Every buffer: Fixed, Ewma, Histogram, HistogramPeak, Window, Conformal (v1), SpikeAware (v2), PatternAware (v3), Selector (v4), Selector41 (v4.1), SelectorMix (v4.2 = RJB) |
| `inv01_jitter_buffer/run.py` | `playout()` replay loop, policy grid `POLICIES`, original synthetic experiment |
| `inv01_jitter_buffer/traces.py` | Synthetic network scenarios: wifi, congested, mobile, vpn |
| `inv01_jitter_buffer/quality.py` | E-model scoring `score()`, synthetic quality experiment |
| `inv01_jitter_buffer/real.py` | Train on synthetic, test frozen settings on real traces |
| `inv01_jitter_buffer/family.py` | 54-variant generator fitted to the measured Wi-Fi stall |
| `inv01_jitter_buffer/diagnose_v4.py` | Splits v4's shortfall into switching lag, picking, score mismatch |
| `inv01_jitter_buffer/results/` | Every result file cited in the docs |
| `rjb/rjb-core/src/` | Rust: `experts.rs`, `selector.rs`, `replay.rs`, `emodel.rs`, `lib.rs` (live `Rjb` API) |
| `rjb/rjb-cli/` | `rjb replay trace.csv --slew 5 [--dump out.csv]` |
| `rjb/parity/parity.py` | Rust vs Python check on all real traces (must PASS) |
| `collector/udp_probe.py`, `trace_io.py`, `traces/` | UDP probe, trace loader, real Wi-Fi recordings |
| `inv02_speech_protection/`, `inv04_predictive_duplication/` | Closed experiments (both failed; kept for the record) |
| `team_kit/` | Windows kit for recording other people's networks |

## Commands

```bash
# Rust
cd rjb && cargo build --release && cargo test --release
python rjb/parity/parity.py              # must print PASS

# Python research (needs numpy only)
cd inv01_jitter_buffer
NRP_SLEW=5 NRP_CAND=SelectorMix python real.py
NRP_SLEW=5 NRP_CAND=SelectorMix python family.py
NRP_SLEW=5 NRP_CAND=SelectorMix python quality.py --seed-offset 100
```

On Windows PowerShell set variables with `$env:NRP_SLEW = "5"`. `NRP_SLEW` = max playout shift in ms per packet for every buffer (5 is the realistic default for final results). `NRP_CAND` = which method the comparison lines focus on.

## Rules that keep results trustworthy

1. **Write the pass bar before running.** Put it in the script docstring or the commit message first. Never move it after seeing results.
2. **Never tune on test data.** Settings are chosen on synthetic seeds 0-4 (`frozen_settings()` in `family.py`, same logic in `real.py`), then frozen for real traces and fresh seeds 100-109.
3. **Same limits for every method.** Any shift limit, warm-up or scoring change applies to all buffers, never only the candidate.
4. **Keep failures.** Failed ideas stay in the code and in `docs/RESEARCH_CONTEXT.md` with their numbers.
5. **Rust must match Python.** Any change to a buffer goes into both, and `parity.py` must PASS (max playout difference < 0.1 ms).
6. **RJB's tested setting is temperature 300** (`RJB_TEMPERATURE` in Rust, `SelectorMix(temp=300)` in Python). Changing it invalidates the published numbers until re-tested.
7. **Arrivals at the same time are processed in a stable order** (`kind="stable"` in `run.py`, stable sort in Rust). Do not change this; parity depends on it.
8. **No secrets or private details in commits:** no server IPs, probe keys, SSH keys, personal emails or employer names. Trace headers use `server=test-server:9000`.
9. **Report honestly:** say what is measured, simulated or assumed; give confidence intervals for comparisons.

## Fixed constants (do not change silently)

20 ms packets (50/s) · warm-up 500 packets excluded from scores · mouth-to-ear adds 40 ms (`OTHER_MS`) · E-model Ie = 0, Bpl = 25.1 · late packet cost = 95 / 25.1 × 100 · start offset 80 ms · score decay 0.998 per packet · 12 experts in the order of `default_experts()`.

## Current state and next step

RJB (v4.2) is the best method so far and passes most but not all pass bars (details in the context doc). Next planned work: listening tests, more real networks, comparison with WebRTC NetEQ, and a React Native (Expo) P2P call and chat app that carries audio over a WebRTC data channel so RJB can control playout.
