# Hindsight RTC: an adaptive jitter buffer for clearer VoIP and WebRTC calls

**Hindsight** is open research and code for one question: *how can a voice call sound clearer and feel faster on bad Wi-Fi and mobile networks?*

Its main result is the **Replay Jitter Buffer (RJB)**, an adaptive jitter buffer for real-time voice. It runs 12 standard jitter buffers side by side, replays each one on the real packet arrivals as if it were in control, and plays a smooth blend of the ones that would have done best. On real Wi-Fi recordings it beat every standard buffer tested, including a WebRTC-style buffer by **+0.24 MOS** on upload and **+0.17 MOS** on download.

Researcher: **Almas Khan**

---

## The problem in one minute

A voice call sends a small audio packet every 20 ms. The network delivers them unevenly: some arrive early, some late, some in bursts. This unevenness is called **jitter**.

The receiver has to hold packets for a moment before playing them. That holding area is the **jitter buffer**.

- Hold too **little** and late packets miss their turn: you hear glitches and robotic audio.
- Hold too **much** and the conversation lags: people talk over each other.

Every calling app (WebRTC, Zoom, WhatsApp, Teams) has to make this trade-off thousands of times per call.

## How RJB works, in plain words

Imagine 12 experts each deciding how long to hold the audio. Most systems pick one expert and hope.

RJB lets all 12 decide **in parallel, in hindsight**. Because a buffer's decision never changes when packets arrive, the receiver can check exactly how each expert *would have done* on the same packets. It scores each one by call quality (the ITU-T E-model), forgets old results slowly, and plays a weighted blend of the best. When the network changes, the blend shifts smoothly to whichever experts suit it now.

```
packets arrive ──► 12 jitter buffers replayed side by side
                     │  each scored by call quality (delay + late packets)
                     ▼
                  weighted blend of the best ──► playout delay ──► audio
```

## Results

Call quality is the E-model MOS score (1 = bad, 4.5 = excellent). Each buffer used one setting chosen on simulated networks, then ran unchanged on 7 real Wi-Fi recordings.

| Buffer | Real Wi-Fi upload | Real Wi-Fi download |
| --- | --- | --- |
| **RJB (blend)** | **3.86** | **4.10** |
| Sliding-window percentile buffer | 3.83 | 4.05 |
| Fixed buffer | 3.71 | 3.84 |
| Classic averaging buffer | 3.56 | 4.01 |
| WebRTC-style histogram buffer | 3.63 | 3.93 |
| WebRTC-style buffer + peak detector | 3.62 | 3.93 |

Across 54 generated network variants, RJB was within 0.02 MOS of the best standard buffer in 44, and on average 0.014 better. It struggles most when long stalls repeat quickly *and* mobile-style spikes are mixed in.

**Honest status:** a strong candidate, not a proven product. The real data comes from one Wi-Fi network, quality is estimated with the E-model rather than listening tests, and the WebRTC-style buffers are simplified re-implementations, not WebRTC's own code.

## A finding worth knowing: the 200 ms Wi-Fi stall

Real recordings showed upload delay rising by about 140 ms and draining every **200 ms**, like a sawtooth. Pinging the home router 50 times a second showed the same rhythm, so it happens on the Wi-Fi hop itself, not on the internet. Turning off the Wi-Fi driver's power saving and Bluetooth did not remove it. No standard simulation includes this pattern, and it reversed several of our results.

## Quick start

**Replay a recorded call through RJB (Rust):**

```bash
cd rjb
cargo build --release
./target/release/rjb replay path/to/trace.csv --slew 5
```

A trace is a CSV with `send_ms,arrival_ms` (empty arrival = lost packet). The tool prints MOS, late packets and delay for RJB and all 12 standard buffers.

**Use RJB in your own receiver (Rust):**

```rust
let mut rjb = rjb_core::Rjb::new(5.0);   // max 5 ms playout shift per packet
rjb.on_packet(seq, delay_ms);            // for each packet that arrives
let offset_ms = rjb.next_offset();       // playout delay for the next packet
```

**Re-run the research (Python 3 + numpy):**

```bash
cd inv01_jitter_buffer
python real.py        # buffers on the real Wi-Fi recordings
python family.py      # 54 generated network variants
python quality.py     # simulated networks, E-model scores
```

**Record your own network:** run `collector/udp_probe.py server` on any machine with an open UDP port, then `collector/udp_probe.py client` on the network you want to measure. It sends call-like packets 50 times a second and records upload and download delay separately. `collector/trace_io.py` summarises recordings.

## What's in this repository

| Folder | Contents |
| --- | --- |
| `rjb/` | Rust library (`rjb-core`) and `rjb` replay tool; `parity/` checks Rust matches Python |
| `inv01_jitter_buffer/` | Jitter buffer research: every buffer version, real-data tests, network generator, diagnosis, results |
| `inv02_speech_protection/` | Experiment: protecting the speech frames that are hardest to conceal |
| `inv04_predictive_duplication/` | Experiment: copying audio to a second network path before trouble |
| `collector/` | UDP probe, trace loader and the real Wi-Fi recordings |
| `team_kit/` | One-click Windows kit for recording other people's networks |

## Research log

Ideas that failed are kept, because they explain why RJB looks the way it does.

| Idea | Result |
| --- | --- |
| Conformal buffer with a guaranteed late-packet rate | Hit its target exactly but added 25-55 ms delay on spiky networks |
| Spike-aware buffer | Lower delay, but more glitches than listeners accept |
| Protecting speech frames by concealment difficulty | No better than known word-start protection |
| Predicting trouble to duplicate packets early | Reacting after trouble was almost as good |
| Pattern-aware buffer (v3) | Won on networks like the measured one only |
| Follow the best buffer (v4) | Good choices, but switching lag cost 0.13-0.19 MOS |
| Blend instead of switch (v4.2, RJB) | Best overall; current result |

## Prior art

Scoring candidate playout delays on recent packets with the E-model appears in US9380100B2 (priority 2009, lapsed 2020). Choosing among candidate delays by predicted MOS appears in US7245608B2 (expired). RJB differs by replaying complete adaptive buffers, each with its own feedback, and by blending them instead of switching. This is a summary of a web search, not legal advice.

## Roadmap

- Listening tests (PESQ / ViSQOL) including audio time-stretching
- More real networks: ethernet, mobile data, other homes and regions
- Comparison against WebRTC's NetEQ itself
- WebAssembly build for browsers and an Expo / React Native P2P calling and chat app using RJB

Contributions, recordings from other networks and critical review are welcome. Please open an issue.

## Keywords

jitter buffer, adaptive jitter buffer, playout delay, playout buffer, VoIP call quality, WebRTC audio, NetEQ alternative, real-time communication (RTC), low latency audio, packet loss concealment, network jitter, Wi-Fi latency spikes, E-model, MOS score, ITU-T G.107, Opus, Rust audio, WebAssembly, React Native calling, peer-to-peer (P2P) calls, video conferencing quality, online learning, expert mixture

## License

MIT, see [LICENSE](LICENSE). Copyright (c) 2026 Muhammad Almas Khan.
