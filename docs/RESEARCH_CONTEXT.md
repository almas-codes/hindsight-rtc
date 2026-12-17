# Hindsight research context

The complete record of the Hindsight research: goal, method, every experiment in order, every number that mattered, decisions, known problems and next steps. It is written so that anyone (or any assistant) joining the project can continue without the original conversations. Researcher: Muhammad Almas Khan. Last updated 2026-12-17.

## 1. Goal

Find call-quality improvements for real-time voice (VoIP, WebRTC, P2P calling apps) that **measurably beat existing techniques**, with evidence, not just ideas. Physics limits are accepted: no method beats bandwidth or propagation delay. The realistic room for invention is the receiver's decision logic, chiefly the **jitter buffer** (how long to hold each packet before playout).

## 2. Glossary

| Term | Meaning here |
| --- | --- |
| Packet | One 20 ms audio frame; 50 packets per second |
| Delay | Arrival time minus send time (one-way, ms) |
| Playout offset | How long after its send time a packet is played |
| Late packet | Arrived after its playout time; counted as lost and concealed |
| Slew / shift limit | Max change of playout offset per packet (audio time-stretching); 2 ms early, 5 ms for final results |
| Expert | One standard jitter buffer inside RJB |
| E-model | ITU-T G.107 call-quality model; R factor 0-100, MOS 1-4.5 |
| Bpl | E-model loss robustness; 25.1 (G.711 + PLC value, stand-in for Opus); sensitivity 10 and 40 |
| Pass bar | Success criteria written before each run |
| Frozen setting | One parameter per method, chosen on synthetic seeds 0-4, then never changed |
| Fresh seeds | Synthetic seeds 100-109, never used for tuning |

## 3. Method and conventions

- **Replay loop** (`run.py: playout`, `rjb/rjb-core/src/replay.rs`): for packet i at its send time, deliver all arrivals up to that time to the buffer (in stable arrival order), ask for a proposal, clamp it to previous offset ± slew, record playout time. Start offset 80 ms. Decisions are causal.
- **Scoring** (`quality.py: score`, `emodel.rs`): skip first 500 packets; loss = missing or late; Ppl in %; burst ratio = mean loss-run length × (1 − p); Ie-eff = 95 × Ppl / (Ppl / BurstR + Bpl); mouth-to-ear = mean playout offset + 40 ms; R = 93.2 − Idd − Ie-eff; MOS from R.
- **Statistics:** paired differences per seed or per trace; 95% bootstrap confidence intervals (5000 resamples).
- **Baselines:** Fixed (running minimum + margin), Ewma (Ramjee algorithm 1), Histogram (forgetting factor 0.997, 1 ms bins, NetEQ-like), HistogramPeak (Histogram + recurring-peak detector, NetEQ-like approximation), Window (sliding 500-packet percentile; it is Conformal with gamma 0). The WebRTC-style baselines are simplified re-implementations, not NetEQ code.
- **Synthetic scenarios** (`traces.py`): wifi (spikes 40-160 ms), congested (bufferbloat AR process), mobile (handover steps + spikes 60-250 ms), vpn (periodic 100-200 ms stalls). 180 s each. All add Gilbert-Elliott loss.

## 4. Timeline of experiments and results

### 4.1 Invention #1, v1: Conformal buffer (adaptive conformal inference)
Sliding-window quantile whose level follows `alpha_t += gamma (alpha − late)`, gamma 0.005, window 500.
- Calibration: hit the target late rate exactly (1% target gave 0.98-1.01% on every scenario).
- Efficiency at equal late rate vs the best baseline tuned in hindsight: **+25 to +55 ms more delay** at 1-2% late on wifi, mobile and vpn; **4 to 11 ms less** on congested.
- Verdict: plain version fails. Cause: short spikes force the whole call to wait longer.

### 4.2 Invention #1, v2: SpikeAware
Detects spikes (jump > max(25, 3 × (p90 − median)) above median; exits when back below half the threshold; over 15 packets = level shift, samples returned, 60-packet cooldown) and excludes them from window and feedback.
- Delay gap closed to +0.7 to +5.2 ms at 2% late; non-spike late rate exact; cannot reach 1% total late on wifi/mobile (spike floor 2.5-3%).
- E-model (Bpl 25.1), SpikeAware minus best baseline: wifi −0.11 to −0.14, mobile −0.02 to −0.04, vpn about −0.05, congested +0.01 to +0.02. Verdict: fails; delay below ~150 ms barely matters to the E-model, glitches do.

### 4.3 Invention #2: concealment-aware selective protection (`inv02_speech_protection/`)
Sender computes how badly concealment would rebuild each frame and gives the worst frames a redundant copy in the next packet. Compared with random, loudest-frame and word-onset selection at 10/20/30% budget; quality = log-spectral distance on synthetic Windows TTS speech; simplified G.711 Appendix I concealment.
- At 20% budget, concealment-error minus best known method (points of gap recovered): seeds 0-9 wifi −3.4, congested +2.3, mobile +4.7, vpn −12.2; seeds 100-109: −11.3, −3.3, −3.9, −13.3. Fails (bar was +10).
- Key finding: even copying every frame barely helps (vpn LSD 0.445 → 0.414) because most gaps are **late** packets and the copy is late too.

### 4.4 Invention #4: predict-before-drop duplication (`inv04_predictive_duplication/`)
Wi-Fi path with hidden bad states (~10% of time, ~3 s episodes) plus a mobile path; warning signal of varying lead time and noise.
- Combined (predict OR react) minus reactive at 10% duplication budget: no warning −0.008/−0.017, immediate clear +0.002/+0.003, 300 ms clear +0.000/+0.001, 300 ms noisy −0.004/−0.006 (seeds 0-9 / 100-109). Fails (bar +0.05). Sanity check passed (no warning: predictive = random).
- Useful by-product: reactive duplication at about 10% extra mobile data recovers about 40% of the gain of duplicating everything (MOS 4.20-4.22 Wi-Fi only, 4.25-4.27 reactive, 4.32 always).

### 4.5 Real measurements (`collector/`)
UDP probe: 50 packets/s, 160-byte payload, key-tagged, server echoes its receive timestamp plus the last 4 (upload loss survives lost echoes). Server ran on a 2-vCPU cloud VM in US East; CPU busy 2.6% average (max 28%), steal 0.4%. Client: Windows laptop, Realtek RTL8852BE Wi-Fi 6 on 2.4 GHz channel 10, signal ~65%.
- Five 3-minute Wi-Fi runs; run `wifi_20261217-001751` contains a server handover gap and is **excluded everywhere** (`SKIP` in `real.py`).
- Round trip p50 224-234 ms, p95 320-342 ms, p99 380-403 ms (mostly distance).
- Upload loss 0.12-0.39%; upload bad (lost or +30 ms) 7-8% of the time; download bad 1.5-3.7%.
- **Upload sawtooth:** delay jumps ~140 ms then drains 20 ms per packet (packets held and released), repeating every **200 ms**; autocorrelation r = 0.67-0.80.
- Located on the laptop-to-router hop: router ping (192.168.x.1, 50/s) p50 3 ms, 8.8% of pings above +30 ms, same 200 ms period (r 0.82). Realtek "Leisure Power Save" set to Low: still there (11.1%, r 0.78). Bluetooth off: still there (14.8%, r 0.61). Cause unconfirmed; likely router or 2.4 GHz interference. Runs `wifi-vs-router`, `wifi-lps-low`, `wifi-bt-off` are 60 s each.

### 4.6 Real-trace re-test of v1/v2
Upload: original Conformal beat the WebRTC-style Histogram by ~0.1 MOS; SpikeAware failed (9-10% late on the sawtooth). Download: SpikeAware best. Simulation verdicts reversed on real data.

### 4.7 v3: PatternAware
SpikeAware normally; switches to full Conformal when ≥ 2 spike onsets occur within 250 packets.
- Real (2 ms slew, frozen settings): upload 3.761 vs Fixed 3.705, HistogramPeak 3.540 (+0.22, CI > 0); download 4.070 vs Ewma 4.014. Passed its real-data bar.
- Synthetic fresh seeds: −0.04 to −0.12 vs best baseline. 54-variant family (`family.py`): ≥ best baseline in 17/54, within 0.02 in 23/54, mean −0.058. Generalises poorly; fails when mobile spikes are mixed in.

### 4.8 v4: Selector (follow the best expert)
12 experts replayed counterfactually; per-packet cost = Idd(offset + 40) + 378.5 per late packet; decay 0.998; switch when a challenger beats the current by margin 100.
- 2 ms slew: real upload 3.663 (Window 3.723), download 4.076 (best); family 23/54 ≥, 40/54 within 0.02, mean −0.023; fresh seeds wifi −0.008, congested +0.006, mobile +0.008, vpn −0.023.
- Diagnosis (`diagnose_v4.py`): real upload actual 3.663, without switching lag 3.797, best single expert in hindsight 3.868, expert ranked best by the linear cost 3.868. Switching lag cost +0.134 (real) and +0.193 (worst variants); score mismatch ~0; 2 s memory scored 3.820 vs 3.663 at 10 s. 17-27 switches per call.

### 4.9 v4.1: Selector41 (lag-free switching)
Switch only at crossings (≤ 5 ms) or when lead > margin + 20 × distance; 2 s memory. Lag cost fell to 0.005/0.048 but real upload 3.538, download 3.796, family 1/54 ≥, 5/54 within, mean −0.157. Fails: stuck on weaker experts. (Frozen margin was 400.)

### 4.10 Shift-limit sweep (v4)
Every buffer given the same limit. v4 minus Window on real upload at 2/5/10/20 ms per packet: −0.060 / +0.013 / +0.035 / +0.043; family within 0.02: 40/43/42/43; family mean −0.023/+0.001/+0.009/+0.013; fresh-seed vpn stays −0.022. 5 ms adopted as the realistic default (time-stretching can plausibly shift 5-10 ms per 20 ms packet; not measured).

### 4.11 v4.2: SelectorMix = RJB (current best)
Same experts and scores as v4, but output = Σ w_e × offset_e with w_e ∝ exp(−(score_e − min) / T). Frozen temperature **T = 300** (grid 30/100/300). Results at 5 ms:

| Test | Bar | Result | Met |
| --- | --- | --- | --- |
| Real upload MOS | ≥ best baseline (Window 3.827) | 3.864 | Yes |
| Real download MOS | ≥ best baseline (Window 4.051) | 4.097 | Yes |
| vs v4 | > 0 | upload +0.024 [+0.004, +0.041], download +0.008 | Yes |
| Family within 0.02 | ≥ 45/54 | 44/54 (33/54 ≥) | No, by one |
| Family mean | ≥ 0 | +0.014 (worst −0.216 at period 100, stall 280, 40% duty, mobile spikes) | Yes |
| Fresh seeds | within 0.02 all | wifi −0.005, congested +0.017, mobile +0.012, vpn −0.020 | Borderline |

vs HistogramPeak (WebRTC-style + peak detector): upload +0.240 [+0.150, +0.355], download +0.169. vs Window: upload +0.037 [−0.011, +0.083], download +0.046 [+0.012, +0.076].

### 4.12 Rust port (`rjb/`)
Standard library only. `parity.py` replays all 14 real trace-directions through Python `SelectorMix(temp=300)` and Rust `Selector::rjb`: max playout difference 0.000000 ms, MOS identical to 3 decimals. Live API: `Rjb::new(slew)`, `on_packet(seq, delay_ms)` with seq counted from 0 in `next_offset` order, `next_offset()`, `weights()`.

## 5. Prior art (web search, not legal advice)

- US9380100B2 (priority 2009, lapsed 2020): scores fixed candidate playout deadlines on the last window of measured delays with the E-model, uses the best next window. Closest to RJB's core.
- US7245608B2 (priority 2002, expired): per packet, picks among 4 candidate delays by predicted MOS.
- Moon, Kurose, Towsley 1998: offline evaluation of playout delays on traces.
- Reinforcement-learning jitter buffer control patent US11558275 (likely in force): different approach.
- RJB's differences: candidates are full stateful buffers replayed with their own feedback; continuous exponentially-forgotten scores; blending instead of switching (addresses transition cost). Novelty uncertain, probably incremental. Code is public, so patenting is effectively off the table.

## 6. Known limitations

- Real data: about 18 minutes, one laptop, one 2.4 GHz Wi-Fi network, one cloud region.
- E-model, not listening tests; time-stretching artefacts unscored (RJB shifts more often than simpler buffers).
- Shift limit 5 ms assumed, not measured from real codecs.
- Baselines approximate WebRTC; one-way delay assumed known (in practice estimate from RTT/2).
- RJB fails the family bar by one variant and is weakest on frequent long stalls mixed with mobile spikes.

## 7. Next steps (agreed direction)

1. Listening test: render speech through each buffer with WSOLA-style time-stretching; score with PESQ or ViSQOL.
2. More real networks: ethernet, phone hotspot, mobile data, other homes and regions (`collector/udp_probe.py`, `team_kit/`).
3. Compare against WebRTC NetEQ itself on the same traces.
4. Investigate RJB's harsh-stall weakness.
5. Product path: Rust core → WebAssembly (browser, AudioWorklet) and native mobile libraries; a React Native (Expo development build) P2P call and chat app.
   - Phase 1: Expo app, Node WebSocket signalling, P2P chat over a data channel, calls with standard WebRTC audio (baseline).
   - Phase 2: own audio path: mic → Opus → unreliable unordered data channel → RJB → Opus decode → time-stretched playback, in a native module (Swift/Kotlin + Rust). A normal WebRTC audio track cannot use RJB because the platform's NetEQ cannot be replaced.
   - Phase 3: in-call stats (delay, late %, MOS) and an RJB vs standard toggle for A/B tests.
   - Constraints: Expo Go cannot load native code; iOS builds need a Mac or EAS cloud builds; chat does not use RJB.
6. Practical note: the measured 228 ms round trip was mostly distance; placing call servers near users is a larger, surer gain than any buffer.

## 8. Reproducing the headline numbers

```bash
cd inv01_jitter_buffer
export NRP_SLEW=5 NRP_CAND=SelectorMix
python real.py                         # results/real_wifi_SelectorMix_slew5.txt
python family.py                       # results/family_SelectorMix_slew5.txt
python quality.py --seed-offset 100    # results/quality_seeds100.txt
NRP_SLEW=2 python diagnose_v4.py       # v4 diagnosis (published at 2 ms)
cd ../rjb && cargo build --release && python parity/parity.py
```
