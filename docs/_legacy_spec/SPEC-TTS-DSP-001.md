# TTS Gift of Voice DSP Chain — Formal Technical Specification (SPEC-TTS-DSP-001)

| Field | Value |
| :--- | :--- |
| **Document ID** | `SPEC-TTS-DSP-001` |
| **Version** | `1.0.0` |
| **Status** | `ACTIVE` (Historical / Standalone Dry Chain Reference; superseded for repo orchestration by `SPEC-DSP-ORCH-001`) |
| **Effective Date** | `2026-12-17` |
| **Target Platform** | Windows, Python 3.12+ / 3.14 (`numpy`, `scipy`, `soundfile`) |
| **Audience** | Audio & Speech Systems Designers |

**Preface:** This specification defines a deterministic, pure-math digital signal processing (DSP) pipeline for conditioning clean text-to-speech (TTS) audio into dry voice reference material. Every stage is expressed with bounded floating-point equations, explicit tolerances, and auditable failure behavior without black-box plugins or neural restoration models.

> **Repo Integration Note:** In `emotion-mlp-lab`, pre-extraction reference conditioning uses `SPEC-DSP-ORCH-001` `PRE_EXTRACT` (`0.0 % THD`, zero EQ/saturation) so Mimi speaker embeddings stay uncolored, while post-generation warmth runs via `POST_GEN_TTS` in `src/audio/dsp.rs` and `vocal_pipeline_orch.py`. This spec is archived in `docs/specs/` as the standalone 9-stage (`S0–S8`) dry-chain baseline.

---

## 1. Plain-Language Summary & Scope

Clean text-to-speech recordings contain no background noise, yet neural vocoders frequently omit subtle chest resonance, gentle high-frequency roll-off, and faint even-order harmonic density. This standalone chain applies bounded `float64` tonal shaping and `4x`-oversampled soft saturation while preserving native sample rate, channel count, and strictly dry output (zero room ambience), terminating in a single `PCM_24` WAV quantization step with TPDF dither.

---

## 2. Principles, Assumptions & Non-Goals

- **Native Sample Rate Preservation:** Preserves input `fs` from decode through export.
- **End-to-End `float64` Precision:** All filter states, envelopes, and waveshapers run in IEEE 754 `float64`.
- **Single Quantization Step:** Single `PCM_24` export with TPDF dither at Stage 8.
- **Explicit Exclusions (`OUT-OF-SCOPE`):** Audible ambience/reverb, chorus/flanging/widening, pitch/time drift, heavy compression/hard clipping, neural restoration models (Sidon, MossFormer2, RAVE, resemble-enhance), and VST3/ML FX plugin hosts.

---

## 3. Signal-Flow Architecture (`S0–S8`)

```text
  [Input WAV]
       |
       v
+--------------+     +--------------+     +--------------+
| S0: Input    |---->| S1: Sub-HPF  |---->| S2: RBJ EQ   |
| f64, native  |     | 75 Hz, 2nd   |     | 190 Hz +2 dB |
| fs, 1/2 ch   |     | Butterworth  |     | 3.8 kHz -1.2 |
+--------------+     +--------------+     +------+-------+
                                                 |
       +-----------------------------------------+
       v
+--------------+     +--------------+     +--------------+
| S3: Tilt EQ  |---->| S4: Sat [4x] |---->| S5: De-Esser |
| 1 kHz pivot  |     | Asym + DC    |     | 5-8.5 kHz    |
| -0.4 dB/oct  |     | blk (0.999)  |     | -6 dB, 3:1   |
+--------------+     +------+-------+     +------+-------+
                                                 |
       +-----------------------------------------+
       v
+--------------+     +--------------+     +--------------+
| S6: Expand   |---->| S7: Norm[4x] |---->| S8: Export   |
| (Optional /  |     | -19 dBFS RMS |     | TPDF dither  |
| Bypass def.) |     | -1.0 dBTP    |     | PCM_24 WAV   |
+--------------+     +--------------+     +--------------+
                                                 |
                                                 v
                                            [Output WAV]
```

---

## 4. Consolidated Parameter & Ratings Table

| Parameter (Symbol) | Nominal Default | Safe Range / Min–Max (Unit) | Acoustic Effect | Risk if Exceeded |
| :--- | :--- | :--- | :--- | :--- |
| S1 HPF Cutoff (`f_c`) | `75` | `65` to `85 Hz` | Clears sub-vocal rumble and DC drift | Thins deep male fundamentals |
| S2a Chest Bell (`190 Hz`) | `+2.0` | `+1.0` to `+2.5 dB` (`Q=0.8`) | Restores vocal-tract warmth and body | Muddy buildup; clashes with S3 tilt |
| S2b De-Edge Bell (`3.8 kHz`) | `-1.2` | `-0.5` to `-2.0 dB` (`Q=1.5`) | Softens synthetic vocoder harshness | Dulls consonant clarity |
| S3 Tilt Slope (`1 kHz` pivot) | `-0.4` | `-0.3` to `-0.7 dB/oct` | Aligns spectrum toward human LTAS | Dark timbre; doubles S2a boost |
| S4 Drive (`g`) / Asym (`d`) / Mix | `1.25 / 0.04 / 0.18` | `d: 0.02–0.08`, `mix: 0.10–0.25` | Adds `4x`-OS 2nd-order harmonic density | Gritty vocal edge; timbre shift |
| S5 De-Esser Band & Dynamics | `5–8.5 kHz`, `-6 dB`, `3:1` | `<= 0.45 * fs`, `2 ms / 45 ms` | Tames sharp sibilant spikes | Lisping on `/s/` and `/sh/` |
| S6 Expander Ratio (Opt.) | Bypass | `1.05:1` to `1.10:1` | Restores micro-contrast on flat speech | Pumping breaths or plosives |
| S7 Target RMS / Ceiling | `-19.0 / -1.0` | `-19.0 dBFS` / `<= -1.0 dBTP` | Consistent batch level; zero ISP clips | Limiter pumping if too hot |
| S8 Room Floor (Opt.) | Off (`None`) | `-72` to `-68 dBFS` | Replaces exact-zero digital silence | Encoder learns steady hiss |

---

## 5. Operating Envelope & Appendices

- **Invariants:** `<= -1.0 dBTP` via `4x` oversampling; `float64` internal precision; post-saturation DC offset `< 10^-4` (`-80 dBFS`) via `0.999` DC blocker; foldback spurs `< -85 dBFS`; batch RMS within `+/- 0.5 dB` of `-19.0 dBFS`.
- **Derating:** Stages 2 & 3 bypass when `f0 >= 0.45 * fs`; Stage 5 bypasses when `fs <= 12000 Hz`; S2a derates toward `+1.0` to `+1.5 dB` when tilt `<= -0.5 dB/oct`.
- **Optional Playback-Only Profile (Appendix A):** Listener-facing playback (never encoder input) may append a short dead-booth IR (`RT60 <= 180 ms`, `2–5%` wet) before final limiting.
- **Related Specs:** See [`SPEC-DSP-ORCH-001.md`](SPEC-DSP-ORCH-001.md) for the active unified 10-slot orchestration used in `emotion-mlp-lab`.
