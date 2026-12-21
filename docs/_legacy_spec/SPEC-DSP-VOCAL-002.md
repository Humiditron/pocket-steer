# Vocal Mastering & TTS Conditioning DSP Pipeline — Formal Specification (SPEC-DSP-VOCAL-002)

| Field | Value |
| :--- | :--- |
| **Document ID** | `SPEC-DSP-VOCAL-002` |
| **Version** | `1.1.0` |
| **Status** | `ACTIVE` |
| **Effective Date** | `2026-12-17` |
| **Audience** | Designers (Application, Mastering, DSP, TTS) |
| **Applicability** | Offline and batch mono vocal mastering and dry TTS/ML reference conditioning at `f_s in {24000, 44100, 48000} Hz` |

**Preface:** This specification defines a deterministic, datasheet-grade 8-stage digital signal processing (DSP) pipeline for vocal mastering and dry text-to-speech (TTS) dataset conditioning. It treats mastering as a bounded finishing envelope—never as an upstream audio-restoration stage—and enforces strict separation between commercial tonal mastering profiles and coloration-free TTS/ML conditioning.

### Revision History

| Rev | Date | Author | Summary |
| :--- | :--- | :--- | :--- |
| `1.0.0` | `2026-12-17` | System Designer | Initial implementation blueprint at `f_s = 48000 Hz`. |
| `1.1.0` | `2026-12-17` | System Designer | Expanded ITU-R BS.1770-4 K-weighting bilinear coefficients and Nyquist guards for `24000 Hz` (TTS/Mimi) and `44100 Hz`. |

---

## 1. Plain-Language Summary & Scope

This system conditions mono recorded or synthesized vocal audio into standards-compliant delivery assets across spoken-word audiobooks, commercial music lead vocal stems, broadcast voiceover, and dry TTS/ML reference datasets. It enforces four measurable invariants on every valid output: bounded dynamic range, controlled spectral tilt, standards-compliant integrated loudness, and zero inter-sample digital distortion. The pipeline operates as an 8-stage serial-and-parallel DSP chain supporting `24000 Hz`, `44100 Hz`, and `48000 Hz` sample rates with explicit profile-gated bypasses so that dry TTS reference audio receives uniform loudness and peak protection without harmonic saturation, reverb, or spectral coloration. Upstream capture restoration (broadband de-noising, de-clicking, de-reverberation) and creative mix balancing are outside the boundary of this specification.

---

## 2. Principles, Assumptions & Non-Goals

### Operating Assumptions
- **Sample Rate (`f_s`):** Input audio `MUST` be sampled at `24000 Hz`, `44100 Hz`, or `48000 Hz`, corresponding to the pre-computed bilinear ITU-R BS.1770-4 K-weighting coefficient tables in Stage 7.
- **Nyquist Guard (`0.45 * f_s`):** All biquad center and shelf frequencies (`sub_fc_hz`, `air_fc_hz`) `MUST` remain `<= 0.45 * f_s` (`<= 10800 Hz` at `24000 Hz`) to prevent bilinear warping instability near Nyquist.
- **Internal Numeric Precision:** All internal filter states, envelope followers, and gain accumulators `MUST` execute in IEEE-754 `float64`.
- **Channel Layout:** 1-D mono PCM buffers normalized to full-scale `[-1.0, +1.0]`.
- **Input Signal Validity:** Non-empty and strictly finite (`NaN` and `+/-Inf` rejected before Stage 1).
- **Noise Floor Precondition:** For `SPOKEN_WORD` (ACX) compliance, upstream capture noise floor `MUST` be `<= -60 dBFS`.

### Explicit Non-Goals (`OUT-OF-SCOPE`)
- **Restoration & Artifact Repair (`OUT-OF-SCOPE`):** Broadband de-noising, mains-hum removal, de-clicking, and de-reverberation `MUST` occur upstream.
- **Creative Mixing & Spatial Effects (`OUT-OF-SCOPE`):** Panning, stereo imaging, delay, and reverberation.
- **External Sample-Rate Conversion (`OUT-OF-SCOPE`):** Arbitrary sample-rate conversion outside internal `4x`/`8x` oversampling wrappers in Stages 5 and 8.
- **Lossy Codec Encoding (`OUT-OF-SCOPE`):** AAC, MP3, and Opus encoding are downstream steps.

---

## 3. System / Signal / Data-Flow Architecture

```text
 x[n] (float64 mono, fs in {24000, 44100, 48000} Hz, finite)
  |
  v
+-------------------------------------------------------------------+
| STAGE 1: Linear Prep & Sub-Bass Cleanup                           |
|   DC Blocker (R in [0.995, 0.9995]) -> 2nd-Order Butterworth HPF  |
|   (f_c in [60, 100] Hz, Q = 0.7071, minimum-phase IIR)            |
+-------------------------------------------------------------------+
  |
  v
+-------------------------------------------------------------------+
| STAGE 2: Subtractive / Dynamic EQ             [BYPASS IN DRY_TTS] |
|   RBJ Peaking Bell (Q in [3.0, 8.0], G in [-6.0, 0.0] dB)         |
+-------------------------------------------------------------------+
  |
  v
+-------------------------------------------------------------------+
| STAGE 3: Sibilance Control (De-Esser)         [BYPASS IN DRY_TTS] |
|   4.5-9.0 kHz BP Sidechain -> Lookahead [0.5, 2.0] ms, <= 6 dB GR |
+-------------------------------------------------------------------+
  |
  v
+-------------------------------------------------------------------+
| STAGE 4: Serial & Parallel Dynamics                               |
|   [Non-TTS]: Peak FET -> RMS Opto -> Optional NY Blend (0-30%)    |
|   [DRY_TTS]: RMS Opto Leveler Only (FET & NY Blend Bypassed)      |
+-------------------------------------------------------------------+
  |
  v
+-------------------------------------------------------------------+
| STAGE 5: Harmonic Saturation                  [BYPASS IN DRY_TTS] |
|   4x or 8x Polyphase OS -> Asym tanh(k*(x+b)) -> Decimate -> DC   |
+-------------------------------------------------------------------+
  |
  v
+-------------------------------------------------------------------+
| STAGE 6: Tonal Polish & Additive EQ           [BYPASS IN DRY_TTS] |
|   Monotonic High-Shelf Air Band (10-16 kHz, <= 0.45*fs, 0..+3 dB) |
+-------------------------------------------------------------------+
  |
  v
+-------------------------------------------------------------------+
| STAGE 7: ITU-R BS.1770-4 Loudness Meter & Calibration Loop        |
|   K-Weighting (24 / 44.1 / 48 kHz) -> 400 ms Blocks (75% overlap) |
|   Gates: -70.0 LKFS Abs, -10.0 LU Rel -> Trim Gain G_trim (dB)    |
+-------------------------------------------------------------------+
  |
  v
+-------------------------------------------------------------------+
| STAGE 8: 4x Lookahead True-Peak Limiter & TPDF Quantization       |
|   4x Polyphase ISP Detector -> Lookahead [1.5, 5.0] ms            |
|   Ceiling in [-3.0, -1.0] dBTP -> Optional 16/24-bit TPDF Dither  |
+-------------------------------------------------------------------+
  |
  v
 y[n] (float64 / quantized 16-bit or 24-bit PCM) + Metrics Dict
```

---

## 4. Stage-by-Stage Component Specifications

- **Stage 1 (Linear Prep):** 1st-order DC blocker `H_DC(z) = (1 - z^-1) / (1 - R * z^-1)` (`R in [0.9950, 0.9995]`) + 2nd-order minimum-phase Butterworth HPF (`Q = 0.7071`, `f_c in [60, 100] Hz`).
- **Stage 2 (Subtractive EQ):** RBJ peaking bell (`Q in [3.0, 8.0]`, `G_dB in [-6.0, 0.0] dB`, `f_c <= 0.45 * f_s`). Bypassed in `DRY_TTS`.
- **Stage 3 (De-Esser):** `4500–9000 Hz` bandpass sidechain (`f_c = 6364 Hz`, `Q = 1.414`), `1.0 ms` attack / `25.0 ms` release, lookahead `[0.5, 2.0] ms`, max attenuation `<= 6.0 dB`. Bypassed in `DRY_TTS`.
- **Stage 4 (Serial & Parallel Dynamics):** Peak FET (`0.5–5 ms` atk, `30–80 ms` rel, `4–8:1`) -> RMS Opto (`10–30 ms` atk, `100–300 ms` rel, `2–3:1`) + optional NY parallel blend `beta in [0.00, 0.30]`. `DRY_TTS` runs RMS Opto only.
- **Stage 5 (Harmonic Saturation):** `4x` or `8x` polyphase oversampled `y = (tanh(k*(x+b)) - tanh(k*b)) / k` (`k in [1.0, 2.5]`, `b in [0.00, 0.20]`) + post-shaper DC blocker. Bypassed in `DRY_TTS` and `SPOKEN_WORD`. *(Superseded by `SPEC-DSP-VOCAL-001` LR4 multiband core in `SPEC-DSP-ORCH-001`.)*
- **Stage 6 (Tonal Polish):** Monotonic RBJ high-shelf (`S = 1.0`, `10000` to `min(16000, 0.45 * f_s) Hz`, `0.0` to `+3.0 dB`). Bypassed in `DRY_TTS`.
- **Stage 7 (ITU-R BS.1770-4 K-Weighting & Loudness Trim):** Two-stage bilinear K-weighting cascade + `400 ms` blocks (`75%` overlap), `-70.0 LKFS` absolute gate, `-10.0 LU` relative gate.

### Pre-Computed Bilinear K-Weighting Coefficient Tables (`float64`)

| Sample Rate (`f_s`) | Stage | `b_0` | `b_1` | `b_2` | `a_1` (`a_0 = 1.0`) | `a_2` | Max Passband Error vs. `48 kHz` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`24000 Hz`** | 7a (Shelf) | `1.48790022096228` | `-2.24620546814114` | `0.90490912324644` | `-1.39023460519282` | `0.53683848126040` | `<= +0.0594 dB` (within `+/-0.1 LU`) |
| **`24000 Hz`** | 7b (RLB) | `1.0` | `-2.0` | `1.0` | `-1.98014412622893` | `0.98024281785928` | — |
| **`44100 Hz`** | 7a (Shelf) | `1.53084123005035` | `-2.65097999515473` | `1.16907907992159` | `-1.66365511325602` | `0.71259542807323` | `<= +0.0049 dB` |
| **`44100 Hz`** | 7b (RLB) | `1.0` | `-2.0` | `1.0` | `-1.98916967362980` | `0.98919903578704` | — |
| **`48000 Hz`** | 7a (Shelf) | `1.53512485958697` | `-2.69169618940638` | `1.19839281085285` | `-1.69065929318241` | `0.73248077421585` | `0.0000 dB` (Reference) |
| **`48000 Hz`** | 7b (RLB) | `1.0` | `-2.0` | `1.0` | `-1.99004745483398` | `0.99007225036621` | — |

- **Stage 8 (`4x` Lookahead True-Peak Limiter & TPDF):** `4x` polyphase ISP detector, lookahead `[1.5, 5.0] ms`, release `[30.0, 150.0] ms`, ceiling `[-3.0, -1.0] dBTP`, plus `16/24-bit` TPDF dither (`32-bit` bypasses dither).

---

## 5. Delivery Profile Matrix & Operating Envelope

| Profile | Target Loudness | True-Peak Ceiling | Active Stages | Constraints |
| :--- | :--- | :--- | :--- | :--- |
| `SPOKEN_WORD` | `-16.0 LUFS` (`-18` to `-23 dB RMS`) | `-3.0 dBTP` | S1, S2, S3, S4 (Serial), S7, S8 | Upstream noise floor `<= -60 dBFS` (ACX); zero audible pumping |
| `MUSIC_LEAD` | `-14.0 LUFS` | `-1.0 dBTP` | S1–S8 (Full chain + NY blend) | Preserve `8–14 dB` crest factor for downstream master bus |
| `BROADCAST_VO` | `-23.0 LUFS` (EBU R128) | `-2.0 dBTP` | S1–S4, S6, S7, S8 | Strict gated LUFS & LRA compliance; `0.0 dBTP` hard boundary |
| `DRY_TTS` | `-19.0 LUFS` | `-3.0 dBTP` | S1, S4 (Opto only), S7, S8 | Zero reverb, zero saturation, zero tonal coloration |

### Operating Invariants & Honest `TBD` Boundaries
- **Invariants:** Output `4x` true peak never exceeds `tp_ceiling_dbtp`; `DRY_TTS` forbids saturation, air shelf, parallel blend, and subtractive EQ; all biquads enforce `<= 0.45 * f_s`; explicit `rng_seed` yields bit-identical output.
- **Fault Handling:** Invalid rates, out-of-range parameters, Nyquist violations, or non-finite inputs raise `ValueError` immediately. Silent inputs (`<= -70.0 LKFS`) receive `0.0 dB` trim.
- **`TBD` Regions:** Sample rates outside `{24000, 44100, 48000} Hz`, real-time streaming chunk handoff (`64–128` samples), and stereo/multichannel linked detection.

### Normative References
- ITU-R BS.1770-4, EBU R128 / EBU Tech 3341, Brecht De Man (AES 145th Convention, 2018), AES TD1008, ACX Audio Submission Requirements, Robert Bristow-Johnson Audio EQ Cookbook.
- Coordinated into the 10-slot repo pipeline by [`SPEC-DSP-ORCH-001.md`](SPEC-DSP-ORCH-001.md) (`vocal_pipeline_orch.py` and `src/audio/dsp.rs`).
