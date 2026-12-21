# Vocal Warming & Pre-Processing DSP Pipeline — Formal Specification (SPEC-DSP-VOCAL-001)

| Field | Value |
| :--- | :--- |
| **Document ID** | `SPEC-DSP-VOCAL-001` |
| **Version** | `0.1.0` |
| **Status** | `DRAFT` |
| **Effective Date** | `2026-12-17` |
| **Audience** | Audio DSP Designers, Application Developers |
| **Applicability** | Application-layer vocal warming and speech/vocal pre-processing DSP chains |

**Preface:** This specification defines a deterministic, hardware-datasheet-style blueprint for artificial vocal warming and pre-processing. Every acoustic mechanism is bounded by explicit frequency bands, transfer equations, harmonic targets, aliasing limits, and safe operating ratings so designers can implement predictable vocal conditioning without introducing low-mid mud, DC drift, sibilant intermodulation, or inharmonic aliasing.

### Revision History

| Rev | Date | Author | Summary |
| :--- | :--- | :--- | :--- |
| `0.1.0` | `2026-12-17` | DSP Architecture | Initial formalization of psychoacoustic frequency map, nonlinear waveshaper math, aliasing control, profile matrix, and Python reference implementation. |

---

## 1. Plain-Language Summary & Scope

This system conditions monaural or channel-independent vocal audio signals to produce perceived vocal warmth through a five-part acoustic balance rather than a broadband low-frequency boost: fundamental low-mid support (`120–250 Hz`), a downward spectral tilt aligned with natural human long-term average speech spectra (`-6.0` to `-9.0 dB/oct` above `1.0 kHz`), controlled low-order harmonic generation dominated by the second harmonic (`H2`) over the third (`H3`), soft-knee transient peak rounding, and dynamic attenuation of upper-mid ear-canal resonances (`3.0–5.0 kHz`). All nonlinear processing is isolated to a phase-aligned core vocal band (`150 Hz` to `4.0 kHz` nominal) with explicit aliasing suppression and DC-offset removal.

---

## 2. Principles, Assumptions & Non-Goals

### Operating Assumptions
- **Sample Rate (`f_s`):** Nominal `48000 Hz` (`44100 Hz` permitted with recalculated coefficients; operation below `44100 Hz` is `TBD` — bridged to `48000 Hz` by `SPEC-DSP-ORCH-001` Slot S0).
- **Sample Representation:** IEEE 754 `float64` normalized to `[-1.0, +1.0]` (`0.0 dBFS`).
- **Loudness-Matched Evaluation Invariant:** Any A/B auditioning between dry and processed paths `MUST` match integrated loudness (LUFS) within `+/- 0.1 dB` (ISO 226:2023).

### Explicit Non-Goals (`OUT-OF-SCOPE`)
- **Full Jiles-Atherton Ferromagnetic Hysteresis (`OUT-OF-SCOPE`):** Excluded in favor of bounded oversampled `tanh` / polynomial shapers.
- **Sub-Bass Boosting Below `80 Hz` (`OUT-OF-SCOPE`):** Energy below `80 Hz` carries mechanical rumble rather than chest body.
- **Room Ambience on Dry TTS Reference Clips (`OUT-OF-SCOPE`):** `ir_wet = 0.0 %` strictly on Dry TTS Reference clips so neural vocoders never encode room reflections into phonemes.
- **Neural Post-Filtering, Pitch Shifting, and Formant Warping (`OUT-OF-SCOPE`).**

---

## 3. Signal-Flow Architecture

```text
 x[n] (float64, [-1.0, +1.0], f_s = 48 kHz)
  |
  v
+-------------------------------------------------------------------------+
| STAGE 1: Input Validation & Pre-Conditioning                            |
|   Finite-sample guard; optional mud dip (320-420 Hz); pre-de-esser      |
+-------------------------------------------------------------------------+
  |
  v
+-------------------------------------------------------------------------+
| STAGE 2: Linear Spectral Tilt & Dynamic Upper-Mid Control               |
|   Tilt S_tilt (-0.3 to -1.5 dB/oct @ 650-1000 Hz) + 3-5 kHz bell        |
+-------------------------------------------------------------------------+
  |
  v
+-------------------------------------------------------------------------+
| STAGE 3: 4th-Order Linkwitz-Riley (LR4) 3-Band Crossover (24 dB/oct)    |
|   Low XO: f_lo = 150 Hz  |  High XO: f_hi = 4.0 kHz                     |
+----------+-----------------------------------+--------------------------+
           | Low (< f_lo)                      | High (> f_hi)
           | [Linear Bypass]                   | [Linear Bypass]
           |                                   |
           |        Core Band [f_lo, f_hi]     |
           |                 v                 |
           |   +---------------------------+   |
           |   | STAGE 4 & 5: Nonlinear    |   |
           |   |  Upsample M_os (or ADAA1) |   |
           |   |  Unity-slope Waveshaper   |   |
           |   |  Downsample M_os          |   |
           |   | STAGE 6: 10 Hz DC Blocker |   |
           |   |  Parallel Wet/Dry Blend   |   |
           |   +-------------+-------------+   |
           |                 |                 |
           v                 v                 v
+-------------------------------------------------------------------------+
| STAGE 7: In-Phase Summation, Envelope Rounding & Profile IR             |
|   3-band sum -> soft-knee comp -> micro-ambience IR (0% TTS, 0-8% else) |
+-------------------------------------------------------------------------+
```

---

## 4. Core-Band Nonlinear Waveshaper Topologies (Stage 4)

Every waveshaper satisfies unity small-signal slope `y'(0) = 1.0` and `y(0) = 0.0`:

1. **Asymmetric `tanh` (Primary Vocal Saturator):**
   `y(x) = [tanh(g * x + b) - tanh(b)] / [g * (1 - tanh^2(b))]` (`g = 1.6`, `b = 0.25` nominal).
2. **Quadratic & Cubic Polynomial (Band-Limited / Low CPU):**
   `y(x) = x_c + a_2 * x_c^2 - a_3 * x_c^3`, `x_c = clip(x, -x_max, +x_max)`, `x_max <= 1 / sqrt(3 * a_3)` (`a_2 = 0.08`, `a_3 = 0.06` nominal; zero `H4`/`H5` energy).
3. **Piecewise Soft-Knee Exponential Triode (Tube Character):**
   `y(x) = (1 - exp(-k_pos * x)) / k_pos` for `x >= 0`; `(exp(k_neg * x) - 1) / k_neg` for `x < 0` (`k_pos = 2.2`, `k_neg = 0.7`).
4. **Symmetric Soft Saturation + Tape Voicing:**
   `y(x) = tanh(g * x) / g` (`g = 1.8`, even harmonics cancelled, dense `H3`).

### Aliasing Control (Stage 5) & DC Blocker (Stage 6)
- **Mode A (Polyphase FIR Oversampling):** `M_os = 4x` nominal (`2x–8x`, `90–110+ dB` stopband).
- **Mode B (`ADAA1`):** `y[n] = (F_1(u[n]) - F_1(u[n-1])) / (u[n] - u[n-1])` for `|du| > eps_adaa` (`1e-5`), else midpoint `f((u[n] + u[n-1]) / 2)`, with overflow-safe `F_1(u) = |u| + ln(1 + exp(-2|u|)) - ln(2)`.
- **Post-Shaper DC Blocker:** `y_dc[n] = y[n] - y[n-1] + R * y_dc[n-1]`, `R = exp(-2 * pi * f_dc / f_s)`, `f_dc = 10.0 Hz` nominal (`5.0–20.0 Hz`).

---

## 5. Parameter Ratings & Measured Harmonic Benchmarks (`1 kHz`, `-6 dBFS`, `48 kHz`)

| Topology & Nominal Settings | `H2` (`2 kHz`) | `H3` (`3 kHz`) | `THD` | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Asym `tanh` (`g=1.6`, `b=0.25`) | `-22.2 dBc` | `-28.0 dBc` | `8.76 %` | `H2` leads `H3` by `+5.8 dB` |
| Triode exp (`k_pos=2.2`, `k_neg=0.7`) | `-22.3 dBc` | `-25.5 dBc` | `9.45 %` | `H2` leads `H3` by `+3.2 dB` |
| Polynomial (`a_2=0.08`, `a_3=0.06`) | `-33.9 dBc` | `-48.4 dBc` | `2.06 %` | `H4`/`H5 < -230 dBc` |
| Tape sym `tanh` (`g=1.8`) | `-214.0 dBc` | `-25.0 dBc` | `5.64 %` | Even harmonics cancelled |
| ADAA1 `tanh` (`g=1.8`, `eps_adaa=1e-5`) | Cancelled | `-25.1 dBc` | `5.59 %` | `H5 = -48.3 dBc` |

### Key Parameter Limits
- `f_s`: `44100–192000 Hz` (`< 44100 Hz` is `TBD`; bridged to `48000 Hz` in `SPEC-DSP-ORCH-001`)
- `g`: `1.1–2.5` (nom `1.6`); `b`: `0.05–0.45` (nom `0.25`)
- `a_2`: `0.02–0.18` (nom `0.08`); `a_3`: `0.02–0.25` (nom `0.06`)
- `f_lo / f_hi`: `110–200 Hz` (nom `150 Hz`) / `3000–5000 Hz` (nom `4000 Hz`)
- `f_dc`: `5.0–20.0 Hz` (nom `10.0 Hz`); `S_tilt`: `-1.5` to `-0.3 dB/oct`; `G_3k5`: `-4.0` to `-1.0 dB`; `ir_wet`: `0.00` (TTS) to `0.08` (Sung).

### Normative References
1. ISO 226:2023, Byrne et al. (1994) LTAS, Parker/Zavalishin/Le Bivic (2016) ADAA, Jiles & Atherton (1986), Chowdhury (2019).
2. Unified into Slot S5 of [`SPEC-DSP-ORCH-001.md`](SPEC-DSP-ORCH-001.md) (`vocal_pipeline_orch.py` and `src/audio/dsp.rs`).
