# End-to-End Vocal & TTS Audio Pipeline Orchestration — Formal Specification (SPEC-DSP-ORCH-001)

Unified 10-slot deterministic blueprint reconciling `SPEC-DSP-VOCAL-001` (Rev 0.1.0) and `SPEC-DSP-VOCAL-002` (Rev 1.1.0) across the TTS tensor-extraction boundary and standalone vocal profiles.

---

## 1. Document Control & Revision History

| Field | Value |
| :--- | :--- |
| **Document ID** | `SPEC-DSP-ORCH-001` |
| **Version & Status** | `1.1.0 · ACTIVE` |
| **Effective Date** | `2026-12-20` |
| **Audience** | Designers (Audio DSP, Application, TTS) |
| **Coordinates** | `SPEC-DSP-VOCAL-001` (Rev 0.1.0), `SPEC-DSP-VOCAL-002` (Rev 1.1.0) |
| **Standard** | `SPEC-META-001` (Hardware-Datasheet Blueprint) |
| **Canonical Slots** | `S0–S9` (10 deterministic slots across 6 profiles) |

**Preface:** This specification defines a single conflict-free orchestration graph uniting artificial vocal warming (`SPEC-DSP-VOCAL-001`) and vocal mastering/TTS conditioning (`SPEC-DSP-VOCAL-002`). Designers MUST NOT chain both specifications back-to-back; doing so duplicates DC blocking, mud cuts, de-essing, compression, and saturation. Every physical DSP operation executes at most once in a deterministic slot, with strict linear isolation ahead of neural TTS speaker-embedding extraction.

> **Repo Implementation Note (Errata E-01 & E-02):** In the live repo (`vocal_pipeline_orch.py` and `src/audio/dsp.rs`), two cross-spec errata logged in [`SPEC-TTS-MLP-001.md`](SPEC-TTS-MLP-001.md) are already resolved: `max_air_hz` uses `min(AIR_FC_MAX_HZ, nyq_guard_hz)`, and `48 -> 24 kHz` decimation runs strictly **before** Slot S8/S9 true-peak limiting and TPDF dither.

### Revision History

| Rev | Date | Author | Summary |
| :--- | :--- | :--- | :--- |
| `1.1.0` | `2026-12-20` | Humiditron & Gemini | Added 6th Rust playback profile `RAW_CLONE` (`raw-clone` / `MasterProfile::RawClone`): transparent DC block (`R = 0.9975`) + linear `-18.0 LUFS` (`[-18.0, +6.0] dB` trim) + `-1.5 dBTP` guard bypassing S2–S7 EQ/dynamics/saturation, promoted to golden default in `scripts/`. |
| `1.0.0` | `2026-12-17` | DSP Architecture Designer | Unified 10-slot execution graph, TTS boundary split, 24000 Hz warming bridge, consolidated ratings, and runnable reference orchestrator. |

---

## 2. Plain-Language Summary & Scope

This blueprint specifies when, where, how, and by how much every vocal conditioning and mastering stage runs across both sides of a neural TTS pipeline and across standalone spoken or sung vocal deliveries. Reference audio entering a TTS speaker encoder (`PRE_EXTRACT`) receives strictly linear cleanup, RMS leveling, `-19.0 LUFS` calibration, and `-3.0 dBTP` true-peak limiting with zero harmonic coloration or EQ. Raw audio leaving a TTS synthesizer may take either the transparent **`RAW_CLONE`** playback path (`raw-clone`, golden default in `scripts/`: DC block + linear `-18.0 LUFS` trim + `-1.5 dBTP` true-peak guard, bypassing S2–S7 EQ/dynamics/saturation with `0.0 % THD`) or the colored **`POST_GEN_TTS`** / standalone mastering profiles (`SPOKEN_WORD`, `BROADCAST_VO`, `MUSIC_LEAD`) combining band-limited nonlinear warming from `SPEC-DSP-VOCAL-001` with serial dynamics, loudness calibration, and `4x` true-peak limiting from `SPEC-DSP-VOCAL-002`. When `24000 Hz` audio requires nonlinear warming, Slot S0 explicitly upsamples internally to `48000 Hz` so the warming crossover never operates below its characterized `44100 Hz` floor.

---

## 3. Principles, Assumptions & Non-Goals

### Precedence & Invariants (ACTIVE)
- **Single-Pass Deduplication:** Each physical mechanism (DC blocker, HPF, mud EQ, de-esser, saturator, compressor) SHALL execute in exactly one canonical slot.
- **TTS Boundary Split:** `SPEC-DSP-VOCAL-002` governs `PRE_EXTRACT` strictly (`0.0 % THD`, zero coloration); `SPEC-DSP-VOCAL-001` nonlinear warming applies only after synthesis in `POST_GEN_TTS` or standalone vocal paths.
- **Sample-Rate Bridge:** `PRE_EXTRACT` and linear-only paths operate natively at `{24000, 44100, 48000} Hz` with a `<= 0.45 * f_s` Nyquist guard. Any path engaging Slot S5 warming on `24000 Hz` input MUST upsample `24000 Hz -> 48000 Hz` at Slot S0; native `24000 Hz` warming is `TBD`.
- **A/B Loudness Match:** Auditioning comparisons between dry and warmed paths MUST match integrated loudness within `+/- 0.1 dB LUFS` (ISO 226:2023).
- **Input Signal Assumptions:** Input audio MUST be a non-empty, finite 1-D mono floating-point array (processed internally in `float64`) sampled at `24000 Hz`, `44100 Hz`, or `48000 Hz`.

### Explicit Exclusions (`OUT-OF-SCOPE`)
- **Naive Serial Chaining:** Running `SPEC-DSP-VOCAL-001` followed by `SPEC-DSP-VOCAL-002` verbatim is prohibited; it compounds `250–500 Hz` mud cuts, double-limits crests, and re-excites `5.0–8.5 kHz` sibilance.
- **Pre-Extraction Nonlinearities:** Saturation, spectral tilt, additive air shelves, and FET peak clipping MUST NOT run ahead of TTS acoustic tensor extraction.
- **Jiles-Atherton Hysteresis:** Implicit ferromagnetic ODE solving is excluded in favor of bounded oversampled waveshapers.
- **Neural Restoration on Clean TTS:** Broadband de-noising, de-clicking, and de-reverberation remain upstream capture tasks.
- **Room IR on `PRE_EXTRACT`:** Micro-ambience convolution MUST remain `0.0 %` prior to TTS encoding to prevent vocoder reflection artifacts.

---

## 4. Master Signal-Flow Architecture

```text
================================================================================
DOMAIN A: PRE-EXTRACTION & ENTRY GATE (24000 / 44100 / 48000 Hz, float64 mono)
================================================================================
  [Input Mono float64]
           |
           v
  +----------------------------------------------------------+
  | S0 · Validation, Sample-Rate Gate & 2x Bridge [ORCH]     |
  |   Finite 1-D guard; 24000 -> 48000 Hz if S5 active       |
  +----------------------------------------------------------+
           |
           v
  +----------------------------------------------------------+
  | S1 · Linear Prep & Sub-Bass Cleanup [002 S1]             |
  |   DC Blocker (R=0.9975) -> 2nd-Order HPF (60–100 Hz)     |
  +----------------------------------------------------------+
           |                                   |
           | (Colored mastering profiles)      | (Linear Bypass Rail:
           |                                   |  PRE_EXTRACT skips S2–S5, S7;
           |                                   |  RAW_CLONE skips S2–S7 & HPF)
  + - - - -v- - - - - - - - - - - - - - - - +  |
  | TTS SPEAKER ENCODER / SYNTHESIS BOUNDARY|  |
  | Path A exits S9 -> encoder;             |  |
  | Path B enters S0 post-synthesis         |  |
  + - - - -|- - - - - - - - - - - - - - - - +  |
           |                                   |
===========v===================================|================================
DOMAIN B: POST-GENERATION & VOCAL MASTERING    |
===============================================|================================
  +-----------------------------------------+  |
  | S2 · Subtractive Mud EQ [002 S2 + 001]  |  |
  |   RBJ Bell (300–420 Hz, Q 3–8, -6..0dB) |  |
  +-----------------------------------------+  |
           |                                   |
           v                                   |
  +-----------------------------------------+  |
  | S3 · Lookahead De-Esser [002 S3]        |  |
  |   4.5–9.0 kHz BP SC, 0.5–2 ms LA, <=-6dB|  |
  +-----------------------------------------+  |
           |                                   |
           v                                   |
  +-----------------------------------------+  |
  | S4 · Spectral Tilt & 3–5 kHz Bell [001] |  |
  |   Tilt -1.5..-0.3 dB/oct + 3–5 kHz cut  |  |
  +-----------------------------------------+  |
           |                                   |
           v                                   |
  +-----------------------------------------+  |
  | S5 · LR4 3-Band Warming Core [001 S3-6] |  |
  |   150 Hz / 4.0 kHz XO -> 4x OS Shaper   |  |
  |   -> 10 Hz DC Block -> Wet Blend        |  |
  +-----------------------------------------+  |
           |                                   |
           +-----------------+-----------------+
                             |
                             v
  +----------------------------------------------------------+
  | S6 · Serial FET -> RMS Opto + NY Blend [002 S4]          |
  |   PRE_EXTRACT & POST_GEN_TTS: Opto only; else serial+NY  |
  +----------------------------------------------------------+
           |                                   |
           | (Non-PRE_EXTRACT)                 | (PRE_EXTRACT skips S7)
           v                                   |
  +-----------------------------------------+  |
  | S7 · Air Shelf & Micro-Ambience IR      |  |
  |   10–16 kHz (+0..3 dB) + IR 0–8 %       |  |
  +-----------------------------------------+  |
           |                                   |
           +-----------------+-----------------+
                             |
                             v
  +----------------------------------------------------------+
  | S8 · ITU-R BS.1770-4 Loudness Meter & Trim [002 S7]      |
  |   K-Weighted LUFS calibration (0.0 dB if gated silent)   |
  +----------------------------------------------------------+
           |
           v
  +----------------------------------------------------------+
  | S9 · 4x Lookahead True-Peak Limiter & TPDF [002 S8]      |
  |   -3.0 to -1.0 dBTP ceiling + 16/24-bit TPDF dither      |
  +----------------------------------------------------------+
           |
           v
  [Output Mono PCM / float64 + Telemetry Dict]
```

---

## 5. Stage-by-Stage Execution Order & Component Specifications

- **Slot S0 · Validation, Sample-Rate Gate & 2x Bridge:** Validates non-empty finite 1-D input, `fs_hz in {24000, 44100, 48000} Hz`, `f_c <= 0.45 * f_s,eff`, and `PRE_EXTRACT` purity. Upsamples `24000 -> 48000 Hz` via 2x polyphase FIR whenever Slot S5 warming is active.
- **Slot S1 · Linear Prep & Sub-Bass Cleanup:** 1st-order DC blocker `H_DC(z) = (1 - z^-1) / (1 - R * z^-1)` (`R = 0.9975`) + 2nd-order minimum-phase Butterworth HPF (`Q = 0.7071`, `f_c = 70–85 Hz`).
- **Slot S2 · Subtractive Mud & Resonance EQ:** Bypassed in `PRE_EXTRACT`. Minimum-phase RBJ peaking bell (`300–420 Hz`, `Q = 4.5`, `-6.0` to `0.0 dB`).
- **Slot S3 · Pre-Nonlinear Lookahead De-Esser:** Bypassed in `PRE_EXTRACT`. `4.5–9.0 kHz` bandpass sidechain (`f_c = 6363.96 Hz`, `Q = 1.4142`), `1.0 ms` attack / `25.0 ms` release, `1.0 ms` lookahead, max `-6.0 dB` GR.
- **Slot S4 · Linear Spectral Tilt & Dynamic 3–5 kHz Bell:** Bypassed in `PRE_EXTRACT`. 1st-order high-shelf tilt (`-1.5` to `0.0 dB/oct`, pivot `800 Hz`) + `3.8 kHz` (`Q = 1.4`) upper-mid peaking cut.
- **Slot S5 · LR4 3-Band Warming Core & Post-Shaper DC Blocker:** Bypassed in `PRE_EXTRACT` and `BROADCAST_VO`. 24 dB/oct LR4 crossover (`150 Hz` / `4.0 kHz`), `4x` oversampled core band into `POLY_H2_H3` or `ASYM_TANH`, downsampled, `10 Hz` post-shaper DC blocker, blended wet/dry, and summed in-phase with low and high bands.
- **Slot S6 · Unified Serial & Parallel Dynamics:** Bypassed in `RAW_CLONE`. `PRE_EXTRACT` and `POST_GEN_TTS` run RMS Opto only (`15 ms` atk / `180 ms` rel, `2.0–2.5:1`). `SPOKEN_WORD`, `BROADCAST_VO`, and `MUSIC_LEAD` engage serial Peak FET (`1.5 ms` / `50 ms`, `4.0:1`) -> RMS Opto + optional NY parallel blend (`0–15%`).
- **Slot S7 · Post-Dynamics Air Shelf & Micro-Ambience IR:** Bypassed in `PRE_EXTRACT` and `RAW_CLONE`. Monotonic RBJ high-shelf (`10–16 kHz <= 0.45 * f_s,eff`, `0` to `+3.0 dB`) + optional `18 ms` early-reflection IR (`0%` TTS/Broadcast, `2%` Spoken, `6%` Music).
- **Slot S8 · ITU-R BS.1770-4 Loudness Meter & Trim:** Bilinear K-weighting cascade (`24/44.1/48 kHz`), `400 ms` blocks with `75%` overlap, `-70.0 LKFS` absolute and `-10.0 LU` relative gates, linear trim to target LUFS (`0.0 dB` if gated silent; clamped to `[-18.0, +6.0] dB` for `PRE_EXTRACT`, `RAW_CLONE`, and `POST_GEN_TTS`).
- **Slot S9 · 4x Lookahead True-Peak Limiter & TPDF Dither:** `4x` polyphase ISP detector, `2.0 ms` lookahead, `60.0 ms` release, `-3.0` to `-1.0 dBTP` ceiling + `16/24-bit` TPDF dither (`32-bit` float bypasses dither).

### Profile Routing & Bypass Matrix

| Profile | S2–S4 (Mud / De-Ess / Tilt) | S5 (Warming Core) | S6–S7 (Dynamics / Air / IR) | S8–S9 (LUFS / dBTP) |
| :--- | :--- | :--- | :--- | :--- |
| `PRE_EXTRACT` | BYPASS | BYPASS (`0.0 % THD`) | Opto only; Air/IR OFF | `-19.0 / -3.0` |
| `RAW_CLONE` *(Rust golden default)* | BYPASS | BYPASS (`0.0 % THD`) | BYPASS (DC-only S1; Opto/FET/Air/IR OFF) | `-18.0 / -1.5` |
| `POST_GEN_TTS` | `-1.5 dB` / `-2.5 dB` / `-0.4 dB/oct` | Poly H2/H3 (`25 %` wet) | Opto only; Air `+0.8 dB`; IR `0 %` | `-16.0 / -1.5` |
| `SPOKEN_WORD` | `-2.0 dB` / `-3.0 dB` / `-0.6 dB/oct` | Asym tanh (`30 %` wet) | FET->Opto; Air OFF; IR `2 %` | `-16.0 / -3.0` |
| `BROADCAST_VO` | `-2.5 dB` / `-4.0 dB` / `-0.5 dB/oct` | BYPASS (opt. Poly) | FET->Opto + `10 %` NY; Air `+1.0 dB`; IR `0 %` | `-23.0 / -2.0` |
| `MUSIC_LEAD` | `-3.0 dB` / `-3.5 dB` / `-0.7 dB/oct` | Asym tanh (`100 %` wet) | FET->Opto + `15 %` NY; Air `+1.5 dB`; IR `6 %` | `-14.0 / -1.0` |

---

## 6. Consolidated Master Parameter, Tolerance & Ratings Table

| Parameter (Symbol) | Spec | Nominal | Min–Max (Unit) | Risk if Exceeded |
| :--- | :--- | :--- | :--- | :--- |
| Input sample rate (`f_s`) | ORCH | `48000` | `24000, 44100, 48000 Hz` | Missing K-weight table or warp |
| Warming core rate (`f_s,eff`) | 001 | `48000` | `44100–48000 Hz` | Uncharacterized LR4 aliasing (`TBD`) |
| Nyquist guard (`f_nyq`) | 002 | `0.45 * f_s` | `<= 0.45 * f_s Hz` | Biquad pole instability |
| Entry DC pole (`R_dc`) | 002 | `0.9975` | `0.9950–0.9995` (unitless) | Fundamental loss or slow settle |
| HPF cutoff (`f_c,hp`) | 002 | `80.0` | `60.0–100.0 Hz` | Thin chest tone or sub-bass pump |
| Mud bell Q / gain (`Q_sub`, `G_sub`) | 002+001 | `4.5 / -2.0` | `3.0–8.0 / -6.0–0.0 dB` | Filter ringing or hollow midrange |
| De-esser GR / LA (`GR_de`, `t_la`) | 002 | `-3.0 / 1.0` | `-6.0–0.0 dB / 0.5–2.0 ms` | Lisp distortion or missed `/s/` edge |
| Tilt slope (`S_tilt`) | 001 | `-0.6` | `-1.5–0.0 dB/oct` | Muffled consonant articulation |
| Dynamic 3–5 kHz cut (`G_3k5`) | 001 | `-2.0` | `-4.0–0.0 dB` | Recessed vocal presence |
| LR4 crossover (`f_lo / f_hi`) | 001 | `150 / 4000` | `110–200 / 3000–5000 Hz` | Sub-f0 mud or sibilant IMD grit |
| Asym tanh (`g / b`) | 001 | `1.6 / 0.25` | `1.1–2.5 / 0.05–0.45` | Audible fuzz or asymmetric clip |
| Poly H2/H3 (`a_2 / a_3`) | 001 | `0.08 / 0.06` | `0.02–0.18 / 0.02–0.25` | Tubby bloom or foldback |
| Shaper OS / post-DC (`M_os`, `f_dc`) | 001 | `4x / 10.0` | `2, 4, 8x / 5.0–20.0 Hz` | Aliasing foldback or DC wander |
| FET atk / rel / ratio | 002 | `1.5 / 50 / 4.0` | `0.5–5 ms / 30–80 ms / 4–8:1` | Transient dulling or IMD |
| Opto atk / rel / ratio | 002 | `15 / 180 / 2.5` | `10–30 ms / 100–300 ms / 2–3:1` | Breath pumping artifacts |
| Parallel NY blend (`beta`) | 002 | `0.10` | `0.00–0.30` (ratio) | Elevated noise floor & breaths |
| Air shelf (`f_air / G_air`) | 002 | `12000 / +1.5` | `10–16 kHz (<= 0.45 * f_s) / 0–3 dB` | Sibilance resurgence or warp |
| Micro-ambience IR (`ir_wet`) | 001 | `0.00` (TTS) | `0.00–0.08` (ratio) | Vocoder hollowness if `> 0` pre-TTS |
| Limiter ceiling / LA (`L_tp`, `t_la`) | 002 | `-1.5 / 2.0` | `-3.0` to `-1.0 dBTP` / `1.5–5.0 ms` | DAC/codec inter-sample clipping |
| A/B loudness tolerance | 001 | `0.0` | `-0.1` to `+0.1 dB LUFS` | Loudness-biased warmth judgment |

---

## 7. Live Implementation & Operating Envelope

The full runnable Python 3 orchestrator (with Erratum E-01 fixed, CLI batch driver, and `--self-test`) lives in [`vocal_pipeline_orch.py`](../../vocal_pipeline_orch.py), and the native Rust mirror (including `MasterProfile::RawClone`, the default playback profile in `scripts/_common.ps1` after beating `POST_GEN_TTS` on clone-fidelity benchmarks by `+0.195` UTMOS and `-2.25 dB` MCD across 6/6 prompts) lives in [`src/audio/dsp.rs`](../../src/audio/dsp.rs).

### Operating Invariants & Failure Modes
- **Single-Pass Deduplication:** Every overlapping mechanism from `SPEC-DSP-VOCAL-001` and `SPEC-DSP-VOCAL-002` maps to one canonical slot.
- **Encoder Purity:** `validate_orchestration()` structurally rejects any non-zero EQ, tilt, de-esser, saturator, FET, NY blend, air shelf, or IR on `PRE_EXTRACT` before buffer allocation.
- **24 kHz K-Weighting Offset:** On linear-only `24000 Hz` paths, bilinear K-weighting exhibits `<= +0.0594 dB` passband deviation vs. `48000 Hz` (within EBU Tech 3341 `+/- 0.1 LU`).
- **Lookahead Latency:** Active Slots S3 and S9 add causal delay `2.0–7.0 ms`; callers SHOULD append matching tail zero-padding to avoid truncating utterance endings.
- **Honest Boundary Disclosure (`TBD`):** Native `24000 Hz` warming (bridged to `48000 Hz` instead), stateful streaming callback overlap-add (`64–128` samples), and linked stereo/multichannel detection remain `TBD`.

---

## 8. Appendices

### Appendix A: Conflict Resolution Ledger (`001` vs. `002`)

| Discrepancy | Ruling | Rationale |
| :--- | :--- | :--- |
| `DRY_TTS` saturation (`001` `0.3–1.2%` H2 vs. `002` forbidden) | Split across TTS boundary: `PRE_EXTRACT = 0.0%`; `POST_GEN_TTS = Poly H2/H3 (25% wet)` | Preserves neural speaker-encoder timbre invariance while restoring harmonic fullness during playback. |
| Sample rate (`001 >= 44100 Hz` vs. `002 24/44.1/48 kHz`) | Native `24000 Hz` for linear paths; Slot S0 `2x` bridge to `48000 Hz` when Slot S5 is active | Prevents uncharacterized LR4 warping and harmonic aliasing near `12000 Hz` Nyquist. |
| Duplicate saturator (`001` LR4 multiband vs. `002` broadband) | Slot S5 uses `001` LR4 multiband core; `002` Stage 5 is superseded | Band-limiting `[150 Hz, 4000 Hz]` eliminates sub-fundamental mud and sibilant IMD. |
| Duplicate mud EQ, de-esser, DC blocker & compressor | Single execution in Slots S1, S2, S3, and S6 (with dedicated post-shaper DC block in S5) | Eliminates compounded phase shift, double mud cuts, and collapsed vocal crest factor. |

### Appendix B: Normative References

1. [`SPEC-DSP-VOCAL-001.md`](SPEC-DSP-VOCAL-001.md) (Rev 0.1.0) — Vocal Warming & Pre-Processing DSP Pipeline Formal Specification.
2. [`SPEC-DSP-VOCAL-002.md`](SPEC-DSP-VOCAL-002.md) (Rev 1.1.0) — Vocal Mastering & TTS Conditioning DSP Pipeline Formal Specification.
3. [`SPEC-TTS-MLP-001.md`](SPEC-TTS-MLP-001.md) (Rev 1.1.0) — Emotion Conditioning MLP & TTS Pipeline Integration Formal Specification.
4. ITU-R BS.1770-4, EBU R128 / EBU Tech 3341, ISO 226:2023.
