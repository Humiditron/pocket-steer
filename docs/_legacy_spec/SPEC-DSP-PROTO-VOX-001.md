# Proto-VOX Android Voice-Box DSP — Formal Specification (SPEC-DSP-PROTO-VOX-001)

Frozen character-DSP blueprint specifying the approved **Proto-VOX (`#3`)** android voice-box processor for **Word Gremlin (`v0.1.3+`)**, designed to operate strictly post-synthesis ahead of `SPEC-DSP-ORCH-001` loudness calibration and true-peak limiting.

---

## 1. Document Control & Revision History

| Field | Value |
| :--- | :--- |
| **Document ID** | `SPEC-DSP-PROTO-VOX-001` |
| **Version & Status** | `1.0.0 · FROZEN` |
| **Effective Date** | `2026-12-19` |
| **Audience** | Designers (Audio DSP, Rust/Tauri Application, TTS) |
| **Coordinates** | `SPEC-DSP-ORCH-001` (Rev 1.0.0), Word Gremlin `v0.1.3+` Audio FX Pipeline |
| **Standard** | `SPEC-META-001` (Hardware-Datasheet Blueprint) |
| **Canonical Stages** | `P0–P5` (entry validation, 4 core character stages, host/standalone output hand-off) |

### Revision History

| Rev | Date | Author | Summary |
| :--- | :--- | :--- | :--- |
| `1.0.0` | `2026-12-19` | DSP Architecture Designer | Frozen `#3` Proto-VOX voice-box specification after multi-take auditioning; chirps and sandbox extensions excluded. |

---

## 2. Plain-Language Summary & Scope

Proto-VOX gives synthesized speech a half-finished android voice-box character — metallic membrane rattle, subtle housing resonance, moderately focused voice-box bandwidth, and occasional voiced-only memory glitches — while preserving clarity and avoiding narrow AM-radio/telephone thinness.

Two operating modes share the exact same core chain (`P0–P4`):

- **Word Gremlin Host Mode (Production):** Runs `P0–P4` strictly after neural TTS waveform synthesis and hands the `f64` buffer directly to `SPEC-DSP-ORCH-001` Slots `S8` (BS.1770-4 loudness calibration) and `S9` (`4x` true-peak limiting and TPDF dither). Stage `P5` is omitted to avoid double-limiting.
- **Standalone / Offline Mode (Sandbox & Batch CLI):** Runs `P0–P4` followed by `P5` (`tanh` soft limiter and `-1.00 dBFS` peak normalization) for direct WAV auditioning without an external mastering chain.

---

## 3. Principles, Assumptions & Explicit Exclusions (`OUT-OF-SCOPE`)

### Precedence & Invariants (ACTIVE)

- **Post-Synthesis Isolation:** Proto-VOX SHALL execute strictly after TTS waveform generation. It MUST NOT execute prior to `PRE_EXTRACT` speaker-embedding extraction (`0.0 % THD` encoder purity invariant in `SPEC-DSP-ORCH-001`).
- **Zero External DSP Dependencies:** The production Rust implementation uses pure IEEE-754 `f64` arithmetic and `std` only, with `unsafe_code = "deny"` and no `unwrap()` or `expect()` on fallible runtime paths.
- **Single-Pass Limiting:** In Word Gremlin Host Mode, `P5` MUST be bypassed so audio passes through exactly one limiter (`SPEC-DSP-ORCH-001` Slot `S9`).
- **Deterministic Reproducibility:** Given identical input samples, parameters, and `seed: u64`, output is bit-for-bit reproducible within the Rust engine. With `glitch = 0.0`, Rust and the SciPy reference agree to `<1e-5` max absolute error in `f32` output (empirically verified at `9.095e-13`).
- **Input Signal Assumptions:** Non-empty, finite 1-D mono floating-point audio at $f_s \in \{24000, 44100, 48000\}\text{ Hz}$. The analytical filter formulas generalize to any positive $f_s$ satisfying $f_{\text{lo}} < \min(f_{\text{hi}}, 0.45 f_s)$.

> [!IMPORTANT]
> **Word Gremlin Host Mode vs. Standalone Mode:** Never chain standalone `P5` soft-limiting into `SPEC-DSP-ORCH-001` Slot `S9`. Double-limiting compresses vocal transients unnecessarily and degrades crest factor.

### Explicit Exclusions (`OUT-OF-SCOPE`)

- **Background Telemetry Chirps / Astromech Bleeps:** Procedural and recorded chirp beds were auditioned and explicitly rejected for Word Gremlin.
- **Sandbox Exploratory Extensions:** Parallel secondary comb (`comb2_delay_ms`), 4-stage Schroeder all-pass phase dispersion (`dispersion`), and upper-band quantization grit (`grit`) remain sandbox-only experiments and are excluded from the frozen Word Gremlin chain.
- **Pre-Extraction Application:** Applying any Proto-VOX stage before voice-skin anchor extraction is prohibited.
- **Sub-Sentence Streaming Overlap:** Stateful cross-chunk overlap-add for incremental streaming callbacks is `TBD`; the `1.0.0` contract processes complete sentence or utterance buffers.

---

## 4. Master Signal-Flow Architecture

```mermaid
graph TD;
    subgraph Host_Input ["Entry (Mono f64)"]
        TTS["TTS Synthesis Output or Input WAV"];
        P0["P0: Validation, Nyquist Guard, and Peak Normalize"];
        TTS --> P0;
    end;

    subgraph Core_Chain ["Proto-VOX Frozen Core (P1 to P4)"]
        P1["P1: Metallic Kazoo and 85 Hz Ring Mod (buzz=0.38, ring_wet=0.22)"];
        P2["P2: Housing Feedback Comb (4.9 ms, fb=0.39, wet=0.27)"];
        P3["P3: 4th-Order Butterworth Bandpass (210 Hz to 5900 Hz)"];
        P4["P4: Memory Fragmentation Glitch Engine (glitch=0.14, seed=42)"];
        P0 --> P1;
        P1 --> P2;
        P2 --> P3;
        P3 --> P4;
    end;

    subgraph Output_Routing ["Mode-Dependent Output Conditioning"]
        Mode{"Word Gremlin Host Mode?"};
        S8["SPEC-DSP-ORCH-001 S8: BS.1770-4 Loudness (-16.0 LUFS)"];
        S9["SPEC-DSP-ORCH-001 S9: 4x True-Peak Limiter (-1.5 dBTP) and TPDF"];
        HostOut["Host Audio Output"];
        P5["P5: Soft Limiter tanh(1.15 * y) and -1.00 dBFS Peak Scale"];
        WavOut["Standalone WAV Output (f32 / PCM_16)"];
        P4 --> Mode;
        Mode -- "YES (Production)" --> S8;
        S8 --> S9;
        S9 --> HostOut;
        Mode -- "NO (Offline CLI)" --> P5;
        P5 --> WavOut;
    end;
```

---

## 5. Stage-by-Stage Mathematical & Algorithmic Specification

### P0 · Input Validation & Peak Normalization

Validates that `input` is non-empty, all samples are finite, $f_s > 0$, all parameters are finite and within Section 6 bounds, and computes the Nyquist-guarded upper cutoff:

$$
f_{\text{hi,eff}} = \min(f_{\text{hi}},\ 0.45 f_s)
$$

If the input peak exceeds $10^{-9}$, the buffer is peak-normalized prior to nonlinear processing so `P1` drive and `P4` RMS gating behave consistently across voices:

$$
x_0[n] = \begin{cases} x[n] / \max_k |x[k]| & \text{if } \max_k |x[k]| > 10^{-9} \\ x[n] & \text{otherwise} \end{cases}
$$

---

### P1 · Metallic Kazoo & Ring Modulator

Produces asymmetric membrane buzz, resonant sheet-metal zing, and subtle metallic sidebands.

1. **Asymmetric Rectified Saturation (`buzz = 0.38`):**

$$
r[n] = |x_0[n]| - \frac{1}{N}\sum_{k=0}^{N-1} |x_0[k]|
$$

$$
d[n] = \tanh\!\Big(3.2 \cdot \big(x_0[n] + w_b \cdot r[n] + 0.04\big)\Big)
$$

where $w_b = 0.38$ is `buzz`.

2. **Sheet-Metal Zing Bandpass:** Filters $d[n]$ through a 2nd-order Butterworth bandpass (2 cascaded Direct Form II Transposed SOS sections) with passband edges:

$$
f_{\text{z,hi}} = \min(3400.0,\ 0.45 f_s), \qquad f_{\text{z,lo}} = \min(1400.0,\ 0.5\,f_{\text{z,hi}})
$$

3. **Wet/Dry Kazoo Mix:**

$$
m[n] = (1 - w_b)\,x_0[n] + w_b\,\big(0.65\,d[n] + 0.85\,z[n]\big)
$$

4. **Sinusoidal Ring Modulation (`ring_hz = 85.0 Hz`, `ring_wet = 0.22`):**

$$
y_1[n] = (1 - w_r)\,m[n] + w_r\,\Big(m[n] \cdot \sin\!\Big(\frac{2\pi f_r n}{f_s}\Big)\Big)
$$

where $f_r = 85.0\text{ Hz}$ and $w_r = 0.22$.

---

### P2 · Metallic Housing Feedback Comb

Models short internal housing reflections without hollow pipe distance. Delay length in samples is integer-floored with a minimum of 1 sample:

$$
D = \max\!\left(1,\ \left\lfloor \frac{f_s \cdot t_d}{1000} \right\rfloor\right)
$$

For the frozen value $t_d = 4.9\text{ ms}$:
- $f_s = 24000\text{ Hz} \Rightarrow D = 117\text{ samples}$ ($4.875\text{ ms}$)
- $f_s = 44100\text{ Hz} \Rightarrow D = 216\text{ samples}$ ($4.898\text{ ms}$)
- $f_s = 48000\text{ Hz} \Rightarrow D = 235\text{ samples}$ ($4.896\text{ ms}$)

Difference equation (`comb_feedback` $\alpha = 0.39$, `comb_wet` $w_c = 0.27$):

$$
c[n] = \begin{cases} y_1[n] + \alpha\,c[n - D] & n \ge D \\ y_1[n] & n < D \end{cases}
$$

$$
y_2[n] = (1 - w_c)\,y_1[n] + w_c\,c[n]
$$

**Stability invariant:** $|\alpha| < 1.0$ guarantees BIBO stability.

---

### P3 · Voice-Box Bandlimit

Shapes the voice box with a 4th-order Butterworth bandpass (8th-order digital IIR implemented as 4 cascaded Direct Form II Transposed second-order sections) using frozen cutoffs `lo_hz = 210.0 Hz` and `hi_hz = 5900.0 Hz` (clamped to $0.45 f_s$).

#### Analytical Bilinear `lp2bp` Design (Zero External Crates)

Both `P1` (order $M = 2$) and `P3` (order $M = 4$) derive exact SOS coefficients matching `scipy.signal.butter(M, [f_lo, f_hi], btype="bandpass", fs=f_s, output="sos")`:

1. Pre-warp edges with bilinear scale constant $C = 4.0$:

$$
\omega_{\text{lo}} = 4 \tan\!\left(\frac{\pi f_{\text{lo}}}{f_s}\right), \qquad \omega_{\text{hi}} = 4 \tan\!\left(\frac{\pi f_{\text{hi,eff}}}{f_s}\right), \qquad B = \omega_{\text{hi}} - \omega_{\text{lo}}, \qquad \omega_0^2 = \omega_{\text{lo}} \omega_{\text{hi}}
$$

2. For each analog Butterworth prototype pole $p_k = \exp\!\left(j\pi \frac{2k + M + 1}{2M}\right)$, $k \in \{0,\dots,M-1\}$, transform lowpass-to-bandpass:

$$
s_{k,\pm} = \frac{B p_k}{2} \pm \sqrt{\left(\frac{B p_k}{2}\right)^2 - \omega_0^2}
$$

3. Apply bilinear transform $z_i = \frac{4 + s_i}{4 - s_i}$ to all $2M$ bandpass poles, retain the $M$ upper half-plane poles ($\operatorname{Im}(z_i) > 0$), and compute exact digital gain:

$$
K_d = \frac{(4B)^M}{\operatorname{Re}\!\left(\prod_{i=1}^{2M} (4 - s_i)\right)}
$$

4. Each biquad section pairs one conjugate pole pair with zeros at $z = \pm 1$:
   - Section `0`: $b = [K_d,\ 0,\ -K_d]$, $a = [1,\ -2\operatorname{Re}(z_0),\ |z_0|^2]$
   - Sections `1..M-1`: $b = [1,\ 0,\ -1]$, $a = [1,\ -2\operatorname{Re}(z_i),\ |z_i|^2]$

---

### P4 · Memory Fragmentation Glitch Engine

Injects deterministic, voiced-only digital stutter, zero-order-hold, and brief dropout artifacts while leaving pauses clean.

- **Bypass:** If `glitch <= 0.0`, return $y_3$ unmodified.
- **Cursor bounds:** Starts at `pos = floor(0.15 * f_s)` and runs while `pos < total.saturating_sub(floor(0.12 * f_s))`. Short clips skip glitching cleanly without underflow.
- **Anti-click ramp:** `fade = max(8, floor(0.002 * f_s))` samples, raised cosine:

$$
w_{\text{fade}}[i] = \frac{1}{2} - \frac{1}{2}\cos\!\left(\frac{\pi i}{\text{fade} - 1}\right), \qquad i \in [0,\ \text{fade} - 1]
$$

- **Voiced RMS gate:** Evaluates a `40 ms` window starting at `pos`. If $\text{RMS} < 0.015$ or $U(0, 1) > \text{glitch}$, advance `pos` by `U(80, 220) ms` without modifying audio.
- **Mode selection (PRNG `xoshiro256++` seeded via `SplitMix64`):**

| Mode | Probability | Duration / Count | Processing | Post-Event Gap |
| :--- | :---: | :--- | :--- | :--- |
| **Stutter** | `0.45` | `U(25, 55) ms`, `2..4` reps | Copy slice with 2 ms raised-cosine head/tail ramps; repeat consecutively | `U(180, 450) ms` |
| **Zero-Order Hold** | `0.35` | `U(45, 120) ms`, step `3..6` | Hold every `step`-th sample; blend `0.85 * held + 0.15 * dry` | `U(160, 380) ms` |
| **Brief Dropout** | `0.20` | `U(12, 28) ms`, gain `0.06` | Attenuate slice to `6%`; linearly ramp first/last `fade` samples from boundary values | `U(200, 450) ms` |

---

### P5 · Output Conditioning (Host vs. Standalone)

- **Word Gremlin Host Mode:** Emit $y_4$ directly (in `f64`) into `SPEC-DSP-ORCH-001` Slot `S8` (`-16.0 LUFS` BS.1770-4 trim) and Slot `S9` (`-1.5 dBTP` `4x` true-peak limiter + TPDF dither).
- **Standalone Mode:** Apply gentle soft-clip and peak scale to `-1.00 dBFS` (`0.891`), then cast to `f32`:

$$
s[n] = \tanh(1.15 \cdot y_4[n]), \qquad y_{\text{out}}[n] = \begin{cases} s[n] \cdot \dfrac{0.891}{\max_k |s[k]|} & \text{if } \max_k |s[k]| > 10^{-9} \\ s[n] & \text{otherwise} \end{cases}
$$

---

## 6. Consolidated Master Parameter, Tolerance & Ratings Table

| Parameter (CLI Flag) | Stage | Frozen Nominal (`#3`) | Valid Range (Unit) | Risk if Exceeded |
| :--- | :---: | :---: | :--- | :--- |
| Input sample rate (`f_s`) | `P0` | `24000` | `24000, 44100, 48000 Hz` | Filter warp if cutoffs exceed `0.45 * f_s` |
| Kazoo buzz (`--buzz`) | `P1` | `0.38` | `0.00–1.00` (ratio) | Excessive harmonic fuzz / lost vowel clarity |
| Ring-mod freq (`--ring-hz`) | `P1` | `85.0` | `0.0–0.5 * f_s` (Hz) | Harsh dissonant sidebands |
| Ring-mod wet (`--ring-wet`) | `P1` | `0.22` | `0.00–1.00` (ratio) | Severe tremolo beating |
| Comb delay (`--comb-delay-ms`) | `P2` | `4.9` | `> 0.0` (ms) | Slapback echo or tonal pitch shift |
| Comb feedback (`--comb-feedback`) | `P2` | `0.39` | `0.00–<1.00` (ratio) | Unbounded oscillation if `>= 1.0` |
| Comb wet (`--comb-wet`) | `P2` | `0.27` | `0.00–1.00` (ratio) | Distant/hollow small-box feel |
| Bandpass low (`--lo-hz`) | `P3` | `210.0` | `> 0.0` and `< hi_eff` (Hz) | Thin AM-radio chest loss above `260 Hz` |
| Bandpass high (`--hi-hz`) | `P3` | `5900.0` | `> lo_hz` (clamped `0.45 * f_s`) | Muffled consonants below `4.5 kHz` |
| Glitch prob. (`--glitch`) | `P4` | `0.14` | `0.00–1.00` (ratio) | Reduced intelligibility above `0.30` |
| PRNG seed (`--seed`) | `P4` | `42` | `0–(2^64 - 1)` (`u64`) | N/A (determinism key) |
| Limiter drive (standalone) | `P5` | `1.15` | Fixed constant | Double-limiting if run before Slot `S9` |
| Peak ceiling (standalone) | `P5` | `0.891` | `-1.00 dBFS` | Inter-sample DAC clipping |

### Frozen `#3` vs. Classic `#1` Reference Preset

| Parameter | `#3` Frozen Word Gremlin Default | `#1` Classic Proto-VOX Reference | Delta |
| :--- | :---: | :---: | :--- |
| `lo_hz` | `210.0 Hz` | `280.0 Hz` | `-70 Hz` (warmer body) |
| `hi_hz` | `5900.0 Hz` | `4200.0 Hz` | `+1700 Hz` (clearer articulation) |
| `comb_delay_ms` | `4.9 ms` | `5.2 ms` | `-0.3 ms` (tighter proximity) |
| `comb_feedback` | `0.39` | `0.42` | `-0.03` (shorter ring tail) |
| `comb_wet` | `0.27` | `0.32` | `-0.05` (less distant) |
| `buzz / ring_hz / ring_wet / glitch` | `0.38 / 85 / 0.22 / 0.14` | `0.38 / 85 / 0.22 / 0.14` | Identical |

---

## 7. Word Gremlin Host Integration Contract (`v0.1.3+`)

1. **Module Placement:** Port `sandbox/proto-vox/rust/src/dsp.rs` (`P0–P4`, `ProtoVoxConfig`, `validate`, `metallic_kazoo`, `metal_comb`, `bandlimit`, `fragment_memory`) directly into Word Gremlin as a pure-`std` module (for example `src-tauri/src/audio/proto_vox.rs` or `src-tauri/src/expressive_tts/proto_vox.rs`).
2. **Pipeline Wiring (`src-tauri/src/tts.rs`):** Expose Proto-VOX as an orthogonal post-synthesis FX stage (or dedicated Audio FX preset) that runs after Pocket TTS synthesis and **strictly before** `SPEC-DSP-ORCH-001` Slots `S8–S9`. Pass `P4` output directly to `S8` with `P5` disabled.
3. **Seed Management:**
   - **Automated tests / golden captures:** Use fixed `seed = 42` for deterministic regression comparisons.
   - **Live interactive TTS:** Derive `utterance_seed = base_seed.wrapping_add(utterance_index)` (or XOR with a `SplitMix64`-hashed turn counter) so consecutive lines do not repeat identical glitch timings.
4. **UI Controls (`src/settings/tts_section.ts`):**
   - Primary toggle: **Proto-VOX Voice Box** (default `off` for general voices, selectable per profile/preset).
   - Quick slider: **Glitch Rate** (`0.00` to `0.30`, default `0.14`).
   - Optional preset selector: `Default (#3)` (`210–5900 Hz`, `4.9 ms` comb) and `Classic Narrow (#1)` (`280–4200 Hz`, `5.2 ms` comb).
5. **Measured Performance & Memory Envelope:**
   - **CPU runtime (measured, release build):** `~18 ms` total (including WAV I/O) for a `4.59 s @ 24000 Hz` utterance (`<0.005x` real-time factor on host CPU).
   - **Transient memory:** Linear in utterance sample count $N$ (~`3–4` working `Vec<f64>` buffers, `<3.5 MB` for a `4.59 s @ 24000 Hz` clip).
6. **Honest Boundary Disclosure (`TBD`):**
   - Sub-sentence chunked streaming overlap-add is `TBD`.
   - Linked stereo/multichannel processing is `TBD` (input is downmixed to mono before `P0`).

---

## 8. Empirical Verification, Acceptance Criteria & Appendices

### Empirical Reference Measurements (`cybernetic.wav`, `4.590 s @ 24000 Hz`)

Measured using `sandbox/proto-vox/analyze_ref.py`:

| Metric | Dry Input | Frozen `#3` (`P0–P5`) | Delta (`#3 - Dry`) |
| :--- | :---: | :---: | :---: |
| Peak | `-1.39 dBFS` | `-1.00 dBFS` | `+0.39 dB` |
| Overall RMS | `-17.05 dBFS` | `-17.46 dBFS` | `-0.41 dB` |
| Voiced RMS | `-14.74 dBFS` | `-15.58 dBFS` | `-0.84 dB` |
| `-20 dB` Bandwidth | `[23, 1031] Hz` | `[141, 2484] Hz` | Shifted forward |
| `-30 dB` Bandwidth | `[0, 6047] Hz` | `[105, 6047] Hz` | Upper edge preserved |
| `<150 Hz` Band Share | `-11.89 dB` | `-23.65 dB` | `-11.75 dB` |
| `150–400 Hz` Band Share | `-2.13 dB` | `-2.71 dB` | `-0.58 dB` |
| `400–1400 Hz` Band Share | `-5.47 dB` | `-4.34 dB` | `+1.14 dB` |
| `1400–3500 Hz` Band Share | `-15.52 dB` | `-10.96 dB` | `+4.56 dB` |
| `3500–6500 Hz` Band Share | `-20.37 dB` | `-19.60 dB` | `+0.77 dB` |
| `6500–11000 Hz` Band Share | `-27.90 dB` | `-34.68 dB` | `-6.78 dB` |

### Acceptance Test Matrix

| Test | Criterion | Reference Result |
| :--- | :--- | :--- |
| SciPy numerical parity (`glitch = 0.0`, `FLOAT`) | `max_abs_err < 1e-5` | PASS (`9.095e-13`, `rms_err = 3.012e-15`) |
| Butterworth bandpass (`24 kHz`, `48 kHz`) | Passband `RMS > 0.68`; stopband (`60 Hz`, `11 kHz`) `RMS < 0.01` | PASS |
| Comb impulse response (`5.0 ms`, `fb = 0.42`) | Tap magnitudes match `fb^k` within `1e-12` | PASS |
| Glitch determinism & silence gate | Identical seed matches bit-for-bit; all-zero buffer unchanged | PASS |
| Short-clip safety | `10` samples and `100 ms` clip return finite buffers with unchanged length | PASS |
| Rust hygiene | `cargo fmt --check`, `clippy --all-targets -- -D warnings`, `unsafe_code = "deny"` | PASS (`0` warnings) |

---

### Appendix A: Audition & Rejection Ledger

| Candidate | Key Settings | Outcome |
| :--- | :--- | :--- |
| **Classic `#1`** | `280–4200 Hz`, comb `5.2 ms / 0.42 / 0.32` | Liked for character, slightly too AM-radio/distant; retained as secondary reference |
| **Wide / Close-Up / Hi-Fi** | `90–110 Hz` to `9500–10000 Hz`, comb `3.4–4.2 ms / 0.12–0.16` | Too close / too clean; lost the voice-box housing cue |
| **Midpoint** | `175–6800 Hz`, comb `4.7 ms / 0.37 / 0.24` | Slightly too close; dialed 1/3 back toward `#1` |
| **Frozen `#3` (Selected)** | `210–5900 Hz`, comb `4.9 ms / 0.39 / 0.27` | **APPROVED** — preserves buzz/ring/glitch character with balanced proximity and clarity |
| **Gremlin Subtle / Metallic / Buzzy** | Dual comb, all-pass dispersion, upper-band grit, `glitch = 0.0` | Too subtle/different from desired android voice-box aesthetic; excluded |
| **Background Telemetry Chirps** | Pause-aware astromech swoops/warbles/blips (`-18 / -12 dB`) | **REJECTED** — distracting across both `#3` and `#1` |

### Appendix B: Normative References & Sandbox Assets

1. [`SPEC-DSP-ORCH-001.md`](SPEC-DSP-ORCH-001.md) (Rev 1.0.0) — Unified 10-slot vocal & TTS DSP pipeline.
2. [`sandbox/proto-vox/rust/src/dsp.rs`](../../sandbox/proto-vox/rust/src/dsp.rs) — Zero-dependency Rust reference implementation (`P0–P5`).
3. [`sandbox/proto-vox/prototype_android.py`](../../sandbox/proto-vox/prototype_android.py) — SciPy/NumPy reference implementation.
4. [`sandbox/proto-vox/analyze_ref.py`](../../sandbox/proto-vox/analyze_ref.py) — Objective spectral and level comparison utility.
