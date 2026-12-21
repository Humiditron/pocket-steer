# Dual-Mode Emotion MLP Hybrid — Formal Specification (SPEC-TTS-HYBRID-001)

*Rev 1.3.0 (ACTIVE) · Effective Date: 2026-12-20 · Audience: Designers*

| Emotion Axes | Layer Counts (`100m*` / `18m*`) | Default Hook Layer (`100m*` / `18m*`) | Frame Period & Gain |
| :--- | :--- | :--- | :--- |
| `11` axes (`u8: 0..255`) | `6` layers (`0..=5`) / `8` layers (`0..=7`) | Layer `3` (band `2..=4`) / Layer `4` (band `3..=5`) | `80 ms` (`12.5 Hz`) · `ALPHA_NOMINAL = 0.45` |

---

## 1. Front Matter and Revision History

| Field | Value | Notes |
| :--- | :--- | :--- |
| **Document ID** | `SPEC-TTS-HYBRID-001` | Coordinates `SPEC-TTS-MLP-001` (Rev 1.1.0), `SPEC-TTS-EVAL-001` (Rev 0.5.0), and `SPEC-DSP-ORCH-001` (Rev 1.1.0) |
| **Version & Status** | `1.3.0 · ACTIVE` | Effective Date: `2026-12-20` |
| **Audience** | Designers | Authored for `humiditron` with C/C++ analogies for AI/ML, Python, and Rust concepts |
| **100m Profiles** | `100m`, `100m-v2`, `100m-rl` | `d_model = 1024`, `num_heads = 16`, `num_layers = 6` (indices `0..=5`), safe middle hook band `2..=4` (default `3`); `100m-v2`/`100m-rl` use `32-D` latent speaker subspace |
| **18m Profiles** | `18m-base`, `18m-refl` | `d_model = 512`, `num_heads = 8`, `num_layers = 8` (indices `0..=7`), safe middle hook band `3..=5` (default `4`); `32-D` latent speaker subspace |

**Preface and Design Philosophy:** This specification treats neural voice conditioning like a mixed-signal hardware datasheet: every signal bus has a strict coordinate space, explicit SI units, bounded tolerances, and a deterministic default recovery path. Normative keywords follow formal precision: `MUST` / `SHALL` denote hard invariants; `MUST NOT` denotes prohibited coupling; `SHOULD` marks recommended defaults; `MAY` marks optional profiles.

### Revision History

| Rev | Date | Author | Summary |
| :--- | :--- | :--- | :--- |
| `1.3.0` | `2026-12-20` | `humiditron` | Deep code-parity sync: variable-length voice prompts (`MAX_ANCHOR_FRAMES = 125` / `10.0 s`, `PROMPT_FRAMES_NOM = 60` / `4.8 s`) replacing stale `25`-frame / `2.0 s` text; norm-preserving 2D orthogonal rotation in `apply_hidden_hook` (`MAX_REL_NUDGE_RATIO = 0.15`, `MOOD_NORM_MAX = 0.35`, temporal decay envelope `12 -> 40` steps, floor `0.35`) replacing naive additive `h_l +=`; nominal `165`-clip (`11 × 3 × 5`) dataset regime (`99–330` clips); `raw-clone` playback mastering default alongside `post-gen-tts`; removed remaining stale `vendor/` references. |
| `1.2.0` | `2026-12-20` | `humiditron` | P0–P2 sync: all 5 models (`100m`, `100m-v2`, `100m-rl`, `18m-base`, `18m-refl`), upstream `Humiditron/xn-ptts` rev `0bbd99be` (replacing stale `vendor/xn-ptts/` references), `ALPHA_NOMINAL = 0.45`, layer-relative `norm_max` with smooth radial `tanh` bounding, multi-probe `extract-hidden --probes 8 --temp 0.45`, `hook_layer` checkpoint parity validation, neutral-cluster anchoring (`pure_neutral -> neutral_cluster -> global_mean`), and `--quant f32|q80` runtime precision. |
| `1.1.0` | `2026-12-18` | `humiditron` | Reconciled against official Kyutai YAML configs and live `emotion-mlp-lab` repo: model-parameterized `num_layers` and middle hook bands (`100m`: 6 layers, band `2..=4`, default `3`; `18m`: 8 layers, band `3..=5`, default `4`); single-speaker `w_orth = 0.0` guard; `xn-ptts` Flow LM hook and `extract-hidden` requirement. |
| `1.0.0` | `2026-12-18` | `humiditron` | Initial dual-head hybrid blueprint unifying Bures/CORAL base blending, Head A prompt-seed MLP, Head B hidden-state steering, and DSP boundaries. |

---

## 2. Plain-Language Summary and Scope

The Dual-Mode Emotion MLP Hybrid controls who is speaking and how they feel inside Kyutai Pocket TTS without retraining the core speech model or editing Mimi audio codecs. It splits emotional voice control into three separate jobs: blending base speaker identity (`mu`), priming the variable-length voice prompt (up to `MAX_ANCHOR_FRAMES = 125` frames / `10.0 s`, nominal `60` frames / `4.8 s`) before synthesis starts (**Bures/CORAL** or **Head A**), and gently rotating internal Flow LM transformer layers during generation (**Head B**).

This separation solves a common failure in long sentences: a prompt seed alone sets the opening mood, yet emotion drifts back toward neutral as the utterance grows. Head B acts as an in-loop emotional compass at `12.5 Hz` (every `80 ms`), while strict coordinate separation guarantees that prompt vectors are never mistakenly added into transformer hidden states.

### C/C++ Mental Model — Side-by-Side Translation

| AI / Python / Rust Term | Direct C / C++ Equivalent | Role in This Spec |
| :--- | :--- | :--- |
| Tensor `[T_p, d_p]` | `float buf[T_p][1024]` (`T_p <= 125`, contiguous flat buffer) | Up to 125 audio frames (`10.0 s`, nom. `60` / `4.8 s`) voice prompt |
| PCA / SVD basis `W_pca` | Precomputed LUT matrix `float W[T_p * d_p][k]` | Compresses prompt features into `12–32` control weights |
| Dual Heads (A & B) | Two separate functions reading the same `uint8_t s[11]` | Head A outputs KV seed; Head B outputs layer steering vector |
| Hidden-state hook | Callback pointer invoked inside the transformer `for` loop | Norm-preserving 2D rotation of layer `l` toward `mood_vec` (`<= 15%` of `||h_l||`) |
| PyTorch `nn.Module` | C++ class holding weight arrays + `forward()` method | Trains weights offline; exports flat binary tensors |
| Rust `safetensors` / slice / `Result` | Memory-mapped struct header + `std::span<float>` + `std::expected` | Zero-copy weight load in `xn-ptts` with explicit errors |
| Pinned git crate (`Humiditron/xn-ptts`) | Pinned upstream C/C++ library commit (`rev = 0bbd99be`) | Exposes `generate_step_with_hook` without local vendoring |

---

## 3. Principles, Assumptions and Explicit OUT-OF-SCOPE

**Core Coordinate-Space Invariant (Hard Prohibition):** Prompt frames (`[T_p, d_p]`, `T_p <= 125`) and transformer hidden states (`h_l[d_model]`) occupy disjoint vector spaces even when `d_p == d_model` numerically. Implementations `MUST NOT` add a Mimi prompt frame directly into any transformer hidden state `h_l`.

### Operating Assumptions
- **Fixed Mimi Clock & Variable Prompt Window:** Native sample rate `MUST` remain `24000 Hz` at `12.5 Hz` frame rate (`80 ms` per frame). Voice prompts preserve natural anchor length up to `MAX_ANCHOR_FRAMES = 125` (`10.0 s`), with nominal `PROMPT_FRAMES_NOM = 60` (`4.8 s`).
- **Model-Parameterized Layer Bounds:** `100m*` (`100m`, `100m-v2`, `100m-rl`) have `num_layers = 6` (indices `0..=5`; layer `5` is the final layer; safe middle band `2..=4`, default `3`). `18m-base` / `18m-refl` have `num_layers = 8` (indices `0..=7`; safe middle band `3..=5`, default `4`).
- **Dataset Scaling Regimes:** Nominal `165`-clip (`11 × 3 × 5`; `99–330` clips supported) single-skin sets lock `k_seed = 12..16` (nominal `16`; 33-anchor bootstrap uses `rank_k = 27`); `300–600` clips scale to `k_seed = 32` nominal.
- **Single-Speaker Guard:** On single-speaker datasets (`sourcherry`, `cybernetic`), `w_orth` `MUST` default to `0.0` because cross-speaker variance does not exist.
- **Linear Pre-Extraction:** Input audio entering Mimi `MUST` satisfy `PRE_EXTRACT` linear conditioning (`-19.0 LUFS`, `-3.0 dBTP`, `0.0% THD`).

### Explicit `OUT-OF-SCOPE`
- **Unfreezing Mimi or Pocket TTS:** Core codec and transformer weights remain frozen; fine-tuning base weights is excluded to preserve CPU determinism.
- **Direct Full-Rank Regression:** Regressing raw `12,800-D` (`18m`) or `25,600-D` (`100m`) prompt tensors directly from 11 sliders overfits small clip counts and is prohibited.
- **Cross-Space Addition:** Adding prompt-space latents directly to transformer hidden state `h_l` corrupts attention norms and is prohibited.
- **Out-of-Bounds Layer Indexing:** Hardcoding layer `5` as a middle layer on `100m` (where `5` is the final layer) or indexing layers `6`/`7` on `100m` is prohibited.
- **QA Pass/Fail Checklists:** This blueprint defines architecture and limits, not release-gate test rubrics.

---

## 4. System and Data-Flow Architecture

| Stage / Bus | Coordinate Space | Execution Rate | Input -> Output Contract |
| :--- | :--- | :--- | :--- |
| 0. `PRE_EXTRACT` Audio | `24000 Hz` linear PCM | Offline prep | Raw clips -> `-19.0 LUFS`, `-3.0 dBTP`, `0.0% THD` -> `MimiEnc` |
| 1. Base Voice Blend (`mu`) | Prompt Space `[T_p, d_p]` (`T_p <= 125`) | Once per voice change | Base speaker prompts -> Bures / CORAL geodesic blend `mu` |
| 2. Head A (KV Seed MLP, optional) | Prompt Space `[T_p, d_p]` | Once per utterance | Sliders `[u8; 11]` -> `11->128->2x ResBlock->k_seed` -> `seed = mu + W_pca(delta - delta_zero)` -> Pocket TTS KV cache |
| **Coordinate Wall** | **`d_p != h_l`** | **Always enforced** | **No prompt-space tensor may ever be added to Flow LM hidden state `h_l`** |
| 3. Head B (Core-Nudge) | Hidden Space `[d_model]` | `12.5 Hz` (`80 ms`) with decay envelope | Sliders `[u8; 11]` -> radial-`tanh` bounded `mood_vec` -> upstream `xn-ptts` hook (norm-preserving 2D rotation capped at `<= 15%` of `||h_l||`; `100m*`: L`2..4` def `3`; `18m*`: L`3..5` def `4`) |
| 4. Playback DSP (`RAW_CLONE` / `POST_GEN_TTS`) | `24000 Hz` (or `48->24 kHz`) PCM | Per utterance output | Default `RAW_CLONE` (DC block -> `-18.0 LUFS` -> `-1.5 dBTP`); or `POST_GEN_TTS` (`48 kHz` warmth -> decimate `48->24 kHz` strictly before `S8` & `S9`) |

---

## 5. Stage-by-Stage Component Specifications

### Stage 1 — Base Voice Blending (`mu` — Who Is Talking)
For `[T_p, d_p]` (`T_p <= 125`) multi-frame prompts, compute the Gaussian Wasserstein-2 (Bures) barycenter across speaker covariances `Sigma_m = Cov(X_m) + eps * I` (`eps = 1e-6`), transporting each frame along the optimal map:

```text
m_bar     = sum_m(w_m * m_m),   sum_m(w_m) = 1.0,  w_m >= 0.0
Sigma_bar = Sigma_bar^(-1/2) * (sum_m w_m * (Sigma_bar^(1/2) * Sigma_m * Sigma_bar^(1/2))^(1/2))^2 * Sigma_bar^(-1/2)
T_m(x)    = m_bar + Sigma_m^(-1/2) * (Sigma_m^(1/2) * Sigma_bar * Sigma_m^(1/2))^(1/2) * Sigma_m^(-1/2) * (x - m_m)
mu[t]     = sum_m(w_m * T_m(X_m[t]))
```

For 1D unit-norm speaker vectors `v_m`, the runtime `MAY` use CORAL whitening or the hyperspherical Fréchet mean `argmin_p sum_m w_m * arccos(clamp(dot(p, v_m), -1, 1))^2`.

*C/C++ Analogy:* Like spherical linear interpolation (`slerp`) for 3D camera quaternions—linearly averaging two opposite unit vectors produces `0`, whereas geodesic interpolation preserves full length.

### Stage 2 — Head A: Prompt-Seed Residual Pre-LN Delta MLP (Starting State)
Normalizes `u[11]` (`0..255`) via `s[j] = u[j] / 255.0` and passes `s` through `11 -> 128 -> 2x ResBlock(128) -> k_seed`. The output projection `MUST` be zero-initialized and anchored with `delta_zero = f_A(0)` so zero sliders yield `zero_anchor_max_err = 0.00e+00`:

```text
z_0      = W_in * s + b_in                                  // R^11 -> R^128
z_b      = z_(b-1) + W_(b,2) * SiLU(W_(b,1) * LN(z_(b-1)))  // b in {1, 2}
delta(s) = W_out * LN(z_2) + b_out                          // R^k_seed, zero-init
seed[i]  = mu[i] + dot(W_pca[i], delta(s) - delta_zero)     // i in 0..(T_p * d_p - 1)
```

`W_pca` `MUST` be extracted via `float64` SVD on centered dataset prompts (`k_seed = 12..16`, nominal `16` for `99–165` clips; `rank_k = 27` on the 33-anchor bootstrap; `k_seed = 32` for `300–600` clips).

### Stage 3 — Head B: Core-Nudge Steering MLP / Basis (In-Loop Compass)
Operates strictly in transformer hidden-state space (`d_model`), emitting `mood_vec[d_model]` anchored at `f_B(0)` with smooth branchless radial `tanh` bounding, then rotating each token's live hidden state `h_l` in the 2D plane spanned by `h_l` and the orthogonal component `m_perp` of `mood_vec` (`apply_hidden_hook` in `src/hybrid.rs`), strictly preserving `||h_l||_2` and capping `tan(theta)` at `MAX_REL_NUDGE_RATIO = 0.15` (`15%` of live `||h_l||`):

```text
raw_mood(s) = f_B(s) - f_B(0)
r           = ||raw_mood(s)||_2 / norm_max
mood_vec(s) = raw_mood(s) * (tanh(r) / r)                   // smooth radial cap
m_perp      = mood_vec - (dot(h_l, mood_vec) / ||h_l||^2) * h_l
eff_step    = min(alpha * gamma_l * ||m_perp||, 0.15 * ||h_l||)
theta       = atan(eff_step / ||h_l||)
h_l'        = ||h_l|| * (cos(theta) * (h_l / ||h_l||) + sin(theta) * (m_perp / ||m_perp||))
```

To prevent end-of-utterance EOS stalls on long utterances, `gamma_l` follows a temporal decay envelope holding `1.0` through `ENVELOPE_HOLD_STEPS = 12` (`0.96 s`), decaying linearly through `ENVELOPE_DECAY_END_STEP = 40` (`3.20 s`), and clamping at `ENVELOPE_FLOOR = 0.35`.

**Model-Parameterized Hook Bands (Verified against Kyutai YAMLs):** On `100m` (`english_2026-04.yaml`, `num_layers = 6`, indices `0..=5`), layer `5` is the final layer and indices `6`/`7` are out of bounds; the safe middle band is `2..=4` (default `3`). On `18m-base` / `18m-refl` (`english_18m_refl_2026-10.yaml`, `num_layers = 8`, indices `0..=7`), the safe middle band is `3..=5` (default `4`).

Offline training for Head B optimizes the 4-term composite objective:

```text
L_B = w_dir  * (1 - cos_sim(mood_vec, dh_ref))
    + w_mag  * (||mood_vec||_2 - ||dh_ref||_2)^2
    + w_var  * (Var(h_l + mood_vec) - Var(h_l))^2
    + w_orth * ||U_spk^T * mood_vec||_2^2
```

**Single-Speaker Orthogonality Guard:** On single-speaker datasets (`sourcherry`, `cybernetic`; `165` clips nominal, `99–330` supported), `w_orth` `MUST` default to `0.0` (`W_ORTH_SINGLE_SPK`), turning `w_orth > 0.0` on only once 2+ speakers are added.

### Stage 4 — Operating Modes, Upstream `xn-ptts` Integration, and DSP Boundary
Runtime mode selection supports `SEED_ONLY` (Head A only, zero transformer hooks), `NUDGE_ONLY` (fixed `mu` + Head B middle-layer hook), and `DUAL_HYBRID` (Bures/CORAL `mu` + Head A KV seed + Head B core nudge), with `ALPHA_NOMINAL = 0.45` and runtime precision controlled by `--quant f32|q80` (`f32` default offline, `q80` default for live `chat`).

**Live `xn-ptts` Integration:** `Cargo.toml` pins `ptts` directly to `https://github.com/Humiditron/xn-ptts` (`rev = "0bbd99be29061fe0077f7441e9686e1f7a121bc8"`), exposing per-layer read/steer hooks (`generate_step_with_hook`), `ptts::preprocess::Normalize`, `ptts::utils::normalize_loudness`, `ptts::plan::frame_budget`, and `ptts::plan::EosPolicy`. Head B training data is captured with multi-probe live-temperature extraction (`extract-hidden --probes 8 --temp 0.45 --quant f32`), anchored via `pure_neutral -> neutral_cluster -> global_mean`, bounded by layer-relative `rel_norm_max = clip(0.45 * median(||h||), 0.35, 32.0)` with branchless radial `tanh(r)/r` scaling, and verified for `hook_layer` parity at startup in `LoadedSkin::ensure_modes_ready`.

---

## 6. Consolidated Parameter, Tolerance and Ratings Table

| Parameter (Code Constant) | Nominal | Safe Min–Max (Unit) | Risk if Exceeded |
| :--- | :--- | :--- | :--- |
| Emotion Axes (`IN_DIM`) | `11` | `11` (exact count) | Schema mismatch / weight load fault |
| Slider Raw Input (`SLIDER_U8_MAX`) | `0–255` | `0` to `255` (`uint8`) | Silent wrap or out-of-range saturation |
| Slider Normalized (`SLIDER_MAX`) | `0.0–1.0` | `0.0` to `1.0` (unitless) | Extrapolation beyond training convex hull |
| Prompt Frames (`PROMPT_FRAMES_NOM` / `MAX_ANCHOR_FRAMES`) | `60` (`4.8 s`) | `25` to `125` frames (`2.0` to `10.0 s`) | Anchor truncation (`< 25`) or KV-cache bloat (`> 125`) |
| Frame Rate / Period (`FRAME_PERIOD_MS`) | `80.0 ms` | `80.0 ms` (`12.5 Hz` exact) | Prosody clock drift against Mimi codec |
| Mimi Sample Rate (`MIMI_SAMPLE_RATE_HZ`) | `24000 Hz` | `24000 Hz` (exact) | Pitch shift and spectral aliasing |
| 100m Geometry (`MODEL_100M`) | `d=1024, L=6` | `num_heads = 16`, indices `0..=5` | Index out of bounds at layer `6`/`7` |
| 100m Hook Band (`HOOK_100M_DEFAULT`) | `3` | `2` to `4` (layer index) | Layer `5` is final layer; early layers break phonetics |
| 18m Geometry (`MODEL_18M`) | `d=512, L=8` | `num_heads = 8`, indices `0..=7` | Buffer overrun / dimension panic |
| 18m Hook Band (`HOOK_18M_DEFAULT`) | `4` | `3` to `5` (layer index) | Early layers break phonetics; late layers lose prosody |
| Head A Hidden Width (`HEAD_A_HIDDEN`) | `128` | `128` (`2x ResBlock`) | Checkpoint shape incompatibility |
| PCA Rank (`K_SEED_165` / `K_SEED_600`) | `16` / `32` | `12–16` (`99–165` clips) · `27` (33-anchor) · `32` (`300–600`) | Underfitting (`<12`) or noise memorization (`>32`) |
| Head B Gain (`ALPHA_NOMINAL` / `ALPHA_MAX`) | `0.45` | `0.0` to `1.2` (unitless) | Phoneme slurring / attention collapse |
| Relative Rotation Cap (`MAX_REL_NUDGE_RATIO`) | `0.15` (`15%`) | `0.00` to `0.15` of live `||h_l||` (`tan(theta)`) | Attention drift or prosody breakdown |
| Temporal Envelope (`HOLD` / `DECAY_END` / `FLOOR`) | `12 / 40 / 0.35` | `12–40` steps, `0.35x` floor | End-of-utterance EOS stall on long lines |
| Head B Norm Ceiling (`norm_max` / `MOOD_NORM_MAX`) | Layer-relative `0.45 * median(\|\|h\|\|)` | `0.35` to `32.0` (L2 norm, smooth `tanh`) | Residual stream saturation or `18m` collapse |
| Orthogonality Weight (`W_ORTH_SINGLE_SPK`) | `0.0` | `0.0` (1 speaker) · `>0.0` (2+ speakers) | Ill-posed `U_spk` on single-speaker data |
| Zero-Anchor Error (`ZERO_ANCHOR_TOL`) | `0.00e+00` | `<= 1.0e-6` (`L_inf`) | Neutral voice drifts when all sliders are `0` |
| Pre-Extract Audio (`PRE_LUFS` / `PRE_TP`) | `-19.0 LUFS` | `-19.0 ± 0.5 LUFS` · `<= -3.0 dBTP` · `0.0% THD` | Nonlinear distortion baked into Mimi latents |

---

## 7. Operating Envelope, Invariants, Failure Modes and TBD Disclosures

- **Design Invariants:** Exact neutral identity (`zero_anchor_max_err = 0.00e+00`); disjoint coordinate buses (`[T_p, d_p]` vs. `[d_model]`); norm-preserving 2D rotation (`||h_l'||_2 == ||h_l||_2`, `tan(theta) <= 0.15`); model-aware layer safety (`2..=4` on `100m*`, `3..=5` on `18m*`); geodesic voice preservation via Bures/CORAL.
- **Derating & Failure Modes:** `alpha in (1.0, 1.2]` is the derating zone (rotation remains bounded at `<= 15%` of live `||h_l||`, with `MOOD_NORM_MAX = 0.35` fallback and layer-relative `norm_max` in `[0.35, 32.0]`). Any `alpha` outside `[0.0, 1.2]`, out-of-band `layer_idx`, non-finite value, or dimension mismatch returns `Result::Err` / `ValueError` prior to synthesis.
- **Honest Boundary Disclosure (`TBD`):**
  - Cross-voice transfer across `sourcherry` and `cybernetic` (`TBD`).
  - Single-speaker neutral PCA proxy for `U_spk` (`TBD`; `w_orth = 0.0` required until 2+ speakers exist).
  - Multi-layer split ratios `gamma_l` (`TBD`; single-layer default `3` on `100m*` / `4` on `18m*` is baseline).
  - 165-clip vs. 600-clip Head B variance curves (`TBD` until larger multi-tier sets are trained and auditioned).

---

## 8. Appendices

### Appendix A — Mode Selection Matrix

| Mode | Base `mu` | Head A (KV Seed) | Head B (Flow LM Hook) |
| :--- | :--- | :--- | :--- |
| `SEED_ONLY` | Bures / CORAL | Active (once/line) | Bypassed (`0` layer hooks) |
| `NUDGE_ONLY` | Fixed voice | Bypassed | Active (uses `Humiditron/xn-ptts` rev `0bbd99be`) |
| `DUAL_HYBRID` | Bures / CORAL | Active (once/line) | Active (uses `Humiditron/xn-ptts` rev `0bbd99be`) |

### Appendix B — Canonical 11 Emotion Axes & References
- **Axes (`IN_DIM = 11`):** `0: neutral`, `1: happy`, `2: amused`, `3: excited`, `4: curious`, `5: empathetic`, `6: sad`, `7: annoyed`, `8: angry`, `9: skeptical`, `10: sarcastic`.
- **Related Specs:** [`SPEC-TTS-MLP-001.md`](SPEC-TTS-MLP-001.md), [`SPEC-DSP-ORCH-001.md`](SPEC-DSP-ORCH-001.md), [`SPEC-DSP-VOCAL-002.md`](SPEC-DSP-VOCAL-002.md), [`SPEC-DSP-VOCAL-001.md`](SPEC-DSP-VOCAL-001.md).
