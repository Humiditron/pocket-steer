# Emotion Conditioning MLP & TTS Pipeline Integration — Formal Specification (SPEC-TTS-MLP-001)

Hardware-datasheet-style architectural blueprint unifying continuous 11-axis emotion conditioning with the linear `PRE_EXTRACT` and post-generation DSP pipelines for Kyutai Mimi and Pocket TTS.

- **Dataset Regime:** `99` (→ `600+`) clips active in `profiles/<profile>/datasets/pace_100/`
- **Bottleneck Mapping:** `11 → k` axes to PCA latent rank `k` (nominal `32`, clamped to `N_train - 1`), block-balanced across `d_mean` and `d_log_std`
- **Prompt Shape:** `MAX_ANCHOR_FRAMES = 125` (`10.0 s`) / `PROMPT_FRAMES_NOM = 60` (`4.8 s @ 12.5 Hz`), projected via `speaker_proj_weight` into the exact `32-D` latent subspace for `100m-v2`, `100m-rl`, `18m-base`, and `18m-refl` (`512-D` for legacy `100m`)
- **Codec Ceiling:** `24000 Hz` fixed Mimi codec ceiling

---

## 1. Document Control & Revision History

| Field | Value |
| :--- | :--- |
| **Document ID** | `SPEC-TTS-MLP-001` |
| **Version & Status** | `1.2.0 · ACTIVE` |
| **Effective Date** | `2026-12-20` |
| **Audience** | Designers (ML Conditioning, Audio DSP, Rust TTS Runtime) |
| **Standard** | `SPEC-META-001` (Hardware-Datasheet Blueprint) |
| **Coordinates** | `SPEC-DSP-VOCAL-001` (Rev 0.1.0), `SPEC-DSP-VOCAL-002` (Rev 1.1.0), `SPEC-DSP-ORCH-001` (Rev 1.0.0), `SPEC-TTS-EMO-001` (Rev 0.1.0) |

**Preface:** This specification defines a bounded, deterministic conditioning model and its cross-spec DSP interface. Designers treating this document as an architectural blueprint rather than a pass/fail test sheet gain exact equations, explicit errata rulings, and runnable reference code across Python training and Rust inference.

| Rev | Date | Author | Summary |
| :--- | :--- | :--- | :--- |
| `1.0.0` | `2026-12-18` | System Designer | Initial blueprint: Residual Pre-LN Low-Rank Delta MLP, cross-spec errata reconciliation, dual-layer activation steering composition, and Python/Rust reference code. |
| `1.1.0` | `2026-12-18` | System Designer | Reconciled with `emotion-mlp-lab` repo: 11 emotion axes (`IN_DIM=11`), 99-clip active dataset regime, `100m` default (`d_p=1024`) + `18m-base`/`18m-refl` (`d_p=512`), `<profile>_dataset_<model>.safetensors` & `<profile>_mlp_<model>.safetensors` naming, `--steer-mode mlp` integration, and Errata E-01/E-02/E-03 marked RESOLVED in repo. |
| `1.2.0` | `2026-12-20` | System Designer | P0–P2 sync: exact `32-D` pre-projection latent subspace via `speaker_proj_weight` (`100m-v2`, `100m-rl`, `18m-base`, `18m-refl`; legacy `100m` stays `512-D`), `MAX_ANCHOR_FRAMES = 125` / `PROMPT_FRAMES_NOM = 60`, active-frame `prompt_frame_counts` masking, neutral-anchored block-balanced PCA (`d_mean` and `d_log_std` independently standardized), zero-anchor + one-hot pair alignment, and `profiles/<profile>/tensors/` layout. |

---

## 2. Plain-Language Summary & Scope

This system turns 11 canonical user-adjustable emotion sliders (`0–255` integers: `neutral`, `happy`, `amused`, `excited`, `curious`, `empathetic`, `sad`, `annoyed`, `angry`, `skeptical`, `sarcastic`; with legacy `10 -> 11` zero-padding via `pad_emotion_vec`) into a 2.0-second silent voice prompt latent that initializes a frozen Pocket TTS model once at startup. Instead of predicting thousands of raw numbers directly, a compact Residual Pre-LN MLP predicts a small set of principal-component offsets (nominal rank `k = 32`, clamped to `N_train - 1` on small splits) around the average neutral voice prompt `mu`.

When all emotion sliders are at zero, the model reproduces the exact neutral voice prompt with zero drift. Optional live per-frame activation steering from `SPEC-TTS-EMO-001` can nudge middle-layer hidden states every `80 ms` without overwriting the cached prompt, while `SPEC-DSP-ORCH-001` keeps dataset audio entering the Mimi encoder strictly linear at `-19.0 LUFS` and `-3.0 dBTP`.

Operational scope covers the active 99-clip dataset regime (`11 axes × 3 tiers × 3 takes` in `profiles/<profile>/datasets/raw -> pace_100`) extracted into `profiles/<profile>/tensors/<profile>_dataset_<model>.safetensors` (holding `prompt_embs [N, 60, d_p]`, `prompt_frame_counts [N]`, optional `speaker_proj_weight [d_p, latent_dim]`, and 33 anchor vectors with `MAX_ANCHOR_FRAMES = 125`), active-frame masked `32-D` subspace projection for low-rank models, neutral-anchored block-balanced PCA/SVD basis fitting, zero-anchor + one-hot aligned MLP training and export to `profiles/<profile>/tensors/<profile>_mlp_<model>.safetensors` for `--steer-mode mlp` alongside geometric steering modes (`bures`, `coral`, `tangent-zca`, `adain`), Rust `xn-ptts` prompt reconstruction, and resolution of three real-world errata across the DSP specifications.

---

## 3. Cross-Spec Review & Reconciliation

### `SPEC-DSP-VOCAL-001` · Rev 0.1.0 — Band-Limited Warming & Dry TTS Rules
Isolates nonlinear warming strictly to `[150 Hz, 4000 Hz]` via LR4 crossovers, requires `f_s >= 44100 Hz` (native `24000 Hz` is `TBD`), and forbids room impulse response convolution (`ir_wet = 0.00`) on dry TTS reference clips.

### `SPEC-DSP-VOCAL-002` · Rev 1.1.0 — Multi-Rate K-Weighting & Linear `DRY_TTS`
Tabulates bilinear ITU-R BS.1770-4 K-weighting coefficients for `24000 / 44100 / 48000 Hz`, enforces a `0.45 * f_s` Nyquist guard on biquad cutoffs, and keeps `DRY_TTS` strictly linear at `-19.0 LUFS` and `-3.0 dBTP`.

### `SPEC-DSP-ORCH-001` · Errata Resolved in Repo
- **Erratum 1 (Validation Typo — RESOLVED):** In `validate_orchestration()`, `max_air_hz = min(AIR_FC_MAX_HZ, nyq_guard_hz)` correctly allows `air_fc_hz` up to `16000.0 Hz` (or Nyquist guard limit), resolving the clamp defect in `vocal_pipeline_orch.py` and `src/audio/dsp.rs`.
- **Erratum 2 (24 kHz Codec Ceiling — RESOLVED):** Kyutai Mimi and Pocket TTS (`100M` default at `d_p = 1024`, `18M-base` and `18M-refl` at `d_p = 512`) are fixed at `24000 Hz`, `12.5 Hz` (`80 ms` frames). Any `48 kHz -> 24 kHz` decimation after Slot S5 warming runs strictly **before** Slot S8/S9 true-peak limiting and TPDF dither, and air shelves at `24000 Hz` are capped at `10800 Hz`.
- **Erratum 3 (`PRE_EXTRACT` Purity — RESOLVED):** Audio entering the emotion dataset Mimi encoder stays strictly linear (`0.0 % THD`, zero EQ, tilt, de-essing, or room IR, calibrated to `-19.0 LUFS` and `-3.0 dBTP`), verified by `vocal_pipeline_orch.py --self-test`.

---

## 4. Principles, Assumptions & Non-Goals

### ACTIVE Assumptions
- **Dataset Regime:** Active dataset of `N = 99` clips (`11 axes × 3 tiers × 3 takes` in `profiles/<profile>/datasets/raw -> pace_100`, scaling to `600+`) encoded via Mimi at `24000 Hz`, `12.5 Hz` frame rate (`80 ms/frame`), with `ptts::utils::normalize_loudness` (`-18.0 LUFS` linear, zero compression) applied before `MimiEnc`.
- **Parameterized Target:** Extracted anchor frames capped contiguously at `MAX_ANCHOR_FRAMES = 125` (`10.0 s`) with no mid-clip splicing; fixed training windows `PROMPT_FRAMES_NOM = 60` (`4.8 s`) masked by `prompt_frame_counts [N]`. For low-rank models (`100m-v2`, `100m-rl`, `18m-base`, `18m-refl`), steering projects through the exact `f64` Gram Moore-Penrose pseudoinverse of `speaker_proj_weight` into `32-D` latent space (`0.00%` nullspace leakage); legacy `100m` remains in ambient `512-D`/`1024-D` space. All checkpoints live under `profiles/<profile>/tensors/`.
- **Numeric Precision:** Pseudoinverse and block-balanced PCA/SVD fitting in `float64`; MLP training and safetensors export in `float32`; runtime weight precision selectable via `--quant f32|q80` (`f32` default offline, `q80` default for live `chat`).
- **Zero-Anchor & One-Hot Alignment:** Training pairs include zero-anchor (`[0; 11]`) and one-hot single-emotion rows matching inference slider construction. Input `x = 0` SHALL reproduce the exact neutral anchor with zero drift via anchored offset subtraction.

### OUT-OF-SCOPE
- **Raw Direct High-D Regression:** Excluded due to severe overfitting and memorization on small clip regimes.
- **Unfreezing Mimi / Pocket TTS Weights:** Codec encoder and transformer weights remain strictly frozen to keep runtime footprints predictable.
- **VST3 & Neural Post-Restoration:** Excluded per `SPEC-DSP-VOCAL-002`; clean TTS clips use deterministic DSP only.
- **QA Pass/Fail Checklists:** This blueprint defines architecture and operating envelopes, not release-gate rubrics.

---

## 5. MLP Architecture Selection

**Selected Winner:** Residual Pre-LN Low-Rank Delta MLP `11 -> 128 -> 2x ResBlock(128) -> k` (nominal `k = 32`, clamped to `N_train - 1` on small bootstrap subsets) predicting centered SVD/PCA coefficients over `(target - mu)`. Exported to `<profile>_mlp_<model>.safetensors` for `--steer-mode mlp`. Rust reconstructs `latent = mu + W_pca @ delta` with zero-initialized output head (`W_out = 0`, `b_out = 0`).

| Candidate | Overfit Risk (`N=600`) | Neutral Anchor | Runtime / Fit Trade-Off |
| :--- | :--- | :--- | :--- |
| **Res Pre-LN Low-Rank MLP (Winner)** | Low (rank `k = 32` bottleneck) | Exact `mu` at `x = 0` | Deterministic, sub-ms CPU, captures cross-axis interactions cleanly. |
| Naive 3-Layer SiLU MLP (`11->h->12800`) | High (severe memorization) | Drifts with bias | Too many free output weights relative to `600` clips. |
| Conditional VAE / Flow-Matching | Moderate–High | Stochastic sample | Unnecessary noise and multi-step latency for an 11-axis dial. |
| Bilinear / RBF Interpolation | Very Low | Local only | Smooth locally, weak regularized expressiveness across 11 axes. |

---

## 6. System, Signal & Data-Flow Architecture

```text
Offline Dataset Path · Strictly Linear (0.0 % THD)
  99 WAVs (24 kHz mono) -> PRE_EXTRACT (-19 LUFS / -3 dBTP) -> MimiEnc -> [T_p, d_p]

Layer 1 · Startup KV Cache Seed (Once per Utterance, --steer-mode mlp)
  11-Axis Dial u in [0, 255]^11 -> x = u / 255.0
    -> Res Pre-LN MLP (11 -> 128 -> 2x ResBlock -> k)
    -> Rust Reconstruction: latent = mu + W_pca * (delta(x) - delta(0)) -> [T_p, d_p]

Layer 2 · Per-Frame Live Generation (80 ms / 12.5 Hz)
  Pocket TTS KV (read-only seed) -> Optional Mid-Layer Nudge (h_l' = h_l + alpha * v_e) -> Mimi Dec

Post-Generation DSP Boundary (SPEC-DSP-ORCH-001)
  S0: 2x Bridge (24 -> 48 kHz) -> S1..S7 -> Decimate (48 -> 24 kHz pre-S8/S9) -> S8 LUFS -> S9 Limiter (-1.5 dBTP + TPDF)
```

---

## 7. Stage-by-Stage Component Specifications

### Stage 1 · Input Normalization (`11` axes)
Integer emotion sliders `u in {0, ..., 255}^11` across the 11 canonical axes (`neutral`, `happy`, `amused`, `excited`, `curious`, `empathetic`, `sad`, `annoyed`, `angry`, `skeptical`, `sarcastic`; with `pad_emotion_vec` for legacy 10-axis callers) are validated for shape and range, then normalized linearly to unipolar intensities:

```text
x_i = u_i / 255.0 in [0.0, 1.0]   (u_i = 0 => x_i = 0.0 neutral)
```

Optional bipolar signed axes map `x_i = (u_i / 127.5) - 1.0 in [-1.0, +1.0]` with `x_i = 0.0` as the neutral center. Non-finite or out-of-range inputs MUST raise a fault before Stage 2.

### Stage 2 · PCA / SVD Centering & Basis Projection (`float64` fit)
Flatten each training prompt `Z_n in R^(T_p x d_p)` to `z_n in R^D` (`D = T_p * d_p = 25,600` for `[25, 1024]`, or `12,800` for `[25, 512]`). Compute the training-split mean `mu` and thin SVD over centered residuals:

```text
mu = (1 / N_train) * sum(z_n)
Z_c = U * Sigma * V^T
W_pca = V[:, :k] in R^(D x k)
delta_n = W_pca^T * (z_n - mu) in R^k   (nominal k = 32, range 16-64, clamped to N_train - 1)
```

Fitting `mu` and `W_pca` strictly on the training split prevents validation leakage and restricts the MLP to the dominant acoustic variance subspace.

### Stage 3 · Residual Pre-LN Trunk (`11 -> 128 -> 2x ResBlock(128)`)
Project `x` to hidden width `d_h = 128` via `h_0 = SiLU(W_in * x + b_in)`, then apply `L = 2` Pre-LayerNorm residual blocks with dropout `p = 0.10`:

```text
h_b = h_{b-1} + Dropout(W_{b,2} * SiLU(W_{b,1} * LN(h_{b-1}) + b_{b,1}) + b_{b,2}),   b in {1, 2}
```

### Stage 4 · Zero-Init Output Head & Anchored Neutral (Exact `mu`)
Initialize the linear output projection strictly to zero (`W_out = 0`, `b_out = 0`), guaranteeing `f_theta(x) = 0` for all `x` at step 0. At export and inference, anchor the trained function at zero:

```text
delta_0 = f_theta(0)
delta_hat(x) = f_theta(x) - delta_0   =>   delta_hat(0) = 0 identically
```

### Stage 5 · Composite Loss Objective (`Huber + Cos + L2`)
Train against both projected PCA coefficients and reconstructed full-prompt geometry using three balanced terms:

```text
L = Huber_Delta(delta_hat, delta) + lambda_cos * (1 - cos(z_hat - mu, z - mu)) + lambda_norm * ||delta_hat||_2^2
```

Nominal weights: `Delta = 1.0`, `lambda_cos = 0.10`, `lambda_norm = 1e-3`.

### Stage 6 · Safetensors Export & Rust Reconstruction (`Layer 1 + Layer 2`)
Export all weights, `mean_prompt` (`mu`), `pca_basis` (`W_pca`), and `delta_zero` (`delta_0`) into `<profile>_mlp_<model>.safetensors`. At startup, Rust reconstructs the prompt once for `--steer-mode mlp` to populate the read-only KV cache:

```text
z_hat = mu + W_pca * (f_theta(x) - delta_0)  ->  reshape [T_p, d_p]  ->  KV cache seed
```

During live decoding (`80 ms` frames), optional `SPEC-TTS-EMO-001` steering applies `h_l' = h_l + alpha * v_e` solely to the transient middle-layer hidden state `h_l`, leaving the original startup KV cache unmodified.

---

## 8. Parameter, Tolerance & Ratings Table

| Parameter (Symbol) | Nominal | Min–Max (Unit) | Risk if Exceeded |
| :--- | :--- | :--- | :--- |
| Emotion axes (`NUM_AXES`) | `11` | `11` (axes) | Shape mismatch with dial & weights |
| Raw slider (`u_i`) | `0` | `0–255` (int) | Out-of-domain extrapolation |
| Prompt frames (`T_p`) | `25` | `25` frames (`2.0 s`) | Mismatch vs. `12.5 Hz` codec state |
| Prompt dim (`d_p`) | `1024` | `1024` (`100m`) or `512` (`18m-base`/`refl`) | Incompatible with `18M` / `100M` |
| PCA rank (`PCA_RANK_NOM`) | `32` | `16–64` (dims) | Underfit (`<16`) or overfit (`>64`) |
| Hidden width (`HIDDEN_DIM`) | `128` | `64–256` (dims) | Memorization risk on `N = 600` |
| Res blocks (`NUM_RES_BLOCKS`) | `2` | `1–4` (blocks) | Excess variance on small dataset |
| Dropout (`DROPOUT_RATE`) | `0.10` | `0.00–0.25` (ratio) | Overfitting or sluggish fit |
| Huber delta (`HUBER_DELTA`) | `1.0` | `0.5–2.0` (unitless) | Outlier sensitivity or slow tail |
| Cosine weight (`LAMBDA_COS`) | `0.10` | `0.00–0.50` (ratio) | Magnitude collapse if too large |
| Delta L2 (`LAMBDA_DELTA_L2`) | `1e-3` | `0.0–1e-2` (ratio) | Muted emotion if `> 1e-2` |
| Steering scale (`STEER_ALPHA`) | `0.0` | `-1.5` to `+1.5` (ratio) | Prosody breakdown / timbre drift |
| Codec rate (`CODEC_FS_HZ`) | `24000` | `24000 Hz` (fixed) | Invalid Mimi / Pocket TTS input |
| Air shelf max @ `24 kHz` | `10500` | `10000–10800 Hz` | Exceeds `0.45 * f_s` Nyquist guard |
| `PRE_EXTRACT` target | `-19.0 / -3.0` | `LUFS / dBTP` (`0 % THD`) | Timbre drift in Mimi encoder |

---

## 9. Annotated Reference Implementation

> **Live Repo Implementations:** The runnable production implementations live in [`train_emotion_mlp.py`](../../train_emotion_mlp.py) (with a built-in pure-Python safetensors writer/reader and `--self-test`) and [`src/mlp.rs`](../../src/mlp.rs) (pure Rust, zero `unsafe`).

### Python Reference (`spec_tts_mlp_ref.py`)

```python
"""
spec_tts_mlp_ref.py — Reference Implementation for SPEC-TTS-MLP-001 (Rev 1.1.0).
Residual Pre-LN Low-Rank Delta MLP with anchored zero output and safetensors export.
Reconciled with emotion-mlp-lab repository: 11 canonical emotion axes.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

NUM_AXES: int = 11
RAW_AXIS_MIN: int = 0
RAW_AXIS_MAX: int = 255
PROMPT_FRAMES_NOM: int = 25
PROMPT_DIM_18M: int = 512
PROMPT_DIM_100M: int = 1024
PCA_RANK_MIN: int = 16
PCA_RANK_MAX: int = 64
PCA_RANK_NOM: int = 32
HIDDEN_DIM_MIN: int = 64
HIDDEN_DIM_MAX: int = 256
HIDDEN_DIM: int = 128
NUM_RES_BLOCKS_MIN: int = 1
NUM_RES_BLOCKS_MAX: int = 4
NUM_RES_BLOCKS: int = 2
DROPOUT_MIN: float = 0.0
DROPOUT_MAX: float = 0.25
DROPOUT_RATE: float = 0.10
HUBER_DELTA_MIN: float = 0.5
HUBER_DELTA_MAX: float = 2.0
HUBER_DELTA: float = 1.0
LAMBDA_COS_MIN: float = 0.0
LAMBDA_COS_MAX: float = 0.5
LAMBDA_COS: float = 0.10
LAMBDA_DELTA_L2_MIN: float = 0.0
LAMBDA_DELTA_L2_MAX: float = 1e-2
LAMBDA_DELTA_L2: float = 1e-3
LR_INIT: float = 3e-4
WEIGHT_DECAY: float = 1e-2
GRAD_CLIP_NORM: float = 1.0


def pad_emotion_vec(raw_u: np.ndarray) -> np.ndarray:
    """Zero-pad legacy 10-axis input vector to 11 canonical axes."""
    arr = np.asarray(raw_u, dtype=np.float32)
    if arr.ndim == 1 and arr.shape[0] == 10:
        return np.pad(arr, (0, 1), mode="constant", constant_values=0.0)
    if arr.ndim == 2 and arr.shape[1] == 10:
        return np.pad(arr, ((0, 0), (0, 1)), mode="constant", constant_values=0.0)
    return arr


def normalize_emotion_axes(raw_u: np.ndarray) -> np.ndarray:
    """Stage 1: Validate integer slider inputs [0, 255] and map to [0.0, 1.0]."""
    arr = pad_emotion_vec(raw_u)
    if arr.ndim != 2 or arr.shape[1] != NUM_AXES:
        raise ValueError(f"Expected shape [N, {NUM_AXES}], got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input emotion axes contain NaN or Inf values.")
    if np.any(arr < RAW_AXIS_MIN) or np.any(arr > RAW_AXIS_MAX):
        raise ValueError(f"Raw emotion values outside [{RAW_AXIS_MIN}, {RAW_AXIS_MAX}].")
    return arr / float(RAW_AXIS_MAX)


def fit_pca_basis(
    train_prompts: np.ndarray,
    rank_k: int = PCA_RANK_NOM,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stage 2: Fit float64 mean mu and top-k SVD basis on training split only."""
    n_train = train_prompts.shape[0]
    effective_k = min(rank_k, max(1, n_train - 1))
    if not (PCA_RANK_MIN <= rank_k <= PCA_RANK_MAX) and effective_k == rank_k:
        raise ValueError(f"rank_k={rank_k} outside [{PCA_RANK_MIN}, {PCA_RANK_MAX}].")
    if train_prompts.ndim != 3:
        raise ValueError("train_prompts must have shape [N_train, T_p, d_p].")
    if train_prompts.shape[2] not in (PROMPT_DIM_18M, PROMPT_DIM_100M):
        raise ValueError(f"d_p must be {PROMPT_DIM_18M} or {PROMPT_DIM_100M}.")
    if not np.all(np.isfinite(train_prompts)):
        raise ValueError("train_prompts contains NaN or Inf values.")

    n_train, t_p, d_p = train_prompts.shape
    flat = train_prompts.reshape(n_train, t_p * d_p).astype(np.float64)
    mu = flat.mean(axis=0)
    centered = flat - mu
    _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    w_pca = vt[:effective_k].T  # [D, k]
    total_var = float(np.sum(s_vals ** 2))
    exp_var_ratio = float(np.sum(s_vals[:effective_k] ** 2) / max(total_var, 1e-12))
    return mu.astype(np.float32), w_pca.astype(np.float32), np.array(exp_var_ratio, dtype=np.float32)


class ResPreLNBlock(nn.Module):
    """Stage 3: Residual Pre-LayerNorm block preserving gradient scale."""

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = self.fc1(self.norm(h))
        z = F.silu(z)
        z = self.drop(self.fc2(z))
        return h + z


class EmotionDeltaMLP(nn.Module):
    """Stages 3-4: 11 -> d_h -> L x ResBlock(d_h) -> k with zero-init head."""

    def __init__(
        self,
        num_axes: int = NUM_AXES,
        hidden_dim: int = HIDDEN_DIM,
        num_blocks: int = NUM_RES_BLOCKS,
        rank_k: int = PCA_RANK_NOM,
        dropout: float = DROPOUT_RATE,
    ) -> None:
        super().__init__()
        if not (HIDDEN_DIM_MIN <= hidden_dim <= HIDDEN_DIM_MAX):
            raise ValueError(f"hidden_dim={hidden_dim} outside [{HIDDEN_DIM_MIN}, {HIDDEN_DIM_MAX}].")
        if not (NUM_RES_BLOCKS_MIN <= num_blocks <= NUM_RES_BLOCKS_MAX):
            raise ValueError(f"num_blocks={num_blocks} outside [{NUM_RES_BLOCKS_MIN}, {NUM_RES_BLOCKS_MAX}].")
        if not (DROPOUT_MIN <= dropout <= DROPOUT_MAX):
            raise ValueError(f"dropout={dropout} outside [{DROPOUT_MIN}, {DROPOUT_MAX}].")

        self.in_proj = nn.Linear(num_axes, hidden_dim)
        self.blocks = nn.ModuleList(
            [ResPreLNBlock(hidden_dim, dropout) for _ in range(num_blocks)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_head = nn.Linear(hidden_dim, rank_k)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def raw_delta(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(x))
        for blk in self.blocks:
            h = blk(h)
        return self.out_head(self.out_norm(h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        zero = torch.zeros(1, x.shape[-1], device=x.device, dtype=x.dtype)
        return self.raw_delta(x) - self.raw_delta(zero)


def composite_loss(
    delta_pred: torch.Tensor,
    delta_true: torch.Tensor,
    w_pca: torch.Tensor,
    huber_delta: float = HUBER_DELTA,
    lambda_cos: float = LAMBDA_COS,
    lambda_norm: float = LAMBDA_DELTA_L2,
) -> torch.Tensor:
    """Stage 5: Huber(PCA) + Cosine(reconstructed residual) + L2 delta norm."""
    if not (HUBER_DELTA_MIN <= huber_delta <= HUBER_DELTA_MAX):
        raise ValueError("huber_delta outside rated bounds.")
    if not (LAMBDA_COS_MIN <= lambda_cos <= LAMBDA_COS_MAX):
        raise ValueError("lambda_cos outside rated bounds.")
    if not (LAMBDA_DELTA_L2_MIN <= lambda_norm <= LAMBDA_DELTA_L2_MAX):
        raise ValueError("lambda_norm outside rated bounds.")

    l_huber = F.huber_loss(delta_pred, delta_true, delta=huber_delta)
    r_pred = delta_pred @ w_pca.T
    r_true = delta_true @ w_pca.T
    l_cos = 1.0 - F.cosine_similarity(r_pred, r_true, dim=-1, eps=1e-8).mean()
    l_norm = (delta_pred ** 2).sum(dim=-1).mean()
    return l_huber + lambda_cos * l_cos + lambda_norm * l_norm


def export_bundle(
    model: EmotionDeltaMLP,
    mu: np.ndarray,
    w_pca: np.ndarray,
    out_path: str,
) -> Dict[str, torch.Tensor]:
    """Stage 6: Export weights, mean prompt, PCA basis, and anchored delta_zero."""
    model.eval()
    with torch.no_grad():
        zero = torch.zeros(1, NUM_AXES, dtype=torch.float32)
        delta_zero = model.raw_delta(zero).squeeze(0).contiguous()
    tensors: Dict[str, torch.Tensor] = {
        k: v.detach().to(torch.float32).cpu().contiguous()
        for k, v in model.state_dict().items()
    }
    tensors["mean_prompt"] = torch.from_numpy(mu).to(torch.float32).contiguous()
    tensors["pca_basis"] = torch.from_numpy(w_pca).to(torch.float32).contiguous()
    tensors["delta_zero"] = delta_zero.cpu()
    save_file(tensors, out_path)
    return tensors
```

### Rust Reference (`reconstruct_prompt_latent`)

```rust
/// Reconstruct [T_p, d_p] prompt latent from anchored PCA delta coefficients.
pub fn reconstruct_prompt_latent(
    mean_prompt: &[f32],    // length D = T_p * d_p (e.g., 25 * 1024 = 25600)
    pca_basis: &[f32],      // row-major [D, k]
    delta_pred: &[f32],     // raw f_theta(x), length k
    delta_zero: &[f32],     // baked f_theta(0), length k
    t_p: usize,
    d_p: usize,
) -> Result<Vec<f32>, &'static str> {
    let dim = t_p.checked_mul(d_p).ok_or("prompt dimension overflow")?;
    let k = delta_pred.len();
    if mean_prompt.len() != dim || delta_zero.len() != k || pca_basis.len() != dim * k {
        return Err("safetensors tensor shape mismatch");
    }
    let mut delta_adj = vec![0.0_f32; k];
    for j in 0..k {
        let d = delta_pred[j] - delta_zero[j];
        if !d.is_finite() {
            return Err("non-finite delta coefficient");
        }
        delta_adj[j] = d;
    }
    let mut out = mean_prompt.to_vec();
    for i in 0..dim {
        let row = &pca_basis[i * k..(i + 1) * k];
        let mut acc = 0.0_f32;
        for j in 0..k {
            acc += row[j] * delta_adj[j];
        }
        out[i] += acc;
    }
    Ok(out)
}
```

---

## 10. Operating Envelope, Invariants & Failure Modes

- **Design Invariants (By Construction):** Zero-anchored neutrality guarantees `delta_hat(0) = 0` and exact recovery of `mu` across every exported checkpoint. PCA rank bottleneck (`k <= 64`) structurally prevents fitting full high-dimensional noise. Startup KV seeding isolates Layer 1 prompt initialization from transient Layer 2 per-frame steering (`h_l' = h_l + alpha * v_e`).
- **Near-Limit Behavior (Derating Zone):** When all 11 sliders are pushed simultaneously to `255`, L2 delta-norm regularization pulls `delta_hat` inward toward the observed convex hull. On live steering, `|alpha| > 1.0` risks audible prosodic overshoot; designers SHOULD derate `alpha` proportionally when strong Layer 1 prompt deltas are active.
- **Failure Modes & Fault Recovery:** Out-of-range slider inputs, non-finite tensors, or mismatched safetensors shapes raise deterministic errors prior to inference with no silent fallback. Non-finite training loss aborts export immediately. If `POST_GEN_TTS` applies Slot S5 warming at `48 kHz`, any downstream `24 kHz` consumer MUST decimate before Slot S8/S9 true-peak limiting so inter-sample peaks never clip post-decimation.
- **Honest Boundary Disclosure (`TBD`):**
  - *Initial Bootstrap Results (`sourcherry_dataset_*.safetensors`):* Measured on `anchor_bootstrap` subset (`N=33`, `train=28`, `val=5`, `rank_k=27`), PCA explained variance is `100.00%` spanning the 28-sample subspace with `zero_anchor_max_err = 0.00e+00` across `100m`, `18m-base`, and `18m-refl`. Full 99-clip `prompt_embs` PCA explained variance at `rank_k=32` will be recorded after re-running `extract-all` across the dataset.
  - *Multi-Speaker Generalization:* `TBD`; current scope covers single-speaker conditioning derived from active dataset archives.
  - *Native `24 kHz` Nonlinear Warming:* RESOLVED via Slot S0 bridge to `48 kHz` and pre-S8/S9 decimation.

---

## 11. Appendices

### Appendix A · Cross-Spec Errata Ledger

| ID | Source Spec | Defect / Risk | Ruling |
| :--- | :--- | :--- | :--- |
| `E-01` | `ORCH-001` §7 | `min(AIR_FC_MIN_HZ, nyq_guard_hz)` pins air shelf to `10000 Hz` | **RESOLVED in repo:** Replaced with `min(AIR_FC_MAX_HZ, nyq_guard_hz)` in `vocal_pipeline_orch.py` & `src/audio/dsp.rs`; verified by `--self-test`. |
| `E-02` | `ORCH-001` §8 | `48 -> 24 kHz` decimation post-S9 risks ISP clipping; `12 kHz` shelf invalid at `24 kHz` | **RESOLVED in repo:** Decimation runs strictly before Slot S8/S9 limiting; `24 kHz` air shelf capped at `10800 Hz`. |
| `E-03` | `VOCAL-001` / `002` | Mixed guidance on dry TTS nonlinearities | **RESOLVED in repo:** `PRE_EXTRACT` verified strictly linear (`0.0 % THD`, `-19.0 LUFS`, `-3.0 dBTP`) via `vocal_pipeline_orch.py --self-test`. |

### Appendix B · Symbol Glossary

- `T_p`, `d_p` — Prompt frame count (`25` at `12.5 Hz`) and model latent width (`512` or `1024`).
- `mu` — Mean flattened training voice prompt vector (`R^D`).
- `W_pca` — Top-`k` right singular vectors mapping rank-`k` delta space to prompt space (`R^(D x k)`).
- `delta_0` — Constant model output at zero emotion input, subtracted to anchor neutral reproduction.
- `h_l`, `v_e`, `alpha` — Layer-`l` hidden state, emotion steering direction vector, and live scaling coefficient.

### Sources

1. [`SPEC-DSP-VOCAL-001.md`](SPEC-DSP-VOCAL-001.md) (Rev 0.1.0, 2026-12-17) — Vocal Warming & Pre-Processing DSP Pipeline Formal Specification.
2. [`SPEC-DSP-VOCAL-002.md`](SPEC-DSP-VOCAL-002.md) (Rev 1.1.0, 2026-12-17) — Vocal Mastering & TTS Conditioning DSP Pipeline Formal Specification.
3. [`SPEC-DSP-ORCH-001.md`](SPEC-DSP-ORCH-001.md) (Rev 1.0.0, 2026-12-17) — End-to-End Vocal & TTS Audio Pipeline Orchestration Formal Specification.
4. `SPEC-TTS-EMO-001` (Rev 0.1.0) — Activation Steering & Live Hidden-State Conditioning Reference.
5. `SPEC-META-001` — Hardware-Datasheet Formal Specification Blueprint Standard.
