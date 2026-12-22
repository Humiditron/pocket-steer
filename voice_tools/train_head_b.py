#!/usr/bin/env python3
"""SPEC-TTS-HYBRID-001 (Rev 1.1.0) Head B Core-Nudge trainer and self-test.

Trains the transformer hidden-state steering head (Head B: 11 -> 128 -> d_model)
against real Flow LM middle-layer hidden states extracted by
`emotion-mlp-lab.exe extract-hidden` into `<profile>_hidden_<model>.safetensors`,
and exports `<profile>_hybrid_<model>.safetensors` for pure-Rust inference in
`src/hybrid.rs`.
"""

__all__ = [
    "ALPHA_MAX",
    "ALPHA_MIN",
    "ALPHA_NOMINAL",
    "HEAD_B_HIDDEN",
    "IN_DIM",
    "MODEL_PROFILES",
    "MOOD_NORM_CEIL",
    "MOOD_NORM_MAX",
    "MOOD_NORM_REL_FRAC",
    "NEUTRAL_BLEED_MAX",
    "W_ORTH_SINGLE_SPK",
    "ZERO_ANCHOR_TOL",
    "HeadBMLP",
    "LossConfig",
    "ModelProfile",
    "TrainConfig",
    "build_aligned_training_pairs",
    "export_head_b_safetensors",
    "find_neutral_mask",
    "head_b_composite_loss",
    "load_safetensors_numpy",
    "main",
    "run_self_test",
    "save_safetensors_numpy",
    "train_head_b",
]

import argparse
import json
import math
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, override

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

IN_DIM = 11
HEAD_B_HIDDEN = 128
ALPHA_MIN = 0.0
ALPHA_NOMINAL = 0.9
ALPHA_MAX = 1.2
MOOD_NORM_MAX = 0.35
MOOD_NORM_REL_FRAC = 0.45
MOOD_NORM_CEIL = 32.0
NEUTRAL_BLEED_MAX = 25.0
ZERO_ANCHOR_TOL = 1e-6
W_ORTH_SINGLE_SPK = 0.0

_SAFETENSORS_HEADER_BYTES = 8
_MIN_TRAIN_CLIPS = 6
_SLIDERS_NDIM = 2
_HIDDEN_ALL_NDIM = 3
_SELF_TEST_NORM_FLOOR = 5.0
_SELF_TEST_NORM_TOL = 1e-4


@dataclass(frozen=True, slots=True)
class ModelProfile:
    """Layer topology and safe hook-layer bounds for a Pocket TTS variant."""

    name: str
    model_slug: str
    d_p: int
    d_model: int
    num_heads: int
    num_layers: int
    hook_layer_min: int
    hook_layer_max: int
    hook_layer_default: int

    def validate_hook_layer(self, layer_idx: int) -> None:
        """Verify `layer_idx` falls within the model's safe middle-layer band.

        Args:
            layer_idx: Flow LM transformer layer index.

        Raises:
            ValueError: If `layer_idx` is outside `[hook_layer_min, hook_layer_max]`
                or `>= num_layers`.
        """
        in_band = self.hook_layer_min <= layer_idx <= self.hook_layer_max
        if not in_band or layer_idx >= self.num_layers:
            msg = (
                f"Hook layer {layer_idx} out of bounds for {self.name} "
                f"(num_layers={self.num_layers}, "
                f"safe band {self.hook_layer_min}..={self.hook_layer_max})"
            )
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class LossConfig:
    """Weights and normalization reference for `head_b_composite_loss`."""

    weights: tuple[float, float, float, float] = (1.0, 0.5, 0.25, W_ORTH_SINGLE_SPK)
    u_spk: torch.Tensor | None = None
    h_norm_ref: float | None = None
    norm_max: float | None = None


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Hyperparameters and speaker-orthogonality settings for `train_head_b`."""

    profile: ModelProfile
    hook_layer: int
    epochs: int = 400
    lr: float = 3e-4
    weight_decay: float = 1e-2
    w_orth: float = W_ORTH_SINGLE_SPK
    u_spk: np.ndarray | None = None
    seed: int = 42


MODEL_PROFILES: dict[str, ModelProfile] = {
    "100m": ModelProfile("100m", "100m", 1024, 1024, 16, 6, 2, 4, 3),
    "100m-v2": ModelProfile("100m-v2", "100m_v2", 1024, 1024, 16, 6, 2, 4, 3),
    "100m-rl": ModelProfile("100m-rl", "100m_rl", 1024, 1024, 16, 6, 2, 4, 3),
    "18m-base": ModelProfile("18m-base", "18m_base", 512, 512, 8, 8, 3, 5, 4),
    "18m-refl": ModelProfile("18m-refl", "18m_refl", 512, 512, 8, 8, 3, 5, 4),
}

_DTYPE_TO_NP: dict[str, Any] = {
    "F32": np.float32,
    "F64": np.float64,
    "I64": np.int64,
    "I32": np.int32,
    "U8": np.uint8,
}

_NP_TO_DTYPE: dict[np.dtype[Any], str] = {
    np.dtype(np.float32): "F32",
    np.dtype(np.float64): "F64",
    np.dtype(np.int64): "I64",
    np.dtype(np.int32): "I32",
    np.dtype(np.uint8): "U8",
}


def load_safetensors_numpy(path: Path) -> dict[str, np.ndarray]:
    """Read a `.safetensors` file into a dictionary of NumPy arrays.

    Args:
        path: Path to the `.safetensors` file.

    Returns:
        Mapping of tensor names to contiguous NumPy arrays.

    Raises:
        ValueError: If the file is shorter than the 8-byte header prefix.
    """
    raw = path.read_bytes()
    if len(raw) < _SAFETENSORS_HEADER_BYTES:
        msg = f"Corrupt safetensors file (too short): {path}"
        raise ValueError(msg)
    header_len = struct.unpack("<Q", raw[:_SAFETENSORS_HEADER_BYTES])[0]
    header = json.loads(
        raw[_SAFETENSORS_HEADER_BYTES : _SAFETENSORS_HEADER_BYTES + header_len].decode(
            "utf-8"
        )
    )
    data_start = _SAFETENSORS_HEADER_BYTES + header_len
    tensors: dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype = _DTYPE_TO_NP[info["dtype"]]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        count = (end - start) // np.dtype(dtype).itemsize
        arr = np.frombuffer(raw, dtype=dtype, count=count, offset=data_start + start)
        tensors[name] = arr.reshape(shape).copy()
    return tensors


def save_safetensors_numpy(
    tensors: dict[str, np.ndarray],
    path: Path,
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a dictionary of NumPy arrays to a `.safetensors` file.

    Args:
        tensors: Mapping of tensor names to NumPy arrays.
        path: Destination file path.
        metadata: Optional string metadata dictionary stored under `__metadata__`.
    """
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name])
        dtype_tag = _NP_TO_DTYPE[arr.dtype]
        raw = arr.tobytes()
        header[name] = {
            "dtype": dtype_tag,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for chunk in chunks:
            handle.write(chunk)


class HeadBMLP(nn.Module):
    """SPEC-TTS-HYBRID-001 Stage 3 Head B: 11 -> 128 (LN + SiLU) -> d_model."""

    def __init__(
        self,
        d_model: int,
        *,
        hidden_dim: int = HEAD_B_HIDDEN,
        norm_max: float = MOOD_NORM_MAX,
    ) -> None:
        """Initialize the zero-anchored Head B steering MLP.

        Args:
            d_model: Flow LM transformer hidden dimension.
            hidden_dim: Intermediate LayerNorm/SiLU hidden width.
            norm_max: Smooth radial L2 norm ceiling for output vectors.

        Raises:
            ValueError: If `norm_max` is outside `(0.0, MOOD_NORM_CEIL]`.
        """
        super().__init__()
        if not (0.0 < norm_max <= MOOD_NORM_CEIL):
            msg = f"norm_max={norm_max} must be in (0.0, {MOOD_NORM_CEIL}]"
            raise ValueError(msg)
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.norm_max = float(norm_max)

        self.in_proj = nn.Linear(IN_DIM, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.out_proj = nn.Linear(hidden_dim, d_model)

        # Zero-init output projection so training starts at exact neutral identity.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def raw_forward(self, s: torch.Tensor) -> torch.Tensor:
        """Evaluate the un-anchored MLP projection before zero-anchoring.

        Args:
            s: Normalized emotion slider tensor of shape `[B, 11]`.

        Returns:
            Raw hidden-state delta tensor of shape `[B, d_model]`.
        """
        h = self.in_proj(s)
        h = F.silu(self.norm(h))
        return self.out_proj(h)

    @override
    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """Compute zero-anchored, norm-bounded hidden-state mood delta.

        Args:
            s: Normalized emotion slider tensor of shape `[B, 11]`.

        Returns:
            Bounded mood delta tensor of shape `[B, d_model]`.
        """
        zero_in = torch.zeros((1, IN_DIM), dtype=s.dtype, device=s.device)
        raw = self.raw_forward(s) - self.raw_forward(zero_in)
        scaled_sq = ((raw / self.norm_max) ** 2).sum(dim=-1, keepdim=True)
        # Smooth radial tanh(r)/r factor keeps d(output)/d(raw) = I at exact zero init.
        r = torch.sqrt(scaled_sq + 1e-12)
        return raw * (torch.tanh(r) / r)


def find_neutral_mask(sliders_255: np.ndarray) -> tuple[np.ndarray, str]:
    """Identify pure-neutral clips or a neutral-dominant cluster when jittered.

    Args:
        sliders_255: Array of shape `[N, 11]` containing 0..255 emotion sliders.

    Returns:
        Tuple of ``(boolean_mask, baseline_mode)``.
    """
    exact_mask = sliders_255[:, 1:].sum(axis=1) == 0
    if np.any(exact_mask):
        return exact_mask, "pure_neutral"
    cluster_mask = (sliders_255[:, 0] > 0) & (
        sliders_255[:, 1:].max(axis=1) <= NEUTRAL_BLEED_MAX
    )
    if np.any(cluster_mask):
        return cluster_mask, "neutral_cluster"
    return np.ones(len(sliders_255), dtype=bool), "global_mean"


def build_aligned_training_pairs(
    sliders_255: np.ndarray,
    dh: np.ndarray,
    h_base: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align training inputs with zero-anchor neutral and one-hot single-emotion tags.

    Args:
        sliders_255: Emotion sliders `[N, 11]` in `[0, 255]`.
        dh: Target hidden-state deltas `[N, d_model]`.
        h_base: Neutral baseline hidden states `[N, d_model]`.

    Returns:
        Tuple of ``(x_aug, dh_aug, h_base_aug)`` NumPy arrays.
    """
    s_norm = (sliders_255.astype(np.float32) / 255.0).clip(0.0, 1.0)
    neut_mask, _ = find_neutral_mask(sliders_255)
    x_list: list[np.ndarray] = []
    dh_list: list[np.ndarray] = []
    hb_list: list[np.ndarray] = []
    for i in range(len(sliders_255)):
        if neut_mask[i]:
            x_list.append(np.zeros(IN_DIM, dtype=np.float32))
            dh_list.append(dh[i])
            hb_list.append(h_base[i])
            continue
        x_list.append(s_norm[i])
        dh_list.append(dh[i])
        hb_list.append(h_base[i])
        primary_idx = 1 + int(np.argmax(sliders_255[i, 1:]))
        if sliders_255[i, primary_idx] > 0:
            x_oh = np.zeros(IN_DIM, dtype=np.float32)
            x_oh[primary_idx] = s_norm[i, primary_idx]
            x_list.append(x_oh)
            dh_list.append(dh[i])
            hb_list.append(h_base[i])
    return (
        np.stack(x_list, axis=0),
        np.stack(dh_list, axis=0),
        np.stack(hb_list, axis=0),
    )


def head_b_composite_loss(
    mood_vec: torch.Tensor,
    dh_ref: torch.Tensor,
    h_base: torch.Tensor,
    *,
    cfg: LossConfig | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the scale-invariant orthogonal-plane Head B composite loss.

    Projects `dh_ref` orthogonal to `h_base` (`dh_perp`) so direction loss matches
    `apply_hidden_hook`'s 2D orthogonal plane rotation, and normalizes magnitude
    and variance losses by `h_norm_ref`.

    Args:
        mood_vec: Predicted mood delta tensor `[B, d_model]`.
        dh_ref: Reference hidden-state delta tensor `[B, d_model]`.
        h_base: Neutral baseline hidden-state tensor `[B, d_model]`.
        cfg: Optional `LossConfig` controlling weights and normalization.

    Returns:
        Tuple of ``(scalar_loss_tensor, metric_breakdown_dict)``.
    """
    loss_cfg = cfg if cfg is not None else LossConfig()
    w_dir, w_mag, w_var, w_orth = loss_cfg.weights
    h_norm_ref = (
        loss_cfg.h_norm_ref
        if loss_cfg.h_norm_ref is not None
        else float(torch.linalg.norm(h_base, dim=-1).median().item())
    )
    scale_ref = max(h_norm_ref, 1e-3)
    eff_cap = (0.85 * loss_cfg.norm_max) if loss_cfg.norm_max is not None else math.inf

    h_unit = h_base / (torch.linalg.norm(h_base, dim=-1, keepdim=True) + 1e-8)
    dh_perp = dh_ref - (dh_ref * h_unit).sum(dim=-1, keepdim=True) * h_unit

    ref_norm = torch.linalg.norm(dh_perp, dim=-1)
    mood_norm = torch.linalg.norm(mood_vec, dim=-1)

    active_mask = ref_norm > 1e-5 * scale_ref
    if torch.any(active_mask):
        cos = F.cosine_similarity(
            mood_vec[active_mask],
            dh_perp[active_mask],
            dim=-1,
            eps=1e-8,
        )
        l_dir = (1.0 - cos).mean()
    else:
        l_dir = torch.zeros((), dtype=mood_vec.dtype, device=mood_vec.device)

    ref_mag_cap = torch.clamp(ref_norm, max=eff_cap)
    l_mag = F.mse_loss(mood_norm / scale_ref, ref_mag_cap / scale_ref)

    var_base = torch.var(h_base, dim=-1, unbiased=False) / (scale_ref * scale_ref)
    var_steered = torch.var(h_base + mood_vec, dim=-1, unbiased=False) / (
        scale_ref * scale_ref
    )
    l_var = F.mse_loss(var_steered, var_base)

    u_spk = loss_cfg.u_spk
    if w_orth > 0.0 and u_spk is not None and u_spk.numel() > 0:
        proj = mood_vec @ u_spk
        l_orth = (proj * proj).mean()
    else:
        l_orth = torch.zeros((), dtype=mood_vec.dtype, device=mood_vec.device)

    total = w_dir * l_dir + w_mag * l_mag + w_var * l_var + w_orth * l_orth
    metrics = {
        "total": float(total.item()),
        "dir": float(l_dir.item()),
        "mag": float(l_mag.item()),
        "var": float(l_var.item()),
        "orth": float(l_orth.item()),
    }
    return total, metrics


def export_head_b_safetensors(
    model: HeadBMLP,
    profile: ModelProfile,
    *,
    hook_layer: int,
    out_path: Path,
) -> float:
    """Export `HeadBMLP` weights to `.safetensors` and return zero-anchor error.

    Args:
        model: Trained `HeadBMLP` instance.
        profile: Target `ModelProfile`.
        hook_layer: Validated Flow LM hook layer index.
        out_path: Destination `.safetensors` file path.

    Returns:
        Maximum absolute error at the zero emotion slider input.

    Raises:
        RuntimeError: If zero-anchor error exceeds `ZERO_ANCHOR_TOL`.
    """
    profile.validate_hook_layer(hook_layer)
    model.eval()
    with torch.no_grad():
        zero_in = torch.zeros((1, IN_DIM), dtype=torch.float32)
        mood_zero = (
            model.raw_forward(zero_in).squeeze(0).cpu().numpy().astype(np.float32)
        )
        zero_out = model(zero_in).squeeze(0).cpu().numpy().astype(np.float32)
        zero_err = float(np.max(np.abs(zero_out)))

    if zero_err > ZERO_ANCHOR_TOL:
        msg = (
            f"Head B zero-anchor error {zero_err:.2e} "
            f"exceeded tolerance {ZERO_ANCHOR_TOL:.2e}"
        )
        raise RuntimeError(msg)

    tensors = {
        "head_b.in_proj.weight": model.in_proj.weight.detach()
        .cpu()
        .numpy()
        .astype(np.float32),
        "head_b.in_proj.bias": model.in_proj.bias.detach()
        .cpu()
        .numpy()
        .astype(np.float32),
        "head_b.norm.weight": model.norm.weight.detach()
        .cpu()
        .numpy()
        .astype(np.float32),
        "head_b.norm.bias": model.norm.bias.detach().cpu().numpy().astype(np.float32),
        "head_b.out_proj.weight": model.out_proj.weight.detach()
        .cpu()
        .numpy()
        .astype(np.float32),
        "head_b.out_proj.bias": model.out_proj.bias.detach()
        .cpu()
        .numpy()
        .astype(np.float32),
        "head_b.mood_zero": mood_zero,
        "head_b.hook_layer": np.array([hook_layer], dtype=np.int64),
        "head_b.mood_norm_max": np.array([model.norm_max], dtype=np.float32),
    }
    save_safetensors_numpy(
        tensors,
        out_path,
        metadata={
            "spec": "SPEC-TTS-HYBRID-001",
            "rev": "1.1.0",
            "model": profile.name,
            "hook_layer": str(hook_layer),
            "d_model": str(profile.d_model),
            "zero_anchor_max_err": f"{zero_err:.2e}",
        },
    )
    return zero_err


def _run_training_loop(
    model: HeadBMLP,
    train_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    val_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    train_cfg: TrainConfig,
    loss_cfg: LossConfig,
) -> tuple[dict[str, float], dict[str, float], float]:
    """Optimize `HeadBMLP` with AdamW and restore best validation checkpoint."""
    x_tr, dh_tr, hb_tr = train_tensors
    x_val, dh_val, hb_val = val_tensors
    eff_lr = train_cfg.lr * max(1.0, model.norm_max)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=eff_lr,
        weight_decay=train_cfg.weight_decay,
    )

    best_val = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    last_tr_metrics: dict[str, float] = {}
    best_val_metrics: dict[str, float] = {}

    for _ in range(train_cfg.epochs):
        model.train()
        opt.zero_grad()
        loss_tr, last_tr_metrics = head_b_composite_loss(
            model(x_tr),
            dh_tr,
            hb_tr,
            cfg=loss_cfg,
        )
        loss_tr.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        model.eval()
        with torch.no_grad():
            loss_val, val_m = head_b_composite_loss(
                model(x_val),
                dh_val,
                hb_val,
                cfg=loss_cfg,
            )
            val_scalar = float(loss_val.item())
            if val_scalar < best_val:
                best_val = val_scalar
                best_val_metrics = val_m
                best_state = {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                }

    if best_state is not None:
        model.load_state_dict(best_state)
    return last_tr_metrics, best_val_metrics, best_val


def train_head_b(
    sliders_255: np.ndarray,
    hidden_layer_states: np.ndarray,
    cfg: TrainConfig,
) -> tuple[HeadBMLP, dict[str, Any]]:
    """Train `HeadBMLP` on `[N, d_model]` real Flow LM hidden states.

    Args:
        sliders_255: Emotion slider matrix `[N, 11]` in `[0, 255]`.
        hidden_layer_states: Extracted hidden states `[N, d_model]` at `hook_layer`.
        cfg: Frozen `TrainConfig` specifying profile, hook layer, and hyperparameters.

    Returns:
        Tuple of ``(trained_model, training_summary_dict)``.

    Raises:
        ValueError: If array shapes are invalid or fewer than 6 clips are supplied.
    """
    cfg.profile.validate_hook_layer(cfg.hook_layer)
    if sliders_255.ndim != _SLIDERS_NDIM or sliders_255.shape[1] != IN_DIM:
        msg = f"Expected sliders shape [N, {IN_DIM}], got {sliders_255.shape}"
        raise ValueError(msg)
    if (
        hidden_layer_states.ndim != _SLIDERS_NDIM
        or hidden_layer_states.shape[1] != cfg.profile.d_model
    ):
        msg = (
            f"Expected hidden states shape [N, {cfg.profile.d_model}], "
            f"got {hidden_layer_states.shape}"
        )
        raise ValueError(msg)
    n_clips = sliders_255.shape[0]
    if n_clips < _MIN_TRAIN_CLIPS:
        msg = f"Need at least {_MIN_TRAIN_CLIPS} clips to train Head B, got {n_clips}"
        raise ValueError(msg)

    torch.manual_seed(cfg.seed)
    perm = np.random.default_rng(cfg.seed).permutation(n_clips)
    n_val = max(2, round(n_clips * 0.15))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    s_norm = (sliders_255.astype(np.float32) / 255.0).clip(0.0, 1.0)

    neutral_mask, baseline_mode = find_neutral_mask(sliders_255[tr_idx])
    if baseline_mode == "global_mean":
        print(
            "WARNING: No pure-neutral or neutral-cluster samples found in training "
            "split; using global training mean as Head B baseline.",
            file=sys.stderr,
        )
    h_neutral = (
        hidden_layer_states[tr_idx][neutral_mask]
        .mean(axis=0, dtype=np.float64)
        .astype(np.float32)
    )
    h_norm_ref = float(np.median(np.linalg.norm(hidden_layer_states[tr_idx], axis=-1)))
    rel_norm_max = float(
        np.clip(MOOD_NORM_REL_FRAC * h_norm_ref, MOOD_NORM_MAX, MOOD_NORM_CEIL)
    )

    dh_all = hidden_layer_states.astype(np.float32) - h_neutral[None, :]
    h_base_all = np.broadcast_to(h_neutral[None, :], hidden_layer_states.shape).copy()
    x_tr_np, dh_tr_np, hb_tr_np = build_aligned_training_pairs(
        sliders_255[tr_idx],
        dh_all[tr_idx],
        h_base_all[tr_idx],
    )
    train_tensors = (
        torch.from_numpy(x_tr_np),
        torch.from_numpy(dh_tr_np),
        torch.from_numpy(hb_tr_np),
    )
    val_tensors = (
        torch.from_numpy(s_norm[val_idx]),
        torch.from_numpy(dh_all[val_idx]),
        torch.from_numpy(h_base_all[val_idx]),
    )
    loss_cfg = LossConfig(
        weights=(1.0, 0.5, 0.25, float(cfg.w_orth)),
        u_spk=torch.from_numpy(cfg.u_spk.astype(np.float32))
        if cfg.u_spk is not None
        else None,
        h_norm_ref=h_norm_ref,
        norm_max=rel_norm_max,
    )
    model = HeadBMLP(
        d_model=cfg.profile.d_model,
        hidden_dim=HEAD_B_HIDDEN,
        norm_max=rel_norm_max,
    )
    last_tr_metrics, best_val_metrics, best_val = _run_training_loop(
        model,
        train_tensors,
        val_tensors,
        train_cfg=cfg,
        loss_cfg=loss_cfg,
    )
    summary: dict[str, Any] = {
        "n_total": float(n_clips),
        "n_train": float(len(tr_idx)),
        "n_train_aug": float(len(x_tr_np)),
        "n_val": float(len(val_idx)),
        "n_neutral": float(int(neutral_mask.sum())),
        "baseline_mode": baseline_mode,
        "h_norm_ref": h_norm_ref,
        "norm_max": rel_norm_max,
        "train_loss": last_tr_metrics.get("total", 0.0),
        "val_loss": best_val_metrics.get("total", best_val),
        "val_dir_loss": best_val_metrics.get("dir", 0.0),
        "val_mag_loss": best_val_metrics.get("mag", 0.0),
    }
    return model, summary


def _require(*, condition: bool, message: str) -> None:
    """Raise RuntimeError if `condition` is False during self-test verification."""
    if not condition:
        raise RuntimeError(message)


def _verify_layer_bounds(
    profile: ModelProfile,
    bad_layers: tuple[int, ...],
    good_layers: tuple[int, ...],
) -> None:
    """Verify safe hook-layer band enforcement for `profile`."""
    for layer in bad_layers:
        try:
            profile.validate_hook_layer(layer)
        except ValueError:
            continue
        msg = f"{profile.name} should reject hook layer {layer}"
        raise RuntimeError(msg)
    for layer in good_layers:
        profile.validate_hook_layer(layer)


def _verify_monotonic_norms(
    model: HeadBMLP,
    profile: ModelProfile,
    metrics: dict[str, Any],
) -> tuple[float, float, float]:
    """Verify zero-anchor, norm ceiling, monotonic scaling, and orth penalty."""
    with torch.no_grad():
        zero_err = float(
            model(torch.zeros((1, IN_DIM), dtype=torch.float32)).abs().max().item()
        )
        _require(condition=zero_err <= ZERO_ANCHOR_TOL, message=f"zero_err={zero_err}")

        extreme = model(torch.ones((1, IN_DIM), dtype=torch.float32))
        extreme_norm = float(torch.linalg.norm(extreme, dim=-1).item())
        _require(
            condition=extreme_norm <= metrics["norm_max"] + 1e-5,
            message=f"extreme_norm={extreme_norm}",
        )

        norms: list[float] = []
        for level in (0.30, 0.75, 0.90):
            vec = torch.zeros((1, IN_DIM), dtype=torch.float32)
            vec[0, 1] = level
            norms.append(float(torch.linalg.norm(model(vec), dim=-1).item()))
        n30, n75, n90 = norms
        _require(
            condition=n30 < n75 < n90 < metrics["norm_max"],
            message=f"Non-monotonic norms: {n30:.3f}, {n75:.3f}, {n90:.3f}",
        )

        u_spk = torch.randn((profile.d_model, 4), dtype=torch.float32)
        u_spk = u_spk / torch.linalg.norm(u_spk, dim=0, keepdim=True)
        _, m_orth = head_b_composite_loss(
            extreme,
            torch.zeros_like(extreme),
            torch.full_like(extreme, 0.5),
            cfg=LossConfig(
                weights=(1.0, 0.5, 0.25, 0.2),
                u_spk=u_spk,
                h_norm_ref=metrics["h_norm_ref"],
                norm_max=metrics["norm_max"],
            ),
        )
        _require(
            condition=m_orth["orth"] >= 0.0,
            message=f"Negative orth loss: {m_orth['orth']}",
        )
    return n30, n75, n90


def run_self_test() -> None:
    """Run synthetic unit self-test verifying Head B training and safetensors I/O.

    Raises:
        RuntimeError: If any layer-bound, neutrality, monotonicity, or I/O check fails.
    """
    print("Running SPEC-TTS-HYBRID-001 Rev 1.1.0 self-test...")
    p100 = MODEL_PROFILES["100m"]
    p18 = MODEL_PROFILES["18m-base"]
    _verify_layer_bounds(p100, (0, 1, 5, 6, 7), (2, 3, 4))
    _verify_layer_bounds(p18, (0, 1, 2, 6, 7, 8), (3, 4, 5))

    rng = np.random.default_rng(123)
    n_clips = 44
    sliders = np.zeros((n_clips, IN_DIM), dtype=np.float32)
    tiers = (85.0, 170.0, 255.0)
    for i in range(n_clips):
        axis = i % IN_DIM
        sliders[i, axis] = tiers[(i // IN_DIM) % len(tiers)]
        if axis == 0:
            sliders[i, 4] = 4.0

    h_neutral = rng.normal(0.0, 0.85, size=(p18.d_model,)).astype(np.float32)
    basis = rng.normal(0.0, 0.35, size=(IN_DIM, p18.d_model)).astype(np.float32)
    hidden = h_neutral[None, :] + (sliders / 255.0) @ basis

    model, metrics = train_head_b(
        sliders,
        hidden,
        TrainConfig(
            profile=p18,
            hook_layer=p18.hook_layer_default,
            epochs=180,
            w_orth=W_ORTH_SINGLE_SPK,
        ),
    )
    _require(
        condition=metrics["baseline_mode"] == "neutral_cluster",
        message=f"Expected neutral_cluster, got {metrics['baseline_mode']}",
    )
    _require(
        condition=metrics["norm_max"] > _SELF_TEST_NORM_FLOOR,
        message=f"18m norm_max failed to scale with ||h||: {metrics['norm_max']}",
    )
    n30, n75, n90 = _verify_monotonic_norms(model, p18, metrics)

    with tempfile.TemporaryDirectory() as tmp:
        out_file = Path(tmp) / "test_hybrid_18m_base.safetensors"
        exported_zero_err = export_head_b_safetensors(
            model,
            p18,
            hook_layer=p18.hook_layer_default,
            out_path=out_file,
        )
        loaded = load_safetensors_numpy(out_file)
        _require(
            condition=loaded["head_b.out_proj.weight"].shape
            == (p18.d_model, HEAD_B_HIDDEN),
            message="Unexpected out_proj.weight shape",
        )
        _require(
            condition=loaded["head_b.mood_zero"].shape == (p18.d_model,),
            message="Unexpected mood_zero shape",
        )
        _require(
            condition=int(loaded["head_b.hook_layer"][0]) == p18.hook_layer_default,
            message="Hook layer mismatch in exported safetensors",
        )
        _require(
            condition=abs(
                float(loaded["head_b.mood_norm_max"][0]) - metrics["norm_max"]
            )
            < _SELF_TEST_NORM_TOL,
            message="mood_norm_max mismatch in exported safetensors",
        )

    print(
        f"PASS [self-test]: 100m(L=6, 2..=4) & 18m(L=8, 3..=5) verified | "
        f"base={metrics['baseline_mode']} | norm_max={metrics['norm_max']:.2f} | "
        f"mono=[{n30:.2f}<{n75:.2f}<{n90:.2f}] | "
        f"train_loss={metrics['train_loss']:.4f} val_loss={metrics['val_loss']:.4f} | "
        f"zero_err={exported_zero_err:.2e}"
    )


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for standalone Head B training."""
    parser = argparse.ArgumentParser(
        description="Train SPEC-TTS-HYBRID-001 Head B hidden-state steering MLP."
    )
    parser.add_argument("--profile", default="sourcherry", help="Voice profile name")
    parser.add_argument(
        "--model",
        default="100m",
        choices=list(MODEL_PROFILES.keys()),
        help="Pocket TTS model variant (default: 100m)",
    )
    parser.add_argument(
        "--hook-layer",
        type=int,
        default=None,
        help="Flow LM layer index (default: 3 for 100m, 4 for 18m)",
    )
    parser.add_argument("--epochs", type=int, default=400, help="Training epochs")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate")
    parser.add_argument(
        "--w-orth",
        type=float,
        default=W_ORTH_SINGLE_SPK,
        help="Speaker orthogonality weight (MUST remain 0.0 for single-speaker datasets)",
    )
    parser.add_argument("--hidden-file", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic unit self-test and exit",
    )
    return parser


def main() -> int:
    """Run the standalone Head B trainer CLI.

    Returns:
        Process exit code (`0` on success, `1` if the hidden-state file is missing).
    """
    args = _build_parser().parse_args()
    if args.self_test:
        run_self_test()
        return 0

    profile = MODEL_PROFILES[args.model]
    hook_layer = (
        profile.hook_layer_default if args.hook_layer is None else args.hook_layer
    )
    profile.validate_hook_layer(hook_layer)

    slug = args.profile.strip().lower()
    default_tensors = Path("profiles") / slug / "tensors"
    hidden_path = (
        args.hidden_file
        if args.hidden_file is not None
        else default_tensors / f"{slug}_hidden_{profile.model_slug}.safetensors"
    )
    out_path = (
        args.out
        if args.out is not None
        else default_tensors / f"{slug}_hybrid_{profile.model_slug}.safetensors"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not hidden_path.is_file():
        print(
            f"ERROR: Hidden-state dataset '{hidden_path}' not found.\n"
            f"Run `emotion-mlp-lab.exe extract-hidden --profile {slug} "
            f"--tts-model {profile.name}` first.",
            file=sys.stderr,
        )
        return 1

    tensors = load_safetensors_numpy(hidden_path)
    sliders = tensors["emotion_vec_255"]
    hidden_all = tensors["hidden_states"]
    if (
        hidden_all.ndim != _HIDDEN_ALL_NDIM
        or hidden_all.shape[1] != profile.num_layers
        or hidden_all.shape[2] != profile.d_model
    ):
        msg = (
            f"hidden_states shape {hidden_all.shape} != expected "
            f"[N, {profile.num_layers}, {profile.d_model}]"
        )
        raise ValueError(msg)

    print(
        f"Training SPEC-TTS-HYBRID-001 Head B ({slug} / {profile.name}) | "
        f"N={sliders.shape[0]} clips | layer={hook_layer} "
        f"(band {profile.hook_layer_min}..={profile.hook_layer_max}) | "
        f"d_model={profile.d_model} | w_orth={args.w_orth:.2f}"
    )
    model, metrics = train_head_b(
        sliders,
        hidden_all[:, hook_layer, :],
        TrainConfig(
            profile=profile,
            hook_layer=hook_layer,
            epochs=args.epochs,
            lr=args.lr,
            w_orth=args.w_orth,
        ),
    )
    zero_err = export_head_b_safetensors(
        model, profile, hook_layer=hook_layer, out_path=out_path
    )
    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"PASS: Wrote {out_path} ({size_kb:.1f} KB) | base={metrics['baseline_mode']} "
        f"(n_neut={int(metrics['n_neutral'])}) | norm_max={metrics['norm_max']:.2f} "
        f"(||h||_med={metrics['h_norm_ref']:.2f}) | "
        f"train={int(metrics['n_train'])} aug={int(metrics['n_train_aug'])} "
        f"val={int(metrics['n_val'])} | train_loss={metrics['train_loss']:.4f} "
        f"val_loss={metrics['val_loss']:.4f} | zero_anchor_max_err={zero_err:.2e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
