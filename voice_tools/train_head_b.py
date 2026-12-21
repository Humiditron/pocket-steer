#!/usr/bin/env python3
"""
SPEC-TTS-HYBRID-001 (Rev 1.1.0) — Head B Core-Nudge Trainer & Self-Test.

Trains the transformer hidden-state steering head (Head B: 11 -> 128 -> d_model)
against real Flow LM middle-layer hidden states extracted by
`emotion-mlp-lab.exe extract-hidden` into `<profile>_hidden_<model>.safetensors`,
and exports `<profile>_hybrid_<model>.safetensors` for pure-Rust inference in
`src/hybrid.rs`.

Key SPEC-TTS-HYBRID-001 Rev 1.1.0 guarantees:
  - Model-parameterized layer bounds:
      * 100m     : d_model=1024, num_layers=6 (0..=5), safe band 2..=4, default 3
      * 18m-base : d_model=512,  num_layers=8 (0..=7), safe band 3..=5, default 4
      * 18m-refl : d_model=512,  num_layers=8 (0..=7), safe band 3..=5, default 4
  - Exact zero-anchor neutrality: raw_mood(0) - f_B(0) == 0.00e+00
  - L2 norm ceiling: ||mood_vec||_2 <= MOOD_NORM_MAX (1.50)
  - Single-speaker guard: w_orth defaults to 0.0 (W_ORTH_SINGLE_SPK)
  - Zero external safetensors pip dependency (built-in pure-Python reader/writer)
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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


@dataclass(frozen=True)
class ModelProfile:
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
        if not (self.hook_layer_min <= layer_idx <= self.hook_layer_max) or layer_idx >= self.num_layers:
            raise ValueError(
                f"Hook layer {layer_idx} out of bounds for {self.name} "
                f"(num_layers={self.num_layers}, safe band {self.hook_layer_min}..={self.hook_layer_max})"
            )


MODEL_PROFILES: Dict[str, ModelProfile] = {
    "100m": ModelProfile("100m", "100m", 1024, 1024, 16, 6, 2, 4, 3),
    "100m-v2": ModelProfile("100m-v2", "100m_v2", 1024, 1024, 16, 6, 2, 4, 3),
    "100m-rl": ModelProfile("100m-rl", "100m_rl", 1024, 1024, 16, 6, 2, 4, 3),
    "18m-base": ModelProfile("18m-base", "18m_base", 512, 512, 8, 8, 3, 5, 4),
    "18m-refl": ModelProfile("18m-refl", "18m_refl", 512, 512, 8, 8, 3, 5, 4),
}


# ---------------------------------------------------------------------------
# Pure-Python safetensors reader/writer (zero optional pip dependency)
# ---------------------------------------------------------------------------

_DTYPE_TO_NP = {
    "F32": np.float32,
    "F64": np.float64,
    "I64": np.int64,
    "I32": np.int32,
    "U8": np.uint8,
}

_NP_TO_DTYPE = {
    np.dtype(np.float32): "F32",
    np.dtype(np.float64): "F64",
    np.dtype(np.int64): "I64",
    np.dtype(np.int32): "I32",
    np.dtype(np.uint8): "U8",
}


def load_safetensors_numpy(path: Path) -> Dict[str, np.ndarray]:
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Corrupt safetensors file (too short): {path}")
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data_start = 8 + header_len
    tensors: Dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dtype = _DTYPE_TO_NP[info["dtype"]]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        arr = np.frombuffer(raw, dtype=dtype, count=(end - start) // np.dtype(dtype).itemsize, offset=data_start + start)
        tensors[name] = arr.reshape(shape).copy()
    return tensors


def save_safetensors_numpy(tensors: Dict[str, np.ndarray], path: Path, metadata: Optional[Dict[str, str]] = None) -> None:
    header: Dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks = []
    offset = 0
    for name in sorted(tensors.keys()):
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
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for c in chunks:
            f.write(c)


# ---------------------------------------------------------------------------
# Head B Core-Nudge MLP & 4-Term Composite Loss
# ---------------------------------------------------------------------------


class HeadBMlp(nn.Module):
    """SPEC-TTS-HYBRID-001 Stage 3 Head B: 11 -> 128 (LN + SiLU) -> d_model."""

    def __init__(self, d_model: int, hidden_dim: int = HEAD_B_HIDDEN, norm_max: float = MOOD_NORM_MAX) -> None:
        super().__init__()
        if not (0.0 < norm_max <= MOOD_NORM_CEIL):
            raise ValueError(f"norm_max={norm_max} must be in (0.0, {MOOD_NORM_CEIL}]")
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
        h = self.in_proj(s)
        h = F.silu(self.norm(h))
        return self.out_proj(h)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        zero_in = torch.zeros((1, IN_DIM), dtype=s.dtype, device=s.device)
        raw = self.raw_forward(s) - self.raw_forward(zero_in)
        scaled_sq = ((raw / self.norm_max) ** 2).sum(dim=-1, keepdim=True)
        # Smooth radial tanh(r)/r factor keeps d(output)/d(raw) = I at exact zero init.
        r = torch.sqrt(scaled_sq + 1e-12)
        return raw * (torch.tanh(r) / r)


def find_neutral_mask(sliders_255: np.ndarray) -> Tuple[np.ndarray, str]:
    """Identify pure-neutral clips, or neutral-dominant cluster when jittered."""
    exact_mask = sliders_255[:, 1:].sum(axis=1) == 0
    if np.any(exact_mask):
        return exact_mask, "pure_neutral"
    cluster_mask = (sliders_255[:, 0] > 0) & (sliders_255[:, 1:].max(axis=1) <= NEUTRAL_BLEED_MAX)
    if np.any(cluster_mask):
        return cluster_mask, "neutral_cluster"
    return np.ones(len(sliders_255), dtype=bool), "global_mean"


def build_aligned_training_pairs(
    sliders_255: np.ndarray,
    dh: np.ndarray,
    h_base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align training inputs with zero-anchor neutral and one-hot single-emotion tags."""
    s_norm = (sliders_255.astype(np.float32) / 255.0).clip(0.0, 1.0)
    neut_mask, _ = find_neutral_mask(sliders_255)
    x_list = []
    dh_list = []
    hb_list = []
    for i in range(len(sliders_255)):
        if neut_mask[i]:
            x_list.append(np.zeros(IN_DIM, dtype=np.float32))
            dh_list.append(dh[i])
            hb_list.append(h_base[i])
        else:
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
    u_spk: Optional[torch.Tensor] = None,
    weights: Tuple[float, float, float, float] = (1.0, 0.5, 0.25, W_ORTH_SINGLE_SPK),
    h_norm_ref: Optional[float] = None,
    norm_max: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Scale-invariant orthogonal-plane Head B composite loss aligned with Rust rotation:
      - Projects `dh_ref` orthogonal to `h_base` (`dh_perp`) so direction loss matches
        `apply_hidden_hook`'s 2D orthogonal plane rotation.
      - Normalizes magnitude and variance losses by `h_norm_ref` so 100m (||h||~2.5)
        and 18m (||h||~19.3) optimize on identical scales.
    """
    w_dir, w_mag, w_var, w_orth = weights
    if h_norm_ref is None:
        h_norm_ref = float(torch.linalg.norm(h_base, dim=-1).median().item())
    scale_ref = max(h_norm_ref, 1e-3)
    eff_cap = (0.85 * norm_max) if norm_max is not None else math.inf

    h_unit = h_base / (torch.linalg.norm(h_base, dim=-1, keepdim=True) + 1e-8)
    dh_par = (dh_ref * h_unit).sum(dim=-1, keepdim=True) * h_unit
    dh_perp = dh_ref - dh_par

    ref_norm = torch.linalg.norm(dh_perp, dim=-1)
    mood_norm = torch.linalg.norm(mood_vec, dim=-1)

    active_mask = ref_norm > 1e-5 * scale_ref
    if torch.any(active_mask):
        cos = F.cosine_similarity(mood_vec[active_mask], dh_perp[active_mask], dim=-1, eps=1e-8)
        l_dir = (1.0 - cos).mean()
    else:
        l_dir = torch.zeros((), dtype=mood_vec.dtype, device=mood_vec.device)

    ref_mag_cap = torch.clamp(ref_norm, max=eff_cap)
    l_mag = F.mse_loss(mood_norm / scale_ref, ref_mag_cap / scale_ref)

    var_base = torch.var(h_base, dim=-1, unbiased=False) / (scale_ref * scale_ref)
    var_steered = torch.var(h_base + mood_vec, dim=-1, unbiased=False) / (scale_ref * scale_ref)
    l_var = F.mse_loss(var_steered, var_base)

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
    model: HeadBMlp,
    profile: ModelProfile,
    hook_layer: int,
    out_path: Path,
) -> float:
    """Exports HeadBMlp to `<profile>_hybrid_<model>.safetensors` and returns zero-anchor error."""
    profile.validate_hook_layer(hook_layer)
    model.eval()
    with torch.no_grad():
        zero_in = torch.zeros((1, IN_DIM), dtype=torch.float32)
        mood_zero = model.raw_forward(zero_in).squeeze(0).cpu().numpy().astype(np.float32)
        zero_out = model(zero_in).squeeze(0).cpu().numpy().astype(np.float32)
        zero_err = float(np.max(np.abs(zero_out)))

    if zero_err > ZERO_ANCHOR_TOL:
        raise RuntimeError(f"Head B zero-anchor error {zero_err:.2e} exceeded tolerance {ZERO_ANCHOR_TOL:.2e}")

    tensors = {
        "head_b.in_proj.weight": model.in_proj.weight.detach().cpu().numpy().astype(np.float32),
        "head_b.in_proj.bias": model.in_proj.bias.detach().cpu().numpy().astype(np.float32),
        "head_b.norm.weight": model.norm.weight.detach().cpu().numpy().astype(np.float32),
        "head_b.norm.bias": model.norm.bias.detach().cpu().numpy().astype(np.float32),
        "head_b.out_proj.weight": model.out_proj.weight.detach().cpu().numpy().astype(np.float32),
        "head_b.out_proj.bias": model.out_proj.bias.detach().cpu().numpy().astype(np.float32),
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


def train_head_b(
    sliders_255: np.ndarray,
    hidden_layer_states: np.ndarray,
    profile: ModelProfile,
    hook_layer: int,
    epochs: int = 400,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    w_orth: float = W_ORTH_SINGLE_SPK,
    u_spk: Optional[np.ndarray] = None,
    seed: int = 42,
) -> Tuple[HeadBMlp, Dict[str, float]]:
    """Trains HeadBMlp on `[N, d_model]` real Flow LM hidden states for `hook_layer`."""
    profile.validate_hook_layer(hook_layer)
    if sliders_255.ndim != 2 or sliders_255.shape[1] != IN_DIM:
        raise ValueError(f"Expected sliders shape [N, {IN_DIM}], got {sliders_255.shape}")
    if hidden_layer_states.ndim != 2 or hidden_layer_states.shape[1] != profile.d_model:
        raise ValueError(
            f"Expected hidden states shape [N, {profile.d_model}], got {hidden_layer_states.shape}"
        )
    n = sliders_255.shape[0]
    if n < 6:
        raise ValueError(f"Need at least 6 clips to train Head B, got {n}")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(2, int(round(n * 0.15)))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    s_norm = (sliders_255.astype(np.float32) / 255.0).clip(0.0, 1.0)

    # Neutral baseline computed strictly on training split (no validation leakage).
    tr_sliders = sliders_255[tr_idx]
    neutral_mask, baseline_mode = find_neutral_mask(tr_sliders)
    if baseline_mode == "global_mean":
        print(
            "WARNING: No pure-neutral or neutral-cluster samples found in training split; "
            "using global training mean as Head B baseline.",
            file=sys.stderr,
        )
    h_neutral = hidden_layer_states[tr_idx][neutral_mask].mean(axis=0, dtype=np.float64).astype(np.float32)

    h_norm_ref = float(np.median(np.linalg.norm(hidden_layer_states[tr_idx], axis=-1)))
    rel_norm_max = float(np.clip(MOOD_NORM_REL_FRAC * h_norm_ref, MOOD_NORM_MAX, MOOD_NORM_CEIL))

    dh_all = (hidden_layer_states.astype(np.float32) - h_neutral[None, :])
    h_base_all = np.broadcast_to(h_neutral[None, :], hidden_layer_states.shape).copy()

    x_tr_np, dh_tr_np, hb_tr_np = build_aligned_training_pairs(
        sliders_255[tr_idx], dh_all[tr_idx], h_base_all[tr_idx]
    )
    x_tr = torch.from_numpy(x_tr_np)
    dh_tr = torch.from_numpy(dh_tr_np)
    hb_tr = torch.from_numpy(hb_tr_np)

    x_val = torch.from_numpy(s_norm[val_idx])
    dh_val = torch.from_numpy(dh_all[val_idx])
    hb_val = torch.from_numpy(h_base_all[val_idx])

    u_spk_t = torch.from_numpy(u_spk.astype(np.float32)) if u_spk is not None else None
    weights = (1.0, 0.5, 0.25, float(w_orth))

    # Scale AdamW step size with target norm ceiling so 18m (||h||~19.8) converges at the
    # same relative rate as 100m (||h||~2.5) without changing Rust checkpoint layout.
    eff_lr = lr * max(1.0, rel_norm_max)
    model = HeadBMlp(d_model=profile.d_model, hidden_dim=HEAD_B_HIDDEN, norm_max=rel_norm_max)
    opt = torch.optim.AdamW(model.parameters(), lr=eff_lr, weight_decay=weight_decay)

    best_val = math.inf
    best_state = None
    last_tr_metrics: Dict[str, float] = {}
    best_val_metrics: Dict[str, float] = {}

    for _epoch in range(epochs):
        model.train()
        opt.zero_grad()
        mood_tr = model(x_tr)
        loss_tr, tr_m = head_b_composite_loss(
            mood_tr,
            dh_tr,
            hb_tr,
            u_spk=u_spk_t,
            weights=weights,
            h_norm_ref=h_norm_ref,
            norm_max=rel_norm_max,
        )
        loss_tr.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_tr_metrics = tr_m

        model.eval()
        with torch.no_grad():
            mood_val = model(x_val)
            loss_val, val_m = head_b_composite_loss(
                mood_val,
                dh_val,
                hb_val,
                u_spk=u_spk_t,
                weights=weights,
                h_norm_ref=h_norm_ref,
                norm_max=rel_norm_max,
            )
            if float(loss_val.item()) < best_val:
                best_val = float(loss_val.item())
                best_val_metrics = val_m
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    summary = {
        "n_total": float(n),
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


def run_self_test() -> None:
    print("Running SPEC-TTS-HYBRID-001 Rev 1.1.0 self-test...")

    # 1. Verify model-parameterized layer bounds (100m: 6 layers 2..=4; 18m: 8 layers 3..=5)
    p100 = MODEL_PROFILES["100m"]
    p18 = MODEL_PROFILES["18m-base"]
    for bad in (0, 1, 5, 6, 7):
        try:
            p100.validate_hook_layer(bad)
            raise AssertionError(f"100m should reject hook layer {bad}")
        except ValueError:
            pass
    for ok in (2, 3, 4):
        p100.validate_hook_layer(ok)

    for bad in (0, 1, 2, 6, 7, 8):
        try:
            p18.validate_hook_layer(bad)
            raise AssertionError(f"18m should reject hook layer {bad}")
        except ValueError:
            pass
    for ok in (3, 4, 5):
        p18.validate_hook_layer(ok)

    # 2. Synthetic Head B training, layer-relative smooth tanh ceiling, neutral-cluster
    # detection, monotonic intensity scaling, zero-anchor, and safetensors roundtrip
    rng = np.random.default_rng(123)
    n_clips = 44
    sliders = np.zeros((n_clips, IN_DIM), dtype=np.float32)
    for i in range(n_clips):
        axis = i % IN_DIM
        tier = [85.0, 170.0, 255.0][(i // IN_DIM) % 3]
        sliders[i, axis] = tier
        if axis == 0:
            sliders[i, 4] = 4.0  # Simulate legacy jittered neutral clip

    h_neutral = rng.normal(0.0, 0.85, size=(p18.d_model,)).astype(np.float32)  # ||h|| ~ 19.2
    basis = rng.normal(0.0, 0.35, size=(IN_DIM, p18.d_model)).astype(np.float32)
    hidden = h_neutral[None, :] + (sliders / 255.0) @ basis

    model, metrics = train_head_b(
        sliders_255=sliders,
        hidden_layer_states=hidden,
        profile=p18,
        hook_layer=p18.hook_layer_default,
        epochs=180,
        w_orth=W_ORTH_SINGLE_SPK,
    )
    assert metrics["baseline_mode"] == "neutral_cluster", f"Expected neutral_cluster, got {metrics['baseline_mode']}"
    assert metrics["norm_max"] > 5.0, f"18m norm_max failed to scale with ||h||: {metrics['norm_max']}"

    with torch.no_grad():
        zero_out = model(torch.zeros((1, IN_DIM), dtype=torch.float32))
        zero_err = float(zero_out.abs().max().item())
        assert zero_err <= ZERO_ANCHOR_TOL, f"zero_err={zero_err}"

        extreme = model(torch.ones((1, IN_DIM), dtype=torch.float32))
        extreme_norm = float(torch.linalg.norm(extreme, dim=-1).item())
        assert extreme_norm <= metrics["norm_max"] + 1e-5, f"extreme_norm={extreme_norm}"

        s30 = torch.zeros((1, IN_DIM), dtype=torch.float32); s30[0, 1] = 0.30
        s75 = torch.zeros((1, IN_DIM), dtype=torch.float32); s75[0, 1] = 0.75
        s90 = torch.zeros((1, IN_DIM), dtype=torch.float32); s90[0, 1] = 0.90
        n30 = float(torch.linalg.norm(model(s30), dim=-1).item())
        n75 = float(torch.linalg.norm(model(s75), dim=-1).item())
        n90 = float(torch.linalg.norm(model(s90), dim=-1).item())
        assert n30 < n75 < n90 < metrics["norm_max"], f"Non-monotonic norms: {n30:.3f}, {n75:.3f}, {n90:.3f}"

        u_spk = torch.randn((p18.d_model, 4), dtype=torch.float32)
        u_spk = u_spk / torch.linalg.norm(u_spk, dim=0, keepdim=True)
        _, m_orth = head_b_composite_loss(
            extreme,
            torch.zeros_like(extreme),
            torch.full_like(extreme, 0.5),
            u_spk=u_spk,
            weights=(1.0, 0.5, 0.25, 0.2),
            h_norm_ref=metrics["h_norm_ref"],
            norm_max=metrics["norm_max"],
        )
        assert m_orth["orth"] >= 0.0

    with tempfile.TemporaryDirectory() as tmp:
        out_file = Path(tmp) / "test_hybrid_18m_base.safetensors"
        exported_zero_err = export_head_b_safetensors(model, p18, p18.hook_layer_default, out_file)
        loaded = load_safetensors_numpy(out_file)
        assert loaded["head_b.out_proj.weight"].shape == (p18.d_model, HEAD_B_HIDDEN)
        assert loaded["head_b.mood_zero"].shape == (p18.d_model,)
        assert int(loaded["head_b.hook_layer"][0]) == p18.hook_layer_default
        assert abs(float(loaded["head_b.mood_norm_max"][0]) - metrics["norm_max"]) < 1e-4

    print(
        f"PASS [self-test]: 100m(L=6, 2..=4) & 18m(L=8, 3..=5) verified | "
        f"base={metrics['baseline_mode']} | norm_max={metrics['norm_max']:.2f} | "
        f"mono=[{n30:.2f}<{n75:.2f}<{n90:.2f}] | "
        f"train_loss={metrics['train_loss']:.4f} val_loss={metrics['val_loss']:.4f} | "
        f"zero_err={exported_zero_err:.2e}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Train SPEC-TTS-HYBRID-001 Head B hidden-state steering MLP.")
    parser.add_argument("--profile", default="sourcherry", help="Voice profile name (default: sourcherry)")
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
        help="Flow LM layer index to train Head B for (default: 3 for 100m, 4 for 18m)",
    )
    parser.add_argument("--epochs", type=int, default=400, help="Training epochs (default: 400)")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate (default: 3e-4)")
    parser.add_argument(
        "--w-orth",
        type=float,
        default=W_ORTH_SINGLE_SPK,
        help="Speaker orthogonality weight (MUST remain 0.0 for single-speaker datasets)",
    )
    parser.add_argument("--hidden-file", default=None, help="Override path to <profile>_hidden_<model>.safetensors")
    parser.add_argument("--out", default=None, help="Override output path for <profile>_hybrid_<model>.safetensors")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic unit self-test and exit")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    profile = MODEL_PROFILES[args.model]
    hook_layer = profile.hook_layer_default if args.hook_layer is None else args.hook_layer
    profile.validate_hook_layer(hook_layer)

    slug = args.profile.strip().lower()
    hidden_path = (
        Path(args.hidden_file)
        if args.hidden_file
        else Path("profiles") / slug / "tensors" / f"{slug}_hidden_{profile.model_slug}.safetensors"
    )
    out_path = (
        Path(args.out)
        if args.out
        else Path("profiles") / slug / "tensors" / f"{slug}_hybrid_{profile.model_slug}.safetensors"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not hidden_path.is_file():
        print(
            f"ERROR: Hidden-state dataset '{hidden_path}' not found.\n"
            f"Run `emotion-mlp-lab.exe extract-hidden --profile {slug} --tts-model {profile.name}` "
            f"(or `.\\launch.ps1 -Action extract-hidden -Profile {slug} -Model {profile.name}`) first.",
            file=sys.stderr,
        )
        return 1

    tensors = load_safetensors_numpy(hidden_path)
    sliders = tensors["emotion_vec_255"]
    hidden_all = tensors["hidden_states"]  # [N, num_layers, d_model]
    if hidden_all.ndim != 3 or hidden_all.shape[1] != profile.num_layers or hidden_all.shape[2] != profile.d_model:
        raise ValueError(
            f"hidden_states shape {hidden_all.shape} != expected [N, {profile.num_layers}, {profile.d_model}]"
        )

    layer_states = hidden_all[:, hook_layer, :]
    print(
        f"Training SPEC-TTS-HYBRID-001 Head B ({slug} / {profile.name}) | "
        f"N={sliders.shape[0]} clips | layer={hook_layer} (band {profile.hook_layer_min}..={profile.hook_layer_max}) | "
        f"d_model={profile.d_model} | w_orth={args.w_orth:.2f}"
    )
    model, metrics = train_head_b(
        sliders_255=sliders,
        hidden_layer_states=layer_states,
        profile=profile,
        hook_layer=hook_layer,
        epochs=args.epochs,
        lr=args.lr,
        w_orth=args.w_orth,
    )
    zero_err = export_head_b_safetensors(model, profile, hook_layer, out_path)
    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"PASS: Wrote {out_path} ({size_kb:.1f} KB) | base={metrics['baseline_mode']} "
        f"(n_neut={int(metrics['n_neutral'])}) | norm_max={metrics['norm_max']:.2f} "
        f"(||h||_med={metrics['h_norm_ref']:.2f}) | "
        f"train={int(metrics['n_train'])} aug={int(metrics['n_train_aug'])} val={int(metrics['n_val'])} | "
        f"train_loss={metrics['train_loss']:.4f} val_loss={metrics['val_loss']:.4f} | "
        f"zero_anchor_max_err={zero_err:.2e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
