"""Standalone Split-ECAPA (mfa_m + fc192) + UTMOS 2-DOF Bures anchor optimizer prototype.

Reads a built voice pack (`dist/<name>/voice/`), sweeps a low-DOF geometric transform
`(mu_mix, cov_mix)` on each expressive emotion's Mimi anchor frames inside
`anchor.safetensors` (pulling static frame mean toward `neutral` while scaling
centered prosody spread), evaluates all candidates in unified `dual-hybrid` mode
against a `nudge-only` reference pass, and writes an optimized pack to `--out`.

Zero changes to `voice_tools/`, `src/`, or `word-gremlin`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchaudio

from voice_tools.contracts import GOLDEN_HYBRID_ALPHA, GOLDEN_MASTER_PROFILE, GOLDEN_RNG, resolve_engine_binary
from voice_tools.metrics import LocalVoiceScorer, read_wav_mono_f32
from voice_tools.tune import EMOTION_TEXTS, NUDGE_REF_ALPHA, NUDGE_REF_TEMP, _make_tagged_text

MU_MIX_GRID: tuple[float, ...] = (0.00, 0.25, 0.50)
COV_MIX_GRID: tuple[float, ...] = (0.50, 0.75, 1.00)

EVAL_DUAL_TEMP: float = 0.45
EVAL_DUAL_ALPHA: float = 0.50
EVAL_DUAL_ALPHA_SCALE: float = round(EVAL_DUAL_ALPHA / GOLDEN_HYBRID_ALPHA, 4)

DTYPE_TO_NP: dict[str, Any] = {
    "F32": np.float32,
    "I64": np.int64,
    "U8": np.uint8,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_safetensors(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    """Read a safetensors file into (header_meta, tensor_dict) using pure stdlib + numpy."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Corrupt safetensors file (too short): {path}")
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data_start = 8 + header_len
    tensors: dict[str, np.ndarray] = {}
    meta: dict[str, dict[str, Any]] = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        dtype_str = info["dtype"]
        if dtype_str not in DTYPE_TO_NP:
            raise ValueError(f"Unsupported safetensors dtype '{dtype_str}' for tensor '{key}'")
        o0, o1 = info["data_offsets"]
        arr = np.frombuffer(raw[data_start + o0 : data_start + o1], dtype=DTYPE_TO_NP[dtype_str]).copy()
        tensors[key] = arr.reshape(info["shape"])
        meta[key] = {"dtype": dtype_str, "shape": list(info["shape"])}
    return meta, tensors


def write_safetensors(path: Path, meta: dict[str, dict[str, Any]], tensors: dict[str, np.ndarray]) -> None:
    """Write a safetensors file preserving exact tensor dtypes and shapes."""
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for key, info in meta.items():
        arr = np.ascontiguousarray(tensors[key], dtype=DTYPE_TO_NP[info["dtype"]])
        buf = arr.tobytes()
        header[key] = {
            "dtype": info["dtype"],
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(buf)],
        }
        chunks.append(buf)
        offset += len(buf)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for c in chunks:
            f.write(c)


def build_transformed_embeddings(
    base_embs: np.ndarray,
    frames: np.ndarray,
    anchor_meta: list[dict[str, Any]],
    axis_params: dict[str, tuple[float, float]],
) -> np.ndarray:
    """Apply per-axis (mu_mix, cov_mix) transform to expressive anchors, leaving neutral untouched."""
    # Compute neutral speaker reference mean across all neutral anchors
    neut_slices: list[np.ndarray] = []
    off = 0
    for idx, n_frames in enumerate(frames):
        nf = int(n_frames)
        axis = str(anchor_meta[idx]["bucket"]).split("_", 1)[0]
        if axis == "neutral":
            neut_slices.append(base_embs[off : off + nf])
        off += nf
    if not neut_slices:
        raise RuntimeError("No neutral anchors found in anchor.safetensors")
    mu_neut = np.concatenate(neut_slices, axis=0).mean(axis=0, keepdims=True).astype(np.float32)

    out = base_embs.copy()
    off = 0
    for idx, n_frames in enumerate(frames):
        nf = int(n_frames)
        axis = str(anchor_meta[idx]["bucket"]).split("_", 1)[0]
        if axis != "neutral" and axis in axis_params:
            mu_mix, cov_mix = axis_params[axis]
            sl = base_embs[off : off + nf]
            mu_e = sl.mean(axis=0, keepdims=True)
            centered = sl - mu_e
            new_mu = (1.0 - mu_mix) * mu_neut + mu_mix * mu_e
            out[off : off + nf] = (new_mu + cov_mix * centered).astype(np.float32)
        off += nf
    return out


class SplitEcapaScorer:
    """Wraps LocalVoiceScorer to extract both `mfa_m` (1536-D) and `fc192` + UTMOS in one pass."""

    def __init__(self) -> None:
        self._base = LocalVoiceScorer()
        self._clf = self._base._get_ecapa()
        self._utmos = self._base._get_utmos()
        self._mfa_tap: torch.Tensor | None = None

        def _hook(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
            self._mfa_tap = out.detach()

        self._clf.mods.embedding_model.mfa.register_forward_hook(_hook)

    def encode(self, wav_path: Path) -> dict[str, Any]:
        sr, x = read_wav_mono_f32(wav_path)
        t = torch.from_numpy(x).unsqueeze(0)
        if sr != 16000:
            t = torchaudio.functional.resample(t, sr, 16000)
        self._mfa_tap = None
        with torch.no_grad():
            fc = self._clf.encode_batch(t).squeeze()
            utmos = float(self._utmos(t, 16000).item())
        if self._mfa_tap is None:
            raise RuntimeError("ECAPA mfa forward hook did not fire")
        mfa_mean = self._mfa_tap.squeeze(0).mean(dim=-1)  # [1536]
        return {"mfa": mfa_mean, "fc": fc, "utmos": utmos}


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def run_speak_batch(
    engine_exe: Path,
    work_root: Path,
    skin_id: str,
    jobs: list[dict[str, Any]],
    jobs_path: Path,
) -> None:
    jobs_path.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")
    env = os.environ.copy()
    if "HF_HOME" not in env:
        default_hf = Path.home() / ".cache" / "huggingface"
        try:
            if default_hf.is_dir():
                env["HF_HOME"] = str(default_hf)
        except OSError:
            pass
    cmd = [
        str(engine_exe),
        "speak-batch",
        str(jobs_path),
        "--profile",
        skin_id,
        "--tts-model",
        "100m-v2",
        "--quant",
        "f32",
    ]
    proc = subprocess.run(cmd, cwd=str(work_root), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"speak-batch failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prototype 2-DOF Split-ECAPA Bures anchor optimizer.")
    parser.add_argument("--src", type=Path, default=Path(r"dist\gremlin_v2\voice"), help="Source voice/ directory")
    parser.add_argument("--out", type=Path, default=Path(r"dist\gremlin_v2_opt\voice"), help="Output voice/ directory")
    args = parser.parse_args()

    src_dir = args.src.resolve()
    out_dir = args.out.resolve()
    manifest_path = src_dir / "voice_manifest.json"
    anchor_path = src_dir / "anchor.safetensors"
    head_b_path = src_dir / "head_b.safetensors"
    lite_path = src_dir / "voice_18m_refl.safetensors"

    for req in (manifest_path, anchor_path, head_b_path):
        if not req.is_file():
            raise FileNotFoundError(f"Required input file missing: {req}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    skin_id = str(manifest["skin_id"])
    engine_exe = resolve_engine_binary()

    meta, tensors = read_safetensors(anchor_path)
    base_embs = tensors["anchor_embs_flat"]
    frames = tensors["anchor_frames"]
    anchor_meta = json.loads(tensors["anchor_meta_json"].tobytes().decode("utf-8"))

    expressive_axes = [(ax, txt) for ax, txt in EMOTION_TEXTS if ax != "neutral"]
    scorer = SplitEcapaScorer()

    t_start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"proto_anchor_{skin_id}_") as tmp_str:
        work_root = Path(tmp_str)
        tensor_dir = work_root / "profiles" / skin_id / "tensors"
        tensor_dir.mkdir(parents=True, exist_ok=True)
        staged_anchor = tensor_dir / f"{skin_id}_100m_v2.safetensors"
        staged_head_b = tensor_dir / f"{skin_id}_hybrid_100m_v2.safetensors"
        shutil.copy2(anchor_path, staged_anchor)
        shutil.copy2(head_b_path, staged_head_b)

        # Pass 0: Render 11 nudge-only reference clips
        ref_dir = work_root / "nudge_refs"
        ref_dir.mkdir(parents=True, exist_ok=True)
        nudge_jobs = []
        nudge_paths: dict[str, Path] = {}
        for axis, sentence in EMOTION_TEXTS:
            wp = ref_dir / f"{axis}.wav"
            nudge_paths[axis] = wp
            nudge_jobs.append(
                {
                    "out_wav": str(wp),
                    "tagged_text": _make_tagged_text(axis, sentence, 1.0),
                    "steer_mode": "bures",
                    "hybrid_mode": "nudge-only",
                    "hybrid_alpha": NUDGE_REF_ALPHA,
                    "master_profile": GOLDEN_MASTER_PROFILE,
                    "temp": NUDGE_REF_TEMP,
                    "rng": GOLDEN_RNG,
                }
            )
        print("Step 1/3: Rendering 11 nudge-only reference clips...")
        run_speak_batch(engine_exe, work_root, skin_id, nudge_jobs, ref_dir / "jobs.jsonl")
        nudge_feats = {axis: scorer.encode(wp) for axis, wp in nudge_paths.items()}

        # Pass 1: Sweep 9 (mu_mix, cov_mix) pairs across all 10 expressive axes (90 clips)
        print(f"Step 2/3: Sweeping {len(MU_MIX_GRID) * len(COV_MIX_GRID)} (mu_mix, cov_mix) pairs (90 clips)...")
        results: dict[str, list[dict[str, Any]]] = {ax: [] for ax, _ in expressive_axes}
        for mu_mix in MU_MIX_GRID:
            for cov_mix in COV_MIX_GRID:
                pair_tag = f"mu{int(round(mu_mix * 100)):03d}_cov{int(round(cov_mix * 100)):03d}"
                pair_dir = work_root / pair_tag
                pair_dir.mkdir(parents=True, exist_ok=True)
                axis_map = {ax: (mu_mix, cov_mix) for ax, _ in expressive_axes}
                mod_tensors = dict(tensors)
                mod_tensors["anchor_embs_flat"] = build_transformed_embeddings(
                    base_embs, frames, anchor_meta, axis_map
                )
                write_safetensors(staged_anchor, meta, mod_tensors)

                jobs = []
                paths: list[tuple[str, Path]] = []
                for axis, sentence in expressive_axes:
                    wp = pair_dir / f"{axis}.wav"
                    paths.append((axis, wp))
                    jobs.append(
                        {
                            "out_wav": str(wp),
                            "tagged_text": _make_tagged_text(axis, sentence, 1.0),
                            "steer_mode": "bures",
                            "hybrid_mode": "dual-hybrid",
                            "hybrid_alpha": EVAL_DUAL_ALPHA,
                            "master_profile": GOLDEN_MASTER_PROFILE,
                            "temp": EVAL_DUAL_TEMP,
                            "rng": GOLDEN_RNG,
                        }
                    )
                run_speak_batch(engine_exe, work_root, skin_id, jobs, pair_dir / "jobs.jsonl")
                for axis, wp in paths:
                    f = scorer.encode(wp)
                    nf = nudge_feats[axis]
                    mfa_sim = cos_sim(f["mfa"], nf["mfa"])
                    fc_sim = cos_sim(f["fc"], nf["fc"])
                    utmos = f["utmos"]
                    utmos_floor = nf["utmos"] - 0.15
                    drop_pen = max(0.0, utmos_floor - utmos) * 1500.0
                    score = 2500.0 * mfa_sim + 1000.0 * fc_sim + 1000.0 * utmos - drop_pen + 50.0 * cov_mix
                    results[axis].append(
                        {
                            "mu_mix": mu_mix,
                            "cov_mix": cov_mix,
                            "mfa_vs_nudge": mfa_sim,
                            "fc_vs_nudge": fc_sim,
                            "utmos": utmos,
                            "score": score,
                        }
                    )
                print(f"  done {pair_tag}")

        # Pick winning (mu_mix, cov_mix) per expressive axis
        winners: dict[str, dict[str, Any]] = {}
        win_params: dict[str, tuple[float, float]] = {}
        for axis, _ in expressive_axes:
            best = max(results[axis], key=lambda r: r["score"])
            winners[axis] = best
            win_params[axis] = (best["mu_mix"], best["cov_mix"])

        # Assemble final anchor.safetensors and write dist\gremlin_v2_opt\voice\
        final_tensors = dict(tensors)
        final_tensors["anchor_embs_flat"] = build_transformed_embeddings(
            base_embs, frames, anchor_meta, win_params
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        out_anchor = out_dir / "anchor.safetensors"
        write_safetensors(out_anchor, meta, final_tensors)
        shutil.copy2(head_b_path, out_dir / "head_b.safetensors")
        if lite_path.is_file():
            shutil.copy2(lite_path, out_dir / "voice_18m_refl.safetensors")

        # Update manifest with new anchor sha256/bytes and clean dual-hybrid tuning matching evaluated params
        out_manifest = json.loads(json.dumps(manifest))
        out_manifest["files"]["anchor"]["bytes"] = out_anchor.stat().st_size
        out_manifest["files"]["anchor"]["sha256"] = sha256_file(out_anchor)
        out_manifest["tuning_source"] = "proto_anchor_opt.py"
        out_manifest["emotion_tuning"] = {
            axis: (
                {"intensity_scale": 1.0, "hybrid_alpha_scale": 1.0, "temp": 0.40}
                if axis == "neutral"
                else {"intensity_scale": 1.0, "hybrid_alpha_scale": EVAL_DUAL_ALPHA_SCALE, "temp": EVAL_DUAL_TEMP}
            )
            for axis, _ in EMOTION_TEXTS
        }
        (out_dir / "voice_manifest.json").write_text(
            json.dumps(out_manifest, indent=2) + "\n", encoding="utf-8"
        )

        # Pass 2: Verify assembled pack (all 11 emotions vs own neutral)
        print("Step 3/3: Verifying assembled optimized anchor.safetensors...")
        shutil.copy2(out_anchor, staged_anchor)
        ver_dir = work_root / "verify"
        ver_dir.mkdir(parents=True, exist_ok=True)
        ver_jobs = []
        ver_paths: dict[str, Path] = {}
        for axis, sentence in EMOTION_TEXTS:
            wp = ver_dir / f"{axis}.wav"
            ver_paths[axis] = wp
            t = out_manifest["emotion_tuning"][axis]
            ver_jobs.append(
                {
                    "out_wav": str(wp),
                    "tagged_text": _make_tagged_text(axis, sentence, t["intensity_scale"]),
                    "steer_mode": "bures",
                    "hybrid_mode": "dual-hybrid",
                    "hybrid_alpha": round(GOLDEN_HYBRID_ALPHA * t["hybrid_alpha_scale"], 4),
                    "master_profile": GOLDEN_MASTER_PROFILE,
                    "temp": t["temp"],
                    "rng": GOLDEN_RNG,
                }
            )
        run_speak_batch(engine_exe, work_root, skin_id, ver_jobs, ver_dir / "jobs.jsonl")
        ver_feats = {ax: scorer.encode(wp) for ax, wp in ver_paths.items()}
        ver_neut = ver_feats["neutral"]

        print(f"\n=== OPTIMIZED DUAL-HYBRID RESULTS ({time.perf_counter() - t_start:.1f}s) ===")
        print(f"{'axis':<11} | {'mu':>4} {'cov':>4} | {'mfa_self':>8} {'fc_self':>7} {'utmos':>6} | {'nudge_ut':>8}")
        mfa_s, fc_s, ut_s = [], [], []
        for axis, _ in EMOTION_TEXTS:
            vf = ver_feats[axis]
            ms = cos_sim(vf["mfa"], ver_neut["mfa"])
            fs = cos_sim(vf["fc"], ver_neut["fc"])
            ut = vf["utmos"]
            nu = nudge_feats[axis]["utmos"]
            if axis != "neutral":
                mfa_s.append(ms)
                fc_s.append(fs)
                mu_v, cov_v = win_params[axis]
            else:
                mu_v, cov_v = 1.0, 1.0
            ut_s.append(ut)
            print(f"{axis:<11} | {mu_v:4.2f} {cov_v:4.2f} | {ms:8.3f} {fs:7.3f} {ut:6.2f} | {nu:8.2f}")
        print(
            f"\nExpressive mean self-lock: mfa_m={np.mean(mfa_s):.3f} | fc192={np.mean(fc_s):.3f} | "
            f"mean UTMOS={np.mean(ut_s):.2f}"
        )
        print(f"Wrote optimized voice pack -> {out_dir}")


if __name__ == "__main__":
    main()
