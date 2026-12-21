"""Shared contracts, constants, WAV audit, and manifest I/O for voice-fetch and voice-build."""

from __future__ import annotations

import array
import hashlib
import json
import math
import re
import wave
from pathlib import Path
from typing import Any

try:
    import numpy as _np
except ImportError:
    _np = None

TOOLKIT_ROOT = Path(__file__).resolve().parent.parent

SCHEMA_VERSION = 1
TIERS: tuple[str, ...] = ("low", "mid", "high")
EMOTION_AXES: list[str] = [
    "neutral",
    "happy",
    "amused",
    "excited",
    "curious",
    "empathetic",
    "sad",
    "annoyed",
    "angry",
    "skeptical",
    "sarcastic",
]

# Golden production defaults (verified on sourcherry & cybernetic)
GOLDEN_MODEL = "100m-v2"
GOLDEN_LITE_MODEL = "18m-refl"
GOLDEN_LITE_LANGUAGE = "english_18m_refl_2026-10"
GOLDEN_STEER_MODE = "bures"
GOLDEN_HYBRID_MODE = "dual-hybrid"
GOLDEN_HYBRID_ALPHA = 0.45
GOLDEN_BURES_MIX = 0.35
GOLDEN_MASTER_PROFILE = "raw-clone"
GOLDEN_RNG = "pcg32"
GOLDEN_SEED = 42
GOLDEN_NOISE_CLAMP = 0.0
GOLDEN_RNG_NORM_CAP = 7.2
GOLDEN_PACE = 1.00

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "100m": {
        "label": "100m",
        "model_slug": "100m",
        "emb_dim": 1024,
        "default_hook_layer": 3,
        "model_repo": "kyutai/pocket-tts",
        "model_file": "tts_b6369a24.safetensors",
        "model_rev": "427e3d61b276ed69fdd03de0d185fa8a8d97fc5b",
        "tok_repo": "kyutai/pocket-tts-without-voice-cloning",
        "tok_file": "tokenizer.model",
        "tok_rev": "main",
    },
    "100m-v2": {
        "label": "100m-v2",
        "model_slug": "100m_v2",
        "emb_dim": 1024,
        "default_hook_layer": 3,
        "model_repo": "kyutai/pocket-tts",
        "model_file": "languages/english_2026-10/model.safetensors",
        "model_rev": "db04f0e653473e5c7333c69686ac92b7460b0c1d",
        "tok_repo": "kyutai/pocket-tts-without-voice-cloning",
        "tok_file": "languages/english_2026-09/tokenizer.model",
        "tok_rev": "main",
    },
    "100m-rl": {
        "label": "100m-rl",
        "model_slug": "100m_rl",
        "emb_dim": 1024,
        "default_hook_layer": 3,
        "model_repo": "kyutai/pocket-tts",
        "model_file": "languages/english_2026-10_wer_rl/model.safetensors",
        "model_rev": "64d365c78d353ddeadadf12dd2a2baaeeb7ae602",
        "tok_repo": "kyutai/pocket-tts-without-voice-cloning",
        "tok_file": "languages/english_2026-09/tokenizer.model",
        "tok_rev": "main",
    },
    "18m-base": {
        "label": "18m-base",
        "model_slug": "18m_base",
        "emb_dim": 512,
        "default_hook_layer": 4,
        "model_repo": "kyutai/pocket-tts",
        "model_file": "languages/english_18m_2026-10/model.safetensors",
        "model_rev": "main",
        "tok_repo": "kyutai/pocket-tts-without-voice-cloning",
        "tok_file": "languages/english_18m_2026-10/tokenizer.model",
        "tok_rev": "08ffc58775e62aad9409511b9591c9af626270f3",
    },
    "18m-refl": {
        "label": "18m-refl",
        "model_slug": "18m_refl",
        "emb_dim": 512,
        "default_hook_layer": 4,
        "model_repo": "kyutai/pocket-tts",
        "model_file": "languages/english_18m_refl_2026-10/model.safetensors",
        "model_rev": "db04f0e653473e5c7333c69686ac92b7460b0c1d",
        "tok_repo": "kyutai/pocket-tts-without-voice-cloning",
        "tok_file": "languages/english_18m_refl_2026-10/tokenizer.model",
        "tok_rev": "08ffc58775e62aad9409511b9591c9af626270f3",
    },
}

FACTORY_TUNING: dict[str, dict[str, float]] = {
    axis: {
        "intensity_scale": 1.00,
        "hybrid_alpha_scale": 1.00,
        "bures_mix": GOLDEN_BURES_MIX,
        "temp": 0.35,
    }
    for axis in EMOTION_AXES
}

FACTORY_LITE_TUNING: dict[str, Any] = {
    "temp": 0.50,
    "noise_clamp": 0.0,
    "rng_norm_cap": 7.2,
    "eos_threshold": -4.0,
    "master_profile": GOLDEN_MASTER_PROFILE,
}

_SLUG_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def validate_skin_id(raw: str) -> str:
    """Validate and normalize a Word Gremlin skin ID slug."""
    cleaned = raw.strip().lower()
    if not cleaned or not _SLUG_RE.match(cleaned):
        raise ValueError(
            f"Invalid skin ID '{raw}'. Use non-empty ASCII letters, digits, '_' or '-'."
        )
    return cleaned


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_wav(wav_path: Path, min_duration_s: float = 0.8, min_rms: float = 0.005) -> tuple[bool, str]:
    """Verify RIFF header, playable duration, non-silence, and peak headroom."""
    if not wav_path.is_file() or wav_path.stat().st_size <= 44:
        return False, "missing_or_tiny"
    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_frames = wf.getnframes()
            sr = wf.getframerate()
            sw = wf.getsampwidth()
            if sr <= 0 or n_frames == 0:
                return False, "empty_audio"
            dur = n_frames / float(sr)
            if dur < min_duration_s:
                return False, f"too_short({dur:.2f}s)"
            if sw == 2:
                raw = wf.readframes(n_frames)
                if _np is not None:
                    samples = _np.frombuffer(raw, dtype="<i2").astype(_np.float32) * (1.0 / 32768.0)
                    peak = float(_np.max(_np.abs(samples)))
                    rms = float(_np.sqrt(_np.mean(samples * samples)))
                else:
                    samples = array.array("h")
                    samples.frombytes(raw)
                    inv = 1.0 / 32768.0
                    peak = max(abs(s) for s in samples) * inv
                    rms = math.sqrt(sum((s * inv) ** 2 for s in samples) / len(samples))
                if rms < min_rms:
                    return False, f"near_silent(rms={rms:.4f})"
                return True, f"ok(dur={dur:.2f}s,rms={rms:.3f},peak={peak:.2f})"
            return True, f"ok(dur={dur:.2f}s,sw={sw})"
    except Exception as exc:
        return False, f"corrupt({exc})"


def resolve_manifest_wav(raw_wav_path: str, manifest_dir: Path, input_dir: Path | None = None) -> Path:
    """Resolve a manifest wav_path (relative to manifest/input dir, or absolute)."""
    cand = Path(raw_wav_path)
    if cand.is_absolute() and cand.is_file():
        return cand
    rel_to_manifest = manifest_dir / cand
    if rel_to_manifest.is_file():
        return rel_to_manifest.resolve()
    if input_dir is not None:
        rel_to_input = input_dir / cand.name
        if rel_to_input.is_file():
            return rel_to_input.resolve()
    # Fallback by basename inside manifest_dir (helps if manifest was moved from another drive)
    by_name = manifest_dir / cand.name
    if by_name.is_file():
        return by_name.resolve()
    raise FileNotFoundError(
        f"Manifest WAV not found: '{raw_wav_path}' (searched absolute, '{manifest_dir}', and basename '{cand.name}')"
    )


def load_and_validate_manifest(
    manifest_path: Path,
    input_dir: Path | None = None,
    verify_wavs: bool = True,
) -> list[dict[str, Any]]:
    """Load manifest.jsonl, validate required fields, and verify every referenced WAV."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    manifest_dir = manifest_path.parent.resolve()
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    axis_set = set(EMOTION_AXES)
    present_emotions: set[str] = set()

    for line_no, raw_line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{manifest_path}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(rec, dict):
            raise ValueError(f"{manifest_path}:{line_no}: expected JSON object")

        for req in ("id", "wav_path", "emotion", "tier", "emotion_vec_255"):
            if req not in rec:
                raise ValueError(f"{manifest_path}:{line_no}: missing required key '{req}'")

        rec_id = str(rec["id"]).strip()
        if not rec_id:
            raise ValueError(f"{manifest_path}:{line_no}: empty 'id'")
        if rec_id in seen_ids:
            raise ValueError(f"{manifest_path}:{line_no}: duplicate id '{rec_id}'")
        seen_ids.add(rec_id)

        emotion = str(rec["emotion"]).strip().lower()
        if emotion not in axis_set:
            raise ValueError(
                f"{manifest_path}:{line_no}: unknown emotion '{emotion}' (expected one of {EMOTION_AXES})"
            )
        present_emotions.add(emotion)

        tier = str(rec["tier"]).strip().lower()
        if tier not in TIERS:
            raise ValueError(f"{manifest_path}:{line_no}: unknown tier '{tier}' (expected one of {TIERS})")

        vec = rec["emotion_vec_255"]
        if not isinstance(vec, list) or len(vec) != len(EMOTION_AXES):
            raise ValueError(
                f"{manifest_path}:{line_no}: 'emotion_vec_255' must be a list of {len(EMOTION_AXES)} ints"
            )
        for v in vec:
            if not isinstance(v, (int, float)) or not (0 <= v <= 255):
                raise ValueError(f"{manifest_path}:{line_no}: emotion_vec_255 value '{v}' out of [0, 255]")

        resolved_wav = resolve_manifest_wav(str(rec["wav_path"]), manifest_dir, input_dir)
        if verify_wavs:
            ok, detail = audit_wav(resolved_wav)
            if not ok:
                raise ValueError(
                    f"{manifest_path}:{line_no} ({rec_id}): WAV audit failed for '{resolved_wav}': {detail}"
                )

        normalized = dict(rec)
        normalized["id"] = rec_id
        normalized["emotion"] = emotion
        normalized["tier"] = tier
        normalized["is_carrier"] = bool(rec.get("is_carrier", False))
        normalized["resolved_wav_path"] = str(resolved_wav)
        rows.append(normalized)

    if not rows:
        raise ValueError(f"{manifest_path}: contained 0 records")

    if "neutral" not in present_emotions:
        raise ValueError(f"{manifest_path}: must contain at least one 'neutral' clip for anchor baseline")

    return rows


def resolve_engine_binary(explicit_path: Path | None = None) -> Path:
    """Locate the compiled Rust engine binary (`emotion-mlp-lab.exe`), failing loudly if absent."""
    if explicit_path is not None:
        resolved = explicit_path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Rust engine binary not found at --engine-exe '{resolved}'")
        return resolved

    candidates = [
        TOOLKIT_ROOT / "target" / "release" / "emotion-mlp-lab.exe",
        TOOLKIT_ROOT / "target" / "release" / "emotion-mlp-lab",
        TOOLKIT_ROOT.parent / "target" / "release" / "emotion-mlp-lab.exe",
        TOOLKIT_ROOT.parent / "target" / "release" / "emotion-mlp-lab",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()

    raise FileNotFoundError(
        "Compiled Rust runtime binary 'emotion-mlp-lab.exe' not found.\n"
        f"Searched: {', '.join(str(c) for c in candidates)}\n"
        f"Build it first with: cargo build --release --manifest-path \"{TOOLKIT_ROOT / 'Cargo.toml'}\""
    )
