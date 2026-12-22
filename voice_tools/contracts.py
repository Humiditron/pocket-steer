"""Shared contracts, constants, WAV audit, and manifest I/O for voice-fetch and voice-build."""

__all__ = [
    "EMOTION_AXES",
    "FACTORY_LITE_TUNING",
    "FACTORY_TUNING",
    "GOLDEN_BURES_MIX",
    "GOLDEN_HYBRID_ALPHA",
    "GOLDEN_HYBRID_MODE",
    "GOLDEN_LITE_LANGUAGE",
    "GOLDEN_LITE_MODEL",
    "GOLDEN_MASTER_PROFILE",
    "GOLDEN_MODEL",
    "GOLDEN_NOISE_CLAMP",
    "GOLDEN_PACE",
    "GOLDEN_RNG",
    "GOLDEN_RNG_NORM_CAP",
    "GOLDEN_SEED",
    "GOLDEN_STEER_MODE",
    "MODEL_SPECS",
    "SCHEMA_VERSION",
    "TIERS",
    "TOOLKIT_ROOT",
    "ManifestRecord",
    "audit_wav",
    "load_and_validate_manifest",
    "resolve_engine_binary",
    "resolve_manifest_wav",
    "sha256_bytes",
    "sha256_file",
    "validate_skin_id",
]

import array
import hashlib
import json
import math
import re
import wave
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

try:
    import numpy as _np
except ImportError:
    _np = None

TOOLKIT_ROOT = Path(__file__).resolve().parent.parent

SCHEMA_VERSION = 1
TIERS: tuple[str, ...] = ("low", "mid", "high")
EMOTION_AXES: tuple[str, ...] = (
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
)
_AXIS_SET: frozenset[str] = frozenset(EMOTION_AXES)
_TIER_SET: frozenset[str] = frozenset(TIERS)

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

_WAV_HEADER_BYTES = 44
_PCM16_SAMPLE_WIDTH = 2
_PCM16_SCALE = 1.0 / 32768.0
_HASH_CHUNK_BYTES = 1 << 20
_SLIDER_MAX = 255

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


class ManifestRecord(BaseModel):
    """Pydantic boundary schema for a single `manifest.jsonl` clip record."""

    model_config = ConfigDict(extra="allow")

    id: str
    wav_path: str
    emotion: str
    tier: str
    emotion_vec_255: list[int | float]
    is_carrier: bool = False

    @field_validator("id", mode="before")
    @classmethod
    def _clean_id(cls, value: Any) -> str:
        cleaned = str(value).strip()
        if not cleaned:
            msg = "empty 'id'"
            raise ValueError(msg)
        return cleaned

    @field_validator("emotion", mode="before")
    @classmethod
    def _validate_emotion(cls, value: Any) -> str:
        cleaned = str(value).strip().lower()
        if cleaned not in _AXIS_SET:
            msg = f"unknown emotion '{cleaned}' (expected one of {EMOTION_AXES})"
            raise ValueError(msg)
        return cleaned

    @field_validator("tier", mode="before")
    @classmethod
    def _validate_tier(cls, value: Any) -> str:
        cleaned = str(value).strip().lower()
        if cleaned not in _TIER_SET:
            msg = f"unknown tier '{cleaned}' (expected one of {TIERS})"
            raise ValueError(msg)
        return cleaned

    @field_validator("emotion_vec_255")
    @classmethod
    def _validate_emotion_vec(cls, value: list[int | float]) -> list[int | float]:
        if len(value) != len(EMOTION_AXES):
            msg = f"'emotion_vec_255' must be a list of {len(EMOTION_AXES)} numbers"
            raise ValueError(msg)
        for item in value:
            if isinstance(item, bool) or not (0 <= item <= _SLIDER_MAX):
                msg = f"emotion_vec_255 value '{item}' out of [0, {_SLIDER_MAX}]"
                raise ValueError(msg)
        return value


def validate_skin_id(raw: str) -> str:
    """Validate and normalize a Word Gremlin skin ID slug.

    Args:
        raw: Raw skin identifier string from CLI or manifest.

    Returns:
        Lowercase normalized ASCII slug.

    Raises:
        ValueError: If the slug is empty or contains non-ASCII/invalid characters.
    """
    cleaned = raw.strip().lower()
    if not cleaned or not _SLUG_RE.match(cleaned):
        msg = (
            f"Invalid skin ID '{raw}'. Use non-empty ASCII letters, digits, '_' or '-'."
        )
        raise ValueError(msg)
    return cleaned


def sha256_bytes(data: bytes) -> str:
    """Compute the hexadecimal SHA-256 digest of an in-memory byte buffer.

    Args:
        data: Raw bytes to hash.

    Returns:
        Lowercase 64-character hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute the hexadecimal SHA-256 digest of a file on disk.

    Args:
        path: Path to the file to hash.

    Returns:
        Lowercase 64-character hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pcm16_peak_and_rms(raw: bytes) -> tuple[float, float]:
    """Compute normalized peak and RMS amplitude for little-endian 16-bit PCM bytes."""
    if _np is not None:
        samples = _np.frombuffer(raw, dtype="<i2").astype(_np.float32) * _PCM16_SCALE
        peak = float(_np.max(_np.abs(samples)))
        rms = float(_np.sqrt(_np.mean(samples * samples)))
        return peak, rms

    pcm = array.array("h")
    pcm.frombytes(raw)
    peak = max(abs(sample) for sample in pcm) * _PCM16_SCALE
    rms = math.sqrt(sum((sample * _PCM16_SCALE) ** 2 for sample in pcm) / len(pcm))
    return peak, rms


def audit_wav(
    wav_path: Path,
    *,
    min_duration_s: float = 0.8,
    min_rms: float = 0.005,
) -> tuple[bool, str]:
    """Verify RIFF header, playable duration, non-silence, and peak headroom.

    Args:
        wav_path: Path to the WAV file to inspect.
        min_duration_s: Minimum acceptable clip duration in seconds.
        min_rms: Minimum acceptable RMS amplitude for 16-bit PCM clips.

    Returns:
        Tuple of ``(passed, detail)`` describing the audit outcome.
    """
    if not wav_path.is_file() or wav_path.stat().st_size <= _WAV_HEADER_BYTES:
        return False, "missing_or_tiny"
    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_frames = wf.getnframes()
            sr = wf.getframerate()
            sw = wf.getsampwidth()
            raw = wf.readframes(n_frames) if sw == _PCM16_SAMPLE_WIDTH else b""
    except (OSError, wave.Error, EOFError, ValueError) as exc:
        return False, f"corrupt({exc})"

    if sr <= 0 or n_frames == 0:
        return False, "empty_audio"
    dur = n_frames / float(sr)
    if dur < min_duration_s:
        return False, f"too_short({dur:.2f}s)"
    if sw != _PCM16_SAMPLE_WIDTH:
        return True, f"ok(dur={dur:.2f}s,sw={sw})"

    peak, rms = _pcm16_peak_and_rms(raw)
    return (
        (False, f"near_silent(rms={rms:.4f})")
        if rms < min_rms
        else (True, f"ok(dur={dur:.2f}s,rms={rms:.3f},peak={peak:.2f})")
    )


def resolve_manifest_wav(
    raw_wav_path: str,
    manifest_dir: Path,
    input_dir: Path | None = None,
) -> Path:
    """Resolve a manifest WAV path relative to manifest/input dir or absolute path.

    Args:
        raw_wav_path: Path string stored in a manifest record.
        manifest_dir: Directory containing `manifest.jsonl`.
        input_dir: Optional fallback input directory for basename lookup.

    Returns:
        Resolved absolute path to an existing WAV file.

    Raises:
        FileNotFoundError: If no matching WAV file exists in any search location.
    """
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
    msg = (
        f"Manifest WAV not found: '{raw_wav_path}' "
        f"(searched absolute, '{manifest_dir}', and basename '{cand.name}')"
    )
    raise FileNotFoundError(msg)


def _parse_manifest_line(
    raw_line: str,
    manifest_path: Path,
    line_no: int,
) -> ManifestRecord:
    """Parse and validate a single non-empty JSONL manifest line."""
    try:
        payload = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        msg = f"{manifest_path}:{line_no}: invalid JSON: {exc}"
        raise ValueError(msg) from exc
    if not isinstance(payload, dict):
        msg = f"{manifest_path}:{line_no}: expected JSON object"
        raise TypeError(msg)
    try:
        return ManifestRecord.model_validate(payload)
    except ValidationError as exc:
        msg = f"{manifest_path}:{line_no}: {exc.errors()[0]['msg']}"
        raise ValueError(msg) from exc


def load_and_validate_manifest(
    manifest_path: Path,
    input_dir: Path | None = None,
    *,
    verify_wavs: bool = True,
) -> list[dict[str, Any]]:
    """Load `manifest.jsonl`, validate required fields, and verify every WAV.

    Args:
        manifest_path: Path to the JSONL manifest file.
        input_dir: Optional directory used when resolving relative WAV basenames.
        verify_wavs: When True, audit every referenced WAV file on disk.

    Returns:
        List of normalized manifest record dictionaries with `resolved_wav_path`.

    Raises:
        FileNotFoundError: If `manifest_path` or a referenced WAV does not exist.
        ValueError: If any record fails validation, has duplicate IDs, or lacks a
            neutral clip.
    """
    if not manifest_path.is_file():
        msg = f"Manifest file not found: {manifest_path}"
        raise FileNotFoundError(msg)

    manifest_dir = manifest_path.parent.resolve()
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    present_emotions: set[str] = set()

    for line_no, raw_line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line:
            continue
        record = _parse_manifest_line(line, manifest_path, line_no)
        if record.id in seen_ids:
            msg = f"{manifest_path}:{line_no}: duplicate id '{record.id}'"
            raise ValueError(msg)
        seen_ids.add(record.id)
        present_emotions.add(record.emotion)

        resolved_wav = resolve_manifest_wav(record.wav_path, manifest_dir, input_dir)
        if verify_wavs:
            ok, detail = audit_wav(resolved_wav)
            if not ok:
                msg = (
                    f"{manifest_path}:{line_no} ({record.id}): "
                    f"WAV audit failed for '{resolved_wav}': {detail}"
                )
                raise ValueError(msg)

        normalized = record.model_dump()
        normalized["resolved_wav_path"] = str(resolved_wav)
        rows.append(normalized)

    if not rows:
        msg = f"{manifest_path}: contained 0 records"
        raise ValueError(msg)
    if "neutral" not in present_emotions:
        msg = (
            f"{manifest_path}: must contain at least one 'neutral' clip "
            "for anchor baseline"
        )
        raise ValueError(msg)
    return rows


def resolve_engine_binary(explicit_path: Path | None = None) -> Path:
    """Locate the compiled Rust engine binary (`emotion-mlp-lab.exe`).

    Args:
        explicit_path: Optional explicit path passed via `--engine-exe`.

    Returns:
        Resolved absolute path to the compiled Rust engine binary.

    Raises:
        FileNotFoundError: If the binary does not exist at the explicit or default
            target release paths.
    """
    if explicit_path is not None:
        resolved = explicit_path.expanduser().resolve()
        if not resolved.is_file():
            msg = f"Rust engine binary not found at --engine-exe '{resolved}'"
            raise FileNotFoundError(msg)
        return resolved

    candidates = (
        TOOLKIT_ROOT / "target" / "release" / "emotion-mlp-lab.exe",
        TOOLKIT_ROOT / "target" / "release" / "emotion-mlp-lab",
        TOOLKIT_ROOT.parent / "target" / "release" / "emotion-mlp-lab.exe",
        TOOLKIT_ROOT.parent / "target" / "release" / "emotion-mlp-lab",
    )
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()

    searched = ", ".join(str(cand) for cand in candidates)
    msg = (
        "Compiled Rust runtime binary 'emotion-mlp-lab.exe' not found.\n"
        f"Searched: {searched}\n"
        f'Build it first with: cargo build --release --manifest-path "{TOOLKIT_ROOT / "Cargo.toml"}"'
    )
    raise FileNotFoundError(msg)
