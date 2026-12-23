"""Word Gremlin expressive voice pack writer and SHA-256 verifier.

Produces the exact `voice/` directory layout consumed by:
  - `word-gremlin/scripts/skin_tools/scripts/pack_wgs.py`
  - `word-gremlin/src-tauri/src/expressive_tts/manifest.rs`
"""

__all__ = [
    "PackConfig",
    "VoiceManifestSchema",
    "load_tuning_map",
    "pack_voice_folder",
    "verify_voice_bundle",
]

import json
import shutil
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from voice_tools.contracts import (
    EMOTION_AXES,
    FACTORY_LITE_TUNING,
    FACTORY_TUNING,
    GOLDEN_BURES_MIX,
    GOLDEN_HYBRID_ALPHA,
    GOLDEN_HYBRID_MODE,
    GOLDEN_LITE_MODEL,
    GOLDEN_MODEL,
    GOLDEN_NOISE_CLAMP,
    GOLDEN_RNG,
    GOLDEN_RNG_NORM_CAP,
    GOLDEN_SEED,
    GOLDEN_STEER_MODE,
    MODEL_SPECS,
    SCHEMA_VERSION,
    sha256_bytes,
    sha256_file,
    validate_skin_id,
)

if TYPE_CHECKING:
    from pathlib import Path

_TUNING_OVERRIDE_KEYS: tuple[str, ...] = (
    "intensity_scale",
    "hybrid_alpha_scale",
    "bures_mix",
    "temp",
    "pause_ms",
)
_MANIFEST_FILENAME = "voice_manifest.json"
_LITE_FILENAME = "voice_18m_refl.safetensors"


@dataclass(frozen=True, slots=True)
class PackConfig:
    """Configuration for assembling a Word Gremlin voice pack."""

    skin_id: str
    anchor_src: Path
    head_b_src: Path
    out_dir: Path
    tts_model: str = GOLDEN_MODEL
    pace_master: str = "1.00x"
    tuning_path: Path | None = None
    fallback_18m_src: Path | None = None
    fallback_18m_tuning_path: Path | None = None
    bundle_format: str = "dir"


class FileIntegrityEntry(BaseModel):
    """Pydantic schema for a hashed artifact entry inside `voice_manifest.json`."""

    model_config = ConfigDict(extra="allow")

    filename: str
    bytes: int
    sha256: str


class InferenceSchema(BaseModel):
    """Pydantic schema for the `inference` block in `voice_manifest.json`."""

    model_config = ConfigDict(extra="allow")

    steer_mode: str = ""
    hybrid_mode: str = ""


class VoiceManifestSchema(BaseModel):
    """Pydantic boundary schema for verifying a Word Gremlin `voice_manifest.json`."""

    model_config = ConfigDict(extra="allow")

    schema_version: int
    inference: InferenceSchema
    files: dict[str, FileIntegrityEntry]
    fallback_18m: FileIntegrityEntry | None = None


class TuningOverride(BaseModel):
    """Pydantic schema for per-axis overrides inside `tuning.json`."""

    model_config = ConfigDict(extra="allow")

    intensity_scale: float | None = None
    hybrid_alpha_scale: float | None = None
    bures_mix: float | None = None
    temp: float | None = None
    pause_ms: int | None = None


class FallbackTuningFile(BaseModel):
    """Pydantic schema for `tuning_18m.json` fallback tuning files."""

    model_config = ConfigDict(extra="allow")

    recommended: dict[str, Any] | None = None


_JSON_DICT_ADAPTER: TypeAdapter[dict[str, Any]] = TypeAdapter(dict[str, Any])


def load_tuning_map(
    tuning_path: Path | None,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Load optional per-axis tuning overrides merged onto `FACTORY_TUNING`.

    Args:
        tuning_path: Optional path to a `tuning.json` file.

    Returns:
        Tuple of ``(merged_tuning_map, source_filename_or_none)``.

    Raises:
        ValueError: If `tuning_path` fails JSON or schema validation.
    """
    merged = {axis: dict(vals) for axis, vals in FACTORY_TUNING.items()}
    if tuning_path is None or not tuning_path.is_file():
        return merged, None
    try:
        raw = _JSON_DICT_ADAPTER.validate_json(tuning_path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        msg = f"Invalid tuning file {tuning_path}: {exc.errors()[0]['msg']}"
        raise ValueError(msg) from exc
    for axis in EMOTION_AXES:
        override = raw.get(axis)
        if not isinstance(override, dict):
            continue
        try:
            parsed = TuningOverride.model_validate(override)
        except ValidationError as exc:
            msg = (
                f"Invalid tuning override for '{axis}' in {tuning_path}: "
                f"{exc.errors()[0]['msg']}"
            )
            raise ValueError(msg) from exc
        parsed_dict = parsed.model_dump(exclude_none=True)
        for key in _TUNING_OVERRIDE_KEYS:
            if key in parsed_dict:
                merged[axis][key] = parsed_dict[key]
    return merged, tuning_path.name


def _validate_manifest_contract(
    manifest: dict[str, Any],
    source: str,
) -> VoiceManifestSchema:
    """Validate `voice_manifest.json` schema and Word Gremlin inference rules."""
    try:
        parsed = VoiceManifestSchema.model_validate(manifest)
    except ValidationError as exc:
        msg = f"{source}: invalid voice_manifest.json: {exc.errors()[0]['msg']}"
        raise ValueError(msg) from exc

    if parsed.schema_version != SCHEMA_VERSION:
        msg = f"{source}: unsupported schema_version={parsed.schema_version}"
        raise ValueError(msg)
    steer_mode = parsed.inference.steer_mode.lower()
    hybrid_mode = parsed.inference.hybrid_mode.lower()
    if steer_mode == "mlp":
        msg = f"{source}: steer_mode='mlp' (Head A) is rejected by Word Gremlin"
        raise ValueError(msg)
    if "anchor" not in parsed.files:
        msg = f"{source}: voice_manifest.json missing required 'anchor'"
        raise ValueError(msg)
    if hybrid_mode in ("nudge-only", "dual-hybrid") and "head_b" not in parsed.files:
        msg = (
            f"{source}: voice_manifest.json missing required 'head_b' "
            f"for hybrid_mode='{hybrid_mode}'"
        )
        raise ValueError(msg)
    return parsed


def _iter_manifest_entries(
    parsed: VoiceManifestSchema,
) -> list[tuple[str, FileIntegrityEntry]]:
    """Collect all primary and optional fallback integrity entries."""
    entries = list(parsed.files.items())
    if parsed.fallback_18m is not None:
        entries.append(("fallback_18m", parsed.fallback_18m))
    return entries


def _check_integrity(
    label: str,
    expected: FileIntegrityEntry,
    *,
    actual_size: int,
    actual_sha: str,
) -> None:
    """Raise ValueError when size or SHA-256 diverges from manifest metadata."""
    if actual_size != expected.bytes or actual_sha != expected.sha256:
        msg = (
            f"Integrity mismatch for {label}: "
            f"size {actual_size} vs {expected.bytes}, "
            f"sha256 {actual_sha[:12]} vs {expected.sha256[:12]}"
        )
        raise ValueError(msg)


def _verify_dir_bundle(target: Path) -> dict[str, Any]:
    """Verify an unpacked `voice/` directory on disk."""
    root = target
    if (
        not (root / _MANIFEST_FILENAME).is_file()
        and (root / "voice" / _MANIFEST_FILENAME).is_file()
    ):
        root = root / "voice"
    vm_path = root / _MANIFEST_FILENAME
    if not vm_path.is_file():
        msg = f"Missing {_MANIFEST_FILENAME} in {target}"
        raise FileNotFoundError(msg)

    manifest = json.loads(vm_path.read_text(encoding="utf-8"))
    parsed = _validate_manifest_contract(manifest, source=str(target))
    for key, meta in _iter_manifest_entries(parsed):
        fpath = root / meta.filename
        if not fpath.is_file():
            msg = f"Missing {key} file: {fpath}"
            raise FileNotFoundError(msg)
        _check_integrity(
            meta.filename,
            meta,
            actual_size=fpath.stat().st_size,
            actual_sha=sha256_file(fpath),
        )
    return manifest


def _verify_zip_bundle(target: Path) -> dict[str, Any]:
    """Verify a zipped `<skin_id>-voice.zip` bundle."""
    with zipfile.ZipFile(target, "r") as zf:
        names = set(zf.namelist())
        manifest_entries = [n for n in zf.namelist() if n.endswith(_MANIFEST_FILENAME)]
        if not manifest_entries:
            msg = f"Missing {_MANIFEST_FILENAME} inside {target}"
            raise FileNotFoundError(msg)
        manifest_entry = manifest_entries[0]
        prefix = manifest_entry[: -len(_MANIFEST_FILENAME)]
        manifest = json.loads(zf.read(manifest_entry).decode("utf-8"))
        parsed = _validate_manifest_contract(manifest, source=str(target))
        for key, meta in _iter_manifest_entries(parsed):
            entry = prefix + meta.filename
            if entry not in names:
                msg = f"Missing {key} entry '{entry}' inside {target}"
                raise FileNotFoundError(msg)
            raw = zf.read(entry)
            _check_integrity(
                entry,
                meta,
                actual_size=len(raw),
                actual_sha=sha256_bytes(raw),
            )
    return manifest


def verify_voice_bundle(target: Path) -> dict[str, Any]:
    """Verify a packed `voice/` directory or `.zip` archive against Word Gremlin rules.

    Args:
        target: Path to a `voice/` directory (or parent containing `voice/`) or `.zip`.

    Returns:
        Parsed `voice_manifest.json` dictionary.

    Raises:
        FileNotFoundError: If `target`, `voice_manifest.json`, or any listed file is
            missing.
        ValueError: If manifest validation or SHA-256 verification fails.
    """
    if not target.exists():
        msg = f"Voice bundle not found: {target}"
        raise FileNotFoundError(msg)
    if target.is_dir():
        return _verify_dir_bundle(target)
    if target.suffix.lower() == ".zip":
        return _verify_zip_bundle(target)
    msg = f"Unsupported verification target (expected directory or .zip): {target}"
    raise ValueError(msg)


def _model_meta_block(spec: dict[str, Any]) -> dict[str, Any]:
    """Extract the serialized `tts_model` metadata block from a model spec."""
    keys = (
        "label",
        "model_slug",
        "emb_dim",
        "model_repo",
        "model_file",
        "model_rev",
        "tok_repo",
        "tok_file",
        "tok_rev",
    )
    return {key: spec[key] for key in keys}


def _stage_fallback_18m(
    pack_dir: Path,
    fallback_src: Path,
    tuning_path: Path | None,
) -> dict[str, Any]:
    """Copy the optional `18m-refl` fallback tensor and build its manifest block."""
    if not fallback_src.is_file():
        msg = f"Fallback 18m-refl voice not found: {fallback_src}"
        raise FileNotFoundError(msg)
    fb_dst_path = pack_dir / _LITE_FILENAME
    shutil.copy2(fallback_src, fb_dst_path)

    fb_tuning = dict(FACTORY_LITE_TUNING)
    fb_tuning_src: str | None = None
    if tuning_path is not None and tuning_path.is_file():
        try:
            parsed_fb = FallbackTuningFile.model_validate_json(
                tuning_path.read_text(encoding="utf-8")
            )
        except ValidationError as exc:
            msg = (
                f"Invalid fallback tuning file {tuning_path}: {exc.errors()[0]['msg']}"
            )
            raise ValueError(msg) from exc
        if parsed_fb.recommended is not None:
            fb_tuning.update(parsed_fb.recommended)
            fb_tuning_src = tuning_path.name

    return {
        "mode": "single-emotion",
        "filename": _LITE_FILENAME,
        "source_filename": fallback_src.name,
        "bytes": fb_dst_path.stat().st_size,
        "sha256": sha256_file(fb_dst_path),
        "tts_model": _model_meta_block(MODEL_SPECS[GOLDEN_LITE_MODEL]),
        "tuning_source": fb_tuning_src,
        "tuning": fb_tuning,
    }


def _build_manifest_payload(
    cfg: PackConfig,
    skin_slug: str,
    files_meta: dict[str, dict[str, Any]],
    *,
    fallback_meta: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble the complete `voice_manifest.json` dictionary."""
    spec = MODEL_SPECS[cfg.tts_model]
    tuning_map, tuning_source = load_tuning_map(cfg.tuning_path)
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "skin_id": skin_slug,
        "source_profile": skin_slug,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pace_master": cfg.pace_master,
        "tts_model": _model_meta_block(spec),
        "inference": {
            "steer_mode": GOLDEN_STEER_MODE,
            "hybrid_mode": GOLDEN_HYBRID_MODE,
            "hybrid_alpha": GOLDEN_HYBRID_ALPHA,
            "bures_mix": GOLDEN_BURES_MIX,
            "hook_layer": spec["default_hook_layer"],
            "rng": {
                "type": GOLDEN_RNG,
                "seed": GOLDEN_SEED,
                "noise_clamp": GOLDEN_NOISE_CLAMP,
                "rng_norm_cap": GOLDEN_RNG_NORM_CAP,
            },
        },
        "emotion_axes": list(EMOTION_AXES),
        "tuning_source": tuning_source,
        "emotion_tuning": tuning_map,
        "files": files_meta,
    }
    if fallback_meta is not None:
        manifest["fallback_18m"] = fallback_meta
    return manifest


def pack_voice_folder(cfg: PackConfig) -> list[Path]:
    """Assemble and SHA-256 verify `<out_dir>/voice/` and optional `.zip` archive.

    Args:
        cfg: Frozen `PackConfig` specifying source tensors, model, and output paths.

    Returns:
        List of verified output paths (directory and/or `.zip`).

    Raises:
        ValueError: If `skin_id` or `tts_model` is invalid.
        FileNotFoundError: If required safetensors inputs are missing.
    """
    skin_slug = validate_skin_id(cfg.skin_id)
    if cfg.tts_model not in MODEL_SPECS:
        msg = (
            f"Unknown tts_model '{cfg.tts_model}'. "
            f"Expected one of: {', '.join(MODEL_SPECS)}"
        )
        raise ValueError(msg)
    if not cfg.anchor_src.is_file():
        msg = f"Missing anchor safetensors: {cfg.anchor_src}"
        raise FileNotFoundError(msg)
    if not cfg.head_b_src.is_file():
        msg = f"Missing head_b safetensors: {cfg.head_b_src}"
        raise FileNotFoundError(msg)

    out_root = cfg.out_dir.expanduser().resolve()
    pack_dir = out_root / "voice" if out_root.name.lower() != "voice" else out_root
    if pack_dir.exists():
        shutil.rmtree(pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)

    files_meta: dict[str, dict[str, Any]] = {}
    for key, src_path, dst_name in (
        ("anchor", cfg.anchor_src, "anchor.safetensors"),
        ("head_b", cfg.head_b_src, "head_b.safetensors"),
    ):
        dst_path = pack_dir / dst_name
        shutil.copy2(src_path, dst_path)
        files_meta[key] = {
            "filename": dst_name,
            "source_filename": src_path.name,
            "bytes": dst_path.stat().st_size,
            "sha256": sha256_file(dst_path),
        }

    fallback_meta = (
        _stage_fallback_18m(
            pack_dir,
            cfg.fallback_18m_src,
            cfg.fallback_18m_tuning_path,
        )
        if cfg.fallback_18m_src is not None
        else None
    )
    manifest = _build_manifest_payload(
        cfg, skin_slug, files_meta, fallback_meta=fallback_meta
    )
    (pack_dir / _MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    outputs: list[Path] = []
    if cfg.bundle_format in ("dir", "both"):
        verify_voice_bundle(pack_dir)
        outputs.append(pack_dir)
    if cfg.bundle_format in ("zip", "both"):
        zip_path = pack_dir.parent / f"{skin_slug}-voice.zip"
        with zipfile.ZipFile(
            zip_path,
            "w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
        ) as zf:
            for item in sorted(pack_dir.iterdir()):
                zf.write(item, arcname=f"{skin_slug}/voice/{item.name}")
        verify_voice_bundle(zip_path)
        outputs.append(zip_path)
        if cfg.bundle_format == "zip":
            shutil.rmtree(pack_dir, ignore_errors=True)
    return outputs
