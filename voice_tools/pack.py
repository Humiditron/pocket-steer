"""Word Gremlin expressive voice pack writer and SHA-256 verifier.

Produces the exact `voice/` directory layout consumed by:
  - `word-gremlin/scripts/skin_tools/scripts/pack_wgs.py`
  - `word-gremlin/src-tauri/src/expressive_tts/manifest.rs`
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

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


def load_tuning_map(tuning_path: Path | None) -> tuple[dict[str, dict[str, Any]], str | None]:
    merged = {axis: dict(vals) for axis, vals in FACTORY_TUNING.items()}
    if tuning_path is None or not tuning_path.is_file():
        return merged, None
    raw = json.loads(tuning_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in tuning file: {tuning_path}")
    for axis in EMOTION_AXES:
        override = raw.get(axis)
        if isinstance(override, dict):
            for key in ("intensity_scale", "hybrid_alpha_scale", "bures_mix", "temp", "pause_ms"):
                if key in override and override[key] is not None:
                    merged[axis][key] = override[key]
    return merged, tuning_path.name


def verify_voice_bundle(target: Path) -> dict[str, Any]:
    """Verify a packed `voice/` directory or `.zip` archive against Word Gremlin rules."""
    if not target.exists():
        raise FileNotFoundError(f"Voice bundle not found: {target}")

    if target.is_dir():
        root = target
        if not (root / "voice_manifest.json").is_file() and (root / "voice" / "voice_manifest.json").is_file():
            root = root / "voice"
        vm_path = root / "voice_manifest.json"
        if not vm_path.is_file():
            raise FileNotFoundError(f"Missing voice_manifest.json in {target}")
        manifest = json.loads(vm_path.read_text(encoding="utf-8"))
        _validate_manifest_contract(manifest, source=str(target))
        for key, meta in manifest["files"].items():
            fpath = root / meta["filename"]
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing {key} file: {fpath}")
            actual_size = fpath.stat().st_size
            actual_sha = sha256_file(fpath)
            if actual_size != meta["bytes"] or actual_sha != meta["sha256"]:
                raise ValueError(
                    f"Integrity mismatch for {meta['filename']}: "
                    f"size {actual_size} vs {meta['bytes']}, sha256 {actual_sha[:12]} vs {meta['sha256'][:12]}"
                )
        fb = manifest.get("fallback_18m")
        if isinstance(fb, dict):
            fpath = root / fb["filename"]
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing fallback_18m file: {fpath}")
            actual_size = fpath.stat().st_size
            actual_sha = sha256_file(fpath)
            if actual_size != fb["bytes"] or actual_sha != fb["sha256"]:
                raise ValueError(
                    f"Integrity mismatch for {fb['filename']}: "
                    f"size {actual_size} vs {fb['bytes']}, sha256 {actual_sha[:12]} vs {fb['sha256'][:12]}"
                )
        return manifest

    if target.suffix.lower() == ".zip":
        with zipfile.ZipFile(target, "r") as zf:
            names = zf.namelist()
            manifest_entries = [n for n in names if n.endswith("voice_manifest.json")]
            if not manifest_entries:
                raise FileNotFoundError(f"Missing voice_manifest.json inside {target}")
            manifest_entry = manifest_entries[0]
            prefix = manifest_entry[: -len("voice_manifest.json")]
            manifest = json.loads(zf.read(manifest_entry).decode("utf-8"))
            _validate_manifest_contract(manifest, source=str(target))
            for key, meta in manifest["files"].items():
                entry = prefix + meta["filename"]
                if entry not in names:
                    raise FileNotFoundError(f"Missing {key} entry '{entry}' inside {target}")
                raw = zf.read(entry)
                actual_sha = sha256_bytes(raw)
                if len(raw) != meta["bytes"] or actual_sha != meta["sha256"]:
                    raise ValueError(
                        f"Integrity mismatch for {entry}: "
                        f"size {len(raw)} vs {meta['bytes']}, sha256 {actual_sha[:12]} vs {meta['sha256'][:12]}"
                    )
            fb = manifest.get("fallback_18m")
            if isinstance(fb, dict):
                entry = prefix + fb["filename"]
                if entry not in names:
                    raise FileNotFoundError(f"Missing fallback_18m entry '{entry}' inside {target}")
                raw = zf.read(entry)
                actual_sha = sha256_bytes(raw)
                if len(raw) != fb["bytes"] or actual_sha != fb["sha256"]:
                    raise ValueError(
                        f"Integrity mismatch for {entry}: "
                        f"size {len(raw)} vs {fb['bytes']}, sha256 {actual_sha[:12]} vs {fb['sha256'][:12]}"
                    )
        return manifest

    raise ValueError(f"Unsupported verification target (expected directory or .zip): {target}")


def _validate_manifest_contract(manifest: dict[str, Any], source: str) -> None:
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{source}: unsupported schema_version={manifest.get('schema_version')}")
    inf = manifest.get("inference", {})
    steer_mode = str(inf.get("steer_mode", "")).lower()
    hybrid_mode = str(inf.get("hybrid_mode", "")).lower()
    if steer_mode == "mlp":
        raise ValueError(f"{source}: steer_mode='mlp' (Head A) is rejected by Word Gremlin")
    files = manifest.get("files", {})
    if "anchor" not in files:
        raise ValueError(f"{source}: voice_manifest.json missing required 'anchor'")
    if hybrid_mode in ("nudge-only", "dual-hybrid") and "head_b" not in files:
        raise ValueError(f"{source}: voice_manifest.json missing required 'head_b' for hybrid_mode='{hybrid_mode}'")


def pack_voice_folder(
    skin_id: str,
    anchor_src: Path,
    head_b_src: Path,
    out_dir: Path,
    tts_model: str = GOLDEN_MODEL,
    pace_master: str = "1.00x",
    tuning_path: Path | None = None,
    fallback_18m_src: Path | None = None,
    fallback_18m_tuning_path: Path | None = None,
    bundle_format: str = "dir",
) -> list[Path]:
    """Assemble and SHA-256 verify `<out_dir>/voice/` (and optional `<skin_id>-voice.zip`)."""
    skin_slug = validate_skin_id(skin_id)
    if tts_model not in MODEL_SPECS:
        raise ValueError(f"Unknown tts_model '{tts_model}'. Expected one of: {', '.join(MODEL_SPECS)}")
    if not anchor_src.is_file():
        raise FileNotFoundError(f"Missing anchor safetensors: {anchor_src}")
    if not head_b_src.is_file():
        raise FileNotFoundError(f"Missing head_b safetensors: {head_b_src}")

    spec = MODEL_SPECS[tts_model]
    tuning_map, tuning_source = load_tuning_map(tuning_path)

    out_root = out_dir.expanduser().resolve()
    pack_dir = out_root / "voice" if out_root.name.lower() != "voice" else out_root
    if pack_dir.exists():
        shutil.rmtree(pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)

    files_meta: dict[str, dict[str, Any]] = {}
    for key, src_path, dst_name in (
        ("anchor", anchor_src, "anchor.safetensors"),
        ("head_b", head_b_src, "head_b.safetensors"),
    ):
        dst_path = pack_dir / dst_name
        shutil.copy2(src_path, dst_path)
        files_meta[key] = {
            "filename": dst_name,
            "source_filename": src_path.name,
            "bytes": dst_path.stat().st_size,
            "sha256": sha256_file(dst_path),
        }

    fallback_18m_meta: dict[str, Any] | None = None
    if fallback_18m_src is not None:
        if not fallback_18m_src.is_file():
            raise FileNotFoundError(f"Fallback 18m-refl voice not found: {fallback_18m_src}")
        fb_dst_name = "voice_18m_refl.safetensors"
        fb_dst_path = pack_dir / fb_dst_name
        shutil.copy2(fallback_18m_src, fb_dst_path)
        fb_spec = MODEL_SPECS[GOLDEN_LITE_MODEL]
        fb_tuning = dict(FACTORY_LITE_TUNING)
        fb_tuning_src: str | None = None
        if fallback_18m_tuning_path is not None and fallback_18m_tuning_path.is_file():
            raw_fb = json.loads(fallback_18m_tuning_path.read_text(encoding="utf-8"))
            if isinstance(raw_fb.get("recommended"), dict):
                fb_tuning.update(raw_fb["recommended"])
                fb_tuning_src = fallback_18m_tuning_path.name
        fallback_18m_meta = {
            "mode": "single-emotion",
            "filename": fb_dst_name,
            "source_filename": fallback_18m_src.name,
            "bytes": fb_dst_path.stat().st_size,
            "sha256": sha256_file(fb_dst_path),
            "tts_model": {
                "label": fb_spec["label"],
                "model_slug": fb_spec["model_slug"],
                "emb_dim": fb_spec["emb_dim"],
                "model_repo": fb_spec["model_repo"],
                "model_file": fb_spec["model_file"],
                "model_rev": fb_spec["model_rev"],
                "tok_repo": fb_spec["tok_repo"],
                "tok_file": fb_spec["tok_file"],
                "tok_rev": fb_spec["tok_rev"],
            },
            "tuning_source": fb_tuning_src,
            "tuning": fb_tuning,
        }

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "skin_id": skin_slug,
        "source_profile": skin_slug,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pace_master": pace_master,
        "tts_model": {
            "label": spec["label"],
            "model_slug": spec["model_slug"],
            "emb_dim": spec["emb_dim"],
            "model_repo": spec["model_repo"],
            "model_file": spec["model_file"],
            "model_rev": spec["model_rev"],
            "tok_repo": spec["tok_repo"],
            "tok_file": spec["tok_file"],
            "tok_rev": spec["tok_rev"],
        },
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
        "emotion_axes": EMOTION_AXES,
        "tuning_source": tuning_source,
        "emotion_tuning": tuning_map,
        "files": files_meta,
    }
    if fallback_18m_meta is not None:
        manifest["fallback_18m"] = fallback_18m_meta

    manifest_path = pack_dir / "voice_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    outputs: list[Path] = []
    if bundle_format in ("dir", "both"):
        verify_voice_bundle(pack_dir)
        outputs.append(pack_dir)

    if bundle_format in ("zip", "both"):
        zip_path = pack_dir.parent / f"{skin_slug}-voice.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for item in sorted(pack_dir.iterdir()):
                zf.write(item, arcname=f"{skin_slug}/voice/{item.name}")
        verify_voice_bundle(zip_path)
        outputs.append(zip_path)
        if bundle_format == "zip":
            shutil.rmtree(pack_dir, ignore_errors=True)

    return outputs
