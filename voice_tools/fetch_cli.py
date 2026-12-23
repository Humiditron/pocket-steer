#!/usr/bin/env python3
"""CLI #2 (`voice-fetch`): Batch-generate raw emotional voice clips via Gemini API.

Reads a voice config JSON, dialog config JSON, and carriers config JSON, submits
50%-off Gemini v1beta Batch API jobs (or parallel realtime requests), audits every
returned WAV, and writes a portable `manifest.jsonl` ready for `voice-build`.

Voice ID resolution:
  1. `--voice-id <id>` CLI argument (highest priority)
  2. `"voice_id"` field inside `--voice-config` JSON
  Fails loudly if neither is provided.
"""

__all__ = [
    "DEFAULT_CARRIERS_CONFIG",
    "DEFAULT_CONFIG_DIR",
    "CarriersConfig",
    "DialogConfig",
    "TierStyle",
    "VoiceConfig",
    "build_all_jobs",
    "build_inline_requests",
    "build_parser",
    "extract_wav_bytes",
    "load_api_key",
    "load_json",
    "main",
    "poll_batch_until_done",
    "validate_configs",
    "write_manifest_from_disk",
]

import argparse
import base64
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from voice_tools.contracts import TIERS, TOOLKIT_ROOT, audit_wav

DEFAULT_CONFIG_DIR = TOOLKIT_ROOT / "configs"
DEFAULT_CARRIERS_CONFIG = DEFAULT_CONFIG_DIR / "carriers.json"

_WAV_HEADER_BYTES = 44
_SMALL_BUCKET_MAX = 4
_TERMINAL_STATES: frozenset[str] = frozenset(
    {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
        "SUCCEEDED",
        "FAILED",
        "CANCELLED",
        "EXPIRED",
    }
)
_SUCCEEDED_STATES: frozenset[str] = frozenset({"JOB_STATE_SUCCEEDED", "SUCCEEDED"})


class TierStyle(BaseModel):
    """Style and intensity specification for one emotion tier."""

    model_config = ConfigDict(extra="allow")

    intensity: int
    style: str


class VoiceConfig(BaseModel):
    """Pydantic boundary schema for `--voice-config` JSON files."""

    model_config = ConfigDict(extra="allow")

    model_id: str
    emotion_axes: list[str]
    styles: dict[str, dict[str, TierStyle]]
    voice_id: str | None = None
    theme_name: str | None = None
    default_temperature: float = 0.35
    seed: int = 42
    no_artifacts_guard: str = ""
    secondary_bleed: dict[str, dict[str, float]] = {}


class DialogConfig(BaseModel):
    """Pydantic boundary schema for `--dialog-config` JSON files."""

    model_config = ConfigDict(extra="allow")

    lines: dict[str, dict[str, list[str]]]


class CarriersConfig(BaseModel):
    """Pydantic boundary schema for `--carriers-config` JSON files."""

    model_config = ConfigDict(extra="allow")

    tiers: dict[str, list[str]]


class ActiveBatchJobState(BaseModel):
    """Pydantic schema for `active_batch_job.json` recovery files."""

    model_config = ConfigDict(extra="allow")

    batch_name: str
    voice_id: str
    model_id: str
    item_ids: list[str]


@dataclass(frozen=True, slots=True)
class FetchRuntime:
    """Active API client and run parameters for `voice-fetch` execution."""

    client: Any
    voice_id: str
    model_id: str
    theme_name: str
    temperature: float
    batch_size: int
    poll_sec: float
    workers: int
    manifest_path: Path
    active_job_path: Path


def load_json(path: Path) -> dict[str, Any]:
    """Load and parse a UTF-8 JSON file.

    Args:
        path: Path to the JSON file.

    Returns:
        Parsed JSON object dictionary.

    Raises:
        FileNotFoundError: If `path` does not exist.
    """
    if not path.is_file():
        msg = f"Config file not found: {path}"
        raise FileNotFoundError(msg)
    return json.loads(path.read_text(encoding="utf-8"))


def validate_configs(
    voice_cfg: dict[str, Any],
    dialog_cfg: dict[str, Any],
    carriers_cfg: dict[str, Any],
    *,
    cli_voice_id: str | None,
) -> str:
    """Validate all three JSON configs and return the resolved Google `voice_id`.

    Args:
        voice_cfg: Parsed `--voice-config` dictionary.
        dialog_cfg: Parsed `--dialog-config` dictionary.
        carriers_cfg: Parsed `--carriers-config` dictionary.
        cli_voice_id: Optional CLI `--voice-id` override.

    Returns:
        Non-empty stripped Google TTS voice identifier.

    Raises:
        ValueError: If any config fails schema or cross-reference validation.
    """
    try:
        parsed_voice = VoiceConfig.model_validate(voice_cfg)
        parsed_dialog = DialogConfig.model_validate(dialog_cfg)
        parsed_carriers = CarriersConfig.model_validate(carriers_cfg)
    except ValidationError as exc:
        msg = f"Config validation error: {exc.errors()[0]['msg']}"
        raise ValueError(msg) from exc

    resolved_voice_id = (cli_voice_id or parsed_voice.voice_id or "").strip()
    if not resolved_voice_id:
        msg = (
            "Missing Google voice ID: pass --voice-id <id> on the CLI "
            "or set 'voice_id' in --voice-config."
        )
        raise ValueError(msg)
    if not parsed_voice.model_id.strip():
        msg = "voice_config missing non-empty 'model_id' (e.g. 'gemini-3.8-flash-tts')"
        raise ValueError(msg)
    if not parsed_voice.emotion_axes:
        msg = "voice_config missing non-empty 'emotion_axes' list"
        raise ValueError(msg)

    _validate_config_cross_refs(parsed_voice, parsed_dialog, parsed_carriers)
    return resolved_voice_id


def _validate_bleed_axes(voice_cfg: VoiceConfig, axis_set: set[str]) -> None:
    """Verify every source and target axis in `secondary_bleed` is declared."""
    for emotion, bleed_map in voice_cfg.secondary_bleed.items():
        if emotion not in axis_set:
            msg = f"secondary_bleed has unknown emotion '{emotion}'"
            raise ValueError(msg)
        for target in bleed_map:
            if target not in axis_set:
                msg = f"secondary_bleed[{emotion}] has unknown target '{target}'"
                raise ValueError(msg)


def _validate_config_cross_refs(
    voice_cfg: VoiceConfig,
    dialog_cfg: DialogConfig,
    carriers_cfg: CarriersConfig,
) -> None:
    """Verify tier coverage, style/dialog alignment, and secondary bleed axes."""
    for tier in TIERS:
        if not carriers_cfg.tiers.get(tier):
            msg = f"carriers_config missing lines for tier '{tier}'"
            raise ValueError(msg)

    axis_set = set(voice_cfg.emotion_axes)
    for emotion in voice_cfg.emotion_axes:
        if emotion not in voice_cfg.styles:
            msg = f"voice_config missing styles for emotion '{emotion}'"
            raise ValueError(msg)
        if emotion not in dialog_cfg.lines:
            msg = f"dialog_config missing lines for emotion '{emotion}'"
            raise ValueError(msg)
        for tier in TIERS:
            if tier not in voice_cfg.styles[emotion]:
                msg = f"voice_config missing intensity/style for {emotion}.{tier}"
                raise ValueError(msg)
            if not dialog_cfg.lines[emotion].get(tier):
                msg = f"dialog_config missing lines for {emotion}.{tier}"
                raise ValueError(msg)
    _validate_bleed_axes(voice_cfg, axis_set)


def load_api_key(key_file: Path | None, direct_key: str | None) -> str:
    """Load Gemini API key from explicit flag or local key file (never env vars).

    Args:
        key_file: Optional path to a local API key text file.
        direct_key: Optional API key string passed via `--api-key`.

    Returns:
        Stripped API key token.

    Raises:
        ValueError: If no non-empty API key is found.
    """
    if direct_key is not None:
        token = direct_key.strip()
        if not token:
            msg = "--api-key was provided but is empty."
            raise ValueError(msg)
        return token

    candidates = (
        [key_file]
        if key_file is not None
        else [
            Path.cwd() / "gemini_api_key.txt",
            Path.cwd() / "gemini-api-key.txt",
            TOOLKIT_ROOT / "gemini_api_key.txt",
            TOOLKIT_ROOT / "gemini-api-key.txt",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                token = line.strip()
                if token and not token.startswith("#"):
                    return token
            msg = f"API key file is empty: {candidate}"
            raise ValueError(msg)

    msg = (
        "No Gemini API key found. Pass --key-file <path> / --api-key <key>, "
        f"or place gemini_api_key.txt in {Path.cwd()} or {TOOLKIT_ROOT}."
    )
    raise ValueError(msg)


def _select_bucket_lines(
    unique_lines: list[str],
    carriers: list[str],
    per_bucket: int,
) -> tuple[list[str], list[str]]:
    """Select expressive dialog lines and neutral carrier lines for one bucket."""
    if per_bucket <= 1:
        return list(unique_lines[:1]), []
    if per_bucket <= _SMALL_BUCKET_MAX:
        n_car = 1
    else:
        n_car = min(len(carriers), max(1, per_bucket // 5 + 1))
    n_exp = min(len(unique_lines), per_bucket - n_car)
    return list(unique_lines[:n_exp]), list(carriers[:n_car])


def _compute_emotion_vec(
    axes: list[str],
    emotion_idx: int,
    primary_val: int,
    *,
    bleed_cfg: dict[str, dict[str, float]],
    rng: random.Random,
) -> list[int]:
    """Build a 255-scale emotion vector with optional secondary bleed and jitter."""
    emotion = axes[emotion_idx]
    axis_index = {axis: idx for idx, axis in enumerate(axes)}
    vec = [0] * len(axes)
    vec[emotion_idx] = primary_val
    if emotion == "neutral":
        return vec
    for sec_emotion, ratio in bleed_cfg.get(emotion, {}).items():
        sec_idx = axis_index[sec_emotion]
        jitter = rng.randint(-5, 5)
        vec[sec_idx] = max(0, min(255, round(primary_val * ratio) + jitter))
    vec[0] = max(0, min(255, round((255 - primary_val) * 0.65)))
    return vec


def build_all_jobs(
    out_dir: Path,
    per_bucket: int,
    *,
    voice_cfg: dict[str, Any],
    dialog_cfg: dict[str, Any],
    carriers_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Expand voice, dialog, and carrier configs into deterministic fetch jobs.

    Args:
        out_dir: Output directory where generated WAVs will be stored.
        per_bucket: Number of clips to generate per `(emotion, tier)` bucket.
        voice_cfg: Validated voice config dictionary.
        dialog_cfg: Validated dialog config dictionary.
        carriers_cfg: Validated carriers config dictionary.

    Returns:
        Ordered list of clip job dictionaries.
    """
    axes = voice_cfg["emotion_axes"]
    bleed_cfg = voice_cfg.get("secondary_bleed", {})
    guard = str(voice_cfg.get("no_artifacts_guard", "")).strip()
    rng = random.Random(int(voice_cfg.get("seed", 42)))

    jobs: list[dict[str, Any]] = []
    for emotion_idx, emotion in enumerate(axes):
        for tier_name in TIERS:
            tier_style = voice_cfg["styles"][emotion][tier_name]
            base_intensity = int(tier_style["intensity"])
            style = str(tier_style["style"])
            full_style = f"{style}; {guard}" if guard else style
            selected_unique, selected_carriers = _select_bucket_lines(
                dialog_cfg["lines"][emotion][tier_name],
                carriers_cfg["tiers"][tier_name],
                per_bucket,
            )
            for line_idx, text in enumerate(selected_unique + selected_carriers):
                primary_val = max(20, min(255, base_intensity + rng.randint(-6, 6)))
                vec = _compute_emotion_vec(
                    axes, emotion_idx, primary_val, bleed_cfg=bleed_cfg, rng=rng
                )
                sample_id = f"{emotion}_{tier_name}_{line_idx:02d}"
                filename = f"{sample_id}.wav"
                jobs.append(
                    {
                        "id": sample_id,
                        "wav_path": filename,
                        "_abs_wav_path": str(out_dir / filename),
                        "emotion": emotion,
                        "tier": tier_name,
                        "is_carrier": line_idx >= len(selected_unique),
                        "primary_intensity": primary_val,
                        "style": full_style,
                        "text": text,
                        "emotion_vec_255": vec,
                    }
                )
    return jobs


def build_inline_requests(
    items: list[dict[str, Any]],
    voice_id: str,
    temperature: float,
) -> list[dict[str, Any]]:
    """Build Gemini v1beta inline TTS request payloads for a list of job items.

    Args:
        items: Job dictionaries containing `text` and `style`.
        voice_id: Google TTS voice identifier.
        temperature: Sampling temperature.

    Returns:
        List of request dictionaries suitable for `generate_content` or Batch API.
    """
    return [
        {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": item["text"],
                            "speech_metadata": {"style": item["style"]},
                        }
                    ],
                }
            ],
            "config": {
                "temperature": temperature,
                "response_modalities": ["AUDIO"],
                "speech_config": {"voice_config": {"voice": voice_id}},
            },
        }
        for item in items
    ]


def extract_wav_bytes(raw_resp: Any) -> bytes | None:
    """Extract a valid RIFF WAV payload from a Gemini API response object.

    Args:
        raw_resp: Response object returned by Gemini realtime or batch API.

    Returns:
        Decoded RIFF WAV bytes if present and larger than 44 bytes, else `None`.
    """
    for cand in getattr(raw_resp, "candidates", None) or []:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            inline = getattr(part, "inline_data", None)
            raw_data = getattr(inline, "data", None) if inline else None
            if (
                isinstance(raw_data, bytes)
                and raw_data[:4] == b"RIFF"
                and len(raw_data) > _WAV_HEADER_BYTES
            ):
                return raw_data
            if isinstance(raw_data, str) and raw_data:
                padded = raw_data.strip()
                padded += "=" * (-len(padded) % 4)
                decoded = base64.b64decode(padded)
                if decoded[:4] == b"RIFF" and len(decoded) > _WAV_HEADER_BYTES:
                    return decoded
    return None


def write_manifest_from_disk(
    all_jobs: list[dict[str, Any]],
    manifest_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Audit all expected WAVs on disk and rewrite `manifest.jsonl` for valid clips.

    Args:
        all_jobs: Complete list of planned clip jobs.
        manifest_path: Destination `manifest.jsonl` path.

    Returns:
        Tuple of ``(valid_records, failed_summaries)``.
    """
    valid_jobs: list[dict[str, Any]] = []
    failed_jobs: list[dict[str, Any]] = []
    for item in all_jobs:
        wav_file = Path(item["_abs_wav_path"])
        ok, detail = audit_wav(wav_file)
        if ok:
            valid_jobs.append({k: v for k, v in item.items() if not k.startswith("_")})
        else:
            failed_jobs.append({"id": item["id"], "reason": detail})
    with manifest_path.open("w", encoding="utf-8") as handle:
        for rec in valid_jobs:
            handle.write(json.dumps(rec) + "\n")
    return valid_jobs, failed_jobs


_HTTP_TOO_MANY_REQUESTS = 429
_HTTP_SERVER_ERROR_MIN = 500


def _is_retryable_poll_error(exc: Exception) -> bool:
    """Return True only for transient network or HTTP 429/5xx polling errors."""
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return (
        isinstance(code, int)
        and not isinstance(code, bool)
        and (code == _HTTP_TOO_MANY_REQUESTS or code >= _HTTP_SERVER_ERROR_MIN)
    )


def poll_batch_until_done(
    client: Any,
    batch_name: str,
    poll_sec: float,
    *,
    max_retries: int = 5,
    timeout_s: float = 3600.0,
) -> tuple[Any, str]:
    """Poll a Gemini Batch API job until it reaches a terminal state.

    Args:
        client: Authenticated `google.genai.Client`.
        batch_name: Resource name of the batch job (`batches/...`).
        poll_sec: Base polling interval in seconds.
        max_retries: Consecutive transient polling errors allowed before failing.
        timeout_s: Maximum total wall-clock seconds to wait before timing out.

    Returns:
        Tuple of ``(batch_object, terminal_state_name)``.

    Raises:
        RuntimeError: If consecutive transient polling errors exceed `max_retries`.
        TimeoutError: If `timeout_s` elapses before reaching a terminal state.
    """
    deadline = time.monotonic() + timeout_s
    last_state = "UNKNOWN"
    consecutive_errors = 0
    while True:
        if time.monotonic() >= deadline:
            msg = (
                f"Polling {batch_name} timed out after {timeout_s:.1f}s "
                f"(last state: {last_state})"
            )
            raise TimeoutError(msg)
        try:
            batch = client.batches.get(name=batch_name)
        except Exception as exc:
            if not _is_retryable_poll_error(exc):
                raise
            consecutive_errors += 1
            if consecutive_errors > max_retries:
                msg = (
                    f"Polling {batch_name} failed after {max_retries} "
                    f"consecutive errors: {exc}"
                )
                raise RuntimeError(msg) from exc
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                msg = (
                    f"Polling {batch_name} timed out after {timeout_s:.1f}s "
                    f"(last state: {last_state})"
                )
                raise TimeoutError(msg) from exc
            backoff = min(60.0, poll_sec * (2 ** (consecutive_errors - 1)), remaining)
            print(
                f"[WARN] Poll error ({consecutive_errors}/{max_retries}): "
                f"{exc}; retrying in {backoff:.1f}s"
            )
            time.sleep(backoff)
            continue
        else:
            consecutive_errors = 0

        last_state = str(getattr(batch.state, "name", batch.state))
        print(f"Batch state: {last_state}")
        if last_state in _TERMINAL_STATES:
            return batch, last_state
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            msg = (
                f"Polling {batch_name} timed out after {timeout_s:.1f}s "
                f"(last state: {last_state})"
            )
            raise TimeoutError(msg)
        time.sleep(min(poll_sec, remaining))


def _process_completed_batch(
    batch_obj: Any,
    chunk_jobs: list[dict[str, Any]],
) -> tuple[int, int]:
    """Save and audit every WAV returned in a completed Gemini Batch response."""
    inlined_responses = (
        getattr(getattr(batch_obj, "dest", None), "inlined_responses", None) or []
    )
    saved_n = 0
    failed_n = 0
    for idx, item in enumerate(chunk_jobs):
        if idx >= len(inlined_responses):
            print(f"[FAIL] {item['id']} missing response index {idx}")
            failed_n += 1
            continue
        entry = inlined_responses[idx]
        err = getattr(entry, "error", None)
        if err:
            print(f"[FAIL] {item['id']} API error: {err}")
            failed_n += 1
            continue
        wav_bytes = extract_wav_bytes(getattr(entry, "response", None))
        if not wav_bytes:
            print(f"[FAIL] {item['id']} returned no valid RIFF WAV payload")
            failed_n += 1
            continue
        wav_path = Path(item["_abs_wav_path"])
        wav_path.write_bytes(wav_bytes)
        ok, detail = audit_wav(wav_path)
        if ok:
            saved_n += 1
        else:
            wav_path.unlink(missing_ok=True)
            print(f"[FAIL] {item['id']} failed WAV audit: {detail}")
            failed_n += 1
    return saved_n, failed_n


def _run_resume_job(
    rt: FetchRuntime,
    resume_job: str,
    all_jobs: list[dict[str, Any]],
    *,
    t0: float,
) -> int:
    """Resume polling and harvesting an existing Gemini Batch API job."""
    if not rt.active_job_path.is_file():
        msg = (
            f"Cannot resume '{resume_job}': "
            f"missing job mapping file '{rt.active_job_path}'"
        )
        raise FileNotFoundError(msg)
    jobs_by_id = {j["id"]: j for j in all_jobs}
    try:
        saved_meta = ActiveBatchJobState.model_validate_json(
            rt.active_job_path.read_text(encoding="utf-8")
        )
    except ValidationError as exc:
        msg = f"Invalid active batch job file {rt.active_job_path}: {exc.errors()[0]['msg']}"
        raise ValueError(msg) from exc
    chunk_jobs = [jobs_by_id[cid] for cid in saved_meta.item_ids if cid in jobs_by_id]
    print(f"Resuming batch job {resume_job} ({len(chunk_jobs)} clips)...")
    batch, state_str = poll_batch_until_done(rt.client, resume_job, rt.poll_sec)
    if state_str not in _SUCCEEDED_STATES:
        msg = (
            f"Resumed batch job ended in state {state_str}: "
            f"{getattr(batch, 'error', None)}"
        )
        raise RuntimeError(msg)
    saved_n, failed_n = _process_completed_batch(batch, chunk_jobs)
    rt.active_job_path.unlink(missing_ok=True)
    valid_jobs, failed_jobs = write_manifest_from_disk(all_jobs, rt.manifest_path)
    print(
        f"\nRESUME DONE in {time.time() - t0:.1f}s | saved={saved_n} failed={failed_n} | "
        f"manifest_valid={len(valid_jobs)}/{len(all_jobs)} -> {rt.manifest_path}"
    )
    return 0 if not failed_jobs else 1


def _run_realtime_mode(
    rt: FetchRuntime,
    submit_jobs: list[dict[str, Any]],
) -> tuple[int, int]:
    """Generate clips via parallel realtime `generate_content` calls."""
    print(
        f"Generating {len(submit_jobs)} clips via realtime API "
        f"(voice_id={rt.voice_id}, model={rt.model_id}, workers={rt.workers})..."
    )

    def _fetch_one(item: dict[str, Any]) -> tuple[str, bool, str]:
        req = build_inline_requests([item], rt.voice_id, rt.temperature)[0]
        resp = rt.client.models.generate_content(
            model=rt.model_id,
            contents=req["contents"],
            config=req["config"],
        )
        wav_bytes = extract_wav_bytes(resp)
        if not wav_bytes:
            return item["id"], False, "no_wav_payload"
        wav_path = Path(item["_abs_wav_path"])
        wav_path.write_bytes(wav_bytes)
        ok, detail = audit_wav(wav_path)
        if not ok:
            wav_path.unlink(missing_ok=True)
        return item["id"], ok, detail

    saved_n = 0
    failed_n = 0
    with ThreadPoolExecutor(max_workers=max(1, rt.workers)) as pool:
        futs = [pool.submit(_fetch_one, item) for item in submit_jobs]
        for idx, fut in enumerate(as_completed(futs), start=1):
            cid, ok, detail = fut.result()
            if ok:
                saved_n += 1
            else:
                failed_n += 1
                print(f"[FAIL] {cid}: {detail}")
            if idx % 10 == 0 or idx == len(submit_jobs):
                print(
                    f"Progress: {idx}/{len(submit_jobs)} "
                    f"(saved={saved_n}, failed={failed_n})"
                )
    return saved_n, failed_n


def _run_batch_mode(
    rt: FetchRuntime,
    submit_jobs: list[dict[str, Any]],
    all_jobs: list[dict[str, Any]],
) -> tuple[int, int]:
    """Submit chunked Gemini v1beta Batch API jobs and audit returned WAVs."""
    chunks = [
        submit_jobs[i : i + rt.batch_size]
        for i in range(0, len(submit_jobs), rt.batch_size)
    ]
    total_saved = 0
    total_failed = 0
    for c_idx, chunk in enumerate(chunks, start=1):
        print(
            f"\n=== Batch chunk {c_idx}/{len(chunks)}: {len(chunk)} clips "
            f"(voice_id={rt.voice_id}, model={rt.model_id}, temp={rt.temperature}) ==="
        )
        inlined_reqs = build_inline_requests(chunk, rt.voice_id, rt.temperature)
        batch_job = rt.client.batches.create(
            model=rt.model_id,
            src=inlined_reqs,
            config={"display_name": f"voice-fetch-{rt.theme_name}-c{c_idx}"},
        )
        batch_name = str(batch_job.name)
        rt.active_job_path.write_text(
            json.dumps(
                {
                    "batch_name": batch_name,
                    "voice_id": rt.voice_id,
                    "model_id": rt.model_id,
                    "item_ids": [j["id"] for j in chunk],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Submitted {batch_name} (saved recovery map -> {rt.active_job_path})")
        batch_done, state_str = poll_batch_until_done(
            rt.client, batch_name, rt.poll_sec
        )
        if state_str not in _SUCCEEDED_STATES:
            msg = (
                f"Batch {batch_name} ended in state {state_str}: "
                f"{getattr(batch_done, 'error', None)}"
            )
            raise RuntimeError(msg)
        s_n, f_n = _process_completed_batch(batch_done, chunk)
        total_saved += s_n
        total_failed += f_n
        rt.active_job_path.unlink(missing_ok=True)
        write_manifest_from_disk(all_jobs, rt.manifest_path)
        print(f"Chunk {c_idx}/{len(chunks)} complete: saved={s_n}, failed={f_n}")
    return total_saved, total_failed


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for `voice-fetch`.

    Returns:
        Configured `argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        prog="voice-fetch",
        description="Batch-generate raw 11-axis voice WAVs + portable manifest.jsonl via the Google Gemini API.",
    )
    parser.add_argument(
        "--voice-config", type=Path, required=True, help="Voice/style JSON config path"
    )
    parser.add_argument(
        "--dialog-config",
        type=Path,
        required=True,
        help="Dialog lines JSON config path",
    )
    parser.add_argument(
        "--carriers-config",
        type=Path,
        default=DEFAULT_CARRIERS_CONFIG,
        help=f"Neutral carriers JSON config (default: {DEFAULT_CARRIERS_CONFIG})",
    )
    parser.add_argument(
        "--voice-id",
        type=str,
        default=None,
        help="Google TTS voice ID override (overrides 'voice_id' in --voice-config)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output folder for raw WAVs + manifest.jsonl",
    )
    parser.add_argument(
        "--key-file", type=Path, default=None, help="Path to Gemini API key file"
    )
    parser.add_argument(
        "--api-key", type=str, default=None, help="Direct Gemini API key string"
    )
    parser.add_argument(
        "--per-bucket",
        type=int,
        default=5,
        help="Clips per bucket (3=99, 5=165, 10=330; default: 5)",
    )
    parser.add_argument(
        "--max-clips",
        type=int,
        default=165,
        help="Max remaining clips to generate this run (default: 165)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=95,
        help="Max inline requests per Batch API job (1..=99; default: 95)",
    )
    parser.add_argument(
        "--mode",
        choices=("batch", "realtime"),
        default="batch",
        help="API mode: batch (50%% off, default) or realtime (parallel generate_content)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel threads for --mode realtime (default: 4)",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=None,
        help="Override temperature from voice config",
    )
    parser.add_argument(
        "--poll-sec",
        type=float,
        default=10.0,
        help="Batch polling interval in seconds (default: 10.0)",
    )
    parser.add_argument(
        "--resume-job",
        type=str,
        default=None,
        help="Resume an existing Batch API job (batches/...)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configs and print job plan without calling API",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the `voice-fetch` CLI.

    Args:
        argv: Optional argument list; defaults to `sys.argv[1:]`.

    Returns:
        Process exit code (`0` when all planned clips are valid on disk, else `1`).
    """
    args = build_parser().parse_args(argv)
    batch_size = max(1, min(99, args.batch_size))
    voice_cfg = load_json(args.voice_config)
    dialog_cfg = load_json(args.dialog_config)
    carriers_cfg = load_json(args.carriers_config)
    voice_id = validate_configs(
        voice_cfg, dialog_cfg, carriers_cfg, cli_voice_id=args.voice_id
    )

    theme_name = str(voice_cfg.get("theme_name", args.out.name))
    model_id = str(voice_cfg["model_id"])
    temperature = (
        float(voice_cfg.get("default_temperature", 0.35))
        if args.temp is None
        else args.temp
    )
    out_dir = args.out.expanduser().resolve()

    all_jobs = build_all_jobs(
        out_dir,
        args.per_bucket,
        voice_cfg=voice_cfg,
        dialog_cfg=dialog_cfg,
        carriers_cfg=carriers_cfg,
    )
    remaining_jobs = [j for j in all_jobs if not audit_wav(Path(j["_abs_wav_path"]))[0]]
    existing_count = len(all_jobs) - len(remaining_jobs)
    carrier_count = sum(1 for j in all_jobs if j["is_carrier"])
    to_submit = min(len(remaining_jobs), max(0, args.max_clips))
    n_chunks = math.ceil(to_submit / batch_size) if to_submit else 0

    if args.dry_run:
        print(
            f"[DRY-RUN] mode={args.mode} theme={theme_name} voice_id={voice_id} "
            f"model={model_id} temp={temperature} out={out_dir} | "
            f"total={len(all_jobs)} (carriers={carrier_count}) | "
            f"valid_on_disk={existing_count} | to_submit={to_submit} "
            f"({n_chunks} chunk(s) of <= {batch_size})"
        )
        return 0

    from google import genai

    out_dir.mkdir(parents=True, exist_ok=True)
    api_key = load_api_key(args.key_file, args.api_key)
    rt = FetchRuntime(
        client=genai.Client(api_key=api_key, http_options={"api_version": "v1beta"}),
        voice_id=voice_id,
        model_id=model_id,
        theme_name=theme_name,
        temperature=temperature,
        batch_size=batch_size,
        poll_sec=args.poll_sec,
        workers=args.workers,
        manifest_path=out_dir / "manifest.jsonl",
        active_job_path=out_dir / "active_batch_job.json",
    )
    t0 = time.time()

    if args.resume_job:
        return _run_resume_job(rt, args.resume_job, all_jobs, t0=t0)

    submit_jobs = remaining_jobs[:to_submit]
    if not submit_jobs:
        valid_jobs, _ = write_manifest_from_disk(all_jobs, rt.manifest_path)
        print(
            f"All {len(valid_jobs)}/{len(all_jobs)} clips already valid on disk. "
            f"Refreshed {rt.manifest_path}."
        )
        return 0

    if args.mode == "realtime":
        total_saved, total_failed = _run_realtime_mode(rt, submit_jobs)
    else:
        total_saved, total_failed = _run_batch_mode(rt, submit_jobs, all_jobs)

    valid_jobs, failed_jobs = write_manifest_from_disk(all_jobs, rt.manifest_path)
    print(
        f"\nDONE in {time.time() - t0:.1f}s | newly_saved={total_saved} "
        f"failed={total_failed} | manifest_valid={len(valid_jobs)}/{len(all_jobs)} "
        f"-> {rt.manifest_path}"
    )
    if failed_jobs:
        print(
            f"[WARN] {len(failed_jobs)} clip(s) missing/invalid. "
            "Re-run the same command to fill only gaps."
        )
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
