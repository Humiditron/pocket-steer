#!/usr/bin/env python3
"""CLI #2 (`voice-fetch`): Batch-generate raw emotional voice clips over the Google Gemini API.

Reads a voice config JSON, dialog config JSON, and carriers config JSON, submits
50%-off Gemini v1beta Batch API jobs (or parallel realtime requests), audits every
returned WAV, and writes a portable `manifest.jsonl` ready for `voice-build`.

Voice ID resolution:
  1. `--voice-id <id>` CLI argument (highest priority)
  2. `"voice_id"` field inside `--voice-config` JSON
  Fails loudly if neither is provided.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

from voice_tools.contracts import TIERS, TOOLKIT_ROOT, audit_wav

DEFAULT_CONFIG_DIR = TOOLKIT_ROOT / "configs"
DEFAULT_CARRIERS_CONFIG = DEFAULT_CONFIG_DIR / "carriers.json"


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_configs(
    voice_cfg: dict[str, Any],
    dialog_cfg: dict[str, Any],
    carriers_cfg: dict[str, Any],
    cli_voice_id: str | None,
) -> str:
    """Validate all three JSON configs and return the resolved Google voice_id."""
    resolved_voice_id = (cli_voice_id or str(voice_cfg.get("voice_id") or "")).strip()
    if not resolved_voice_id:
        raise ValueError(
            "Missing Google voice ID: pass --voice-id <id> on the CLI or set 'voice_id' in --voice-config."
        )

    if not str(voice_cfg.get("model_id") or "").strip():
        raise ValueError("voice_config missing non-empty 'model_id' (e.g. 'gemini-3.8-flash-tts')")

    axes = voice_cfg.get("emotion_axes")
    if not isinstance(axes, list) or not axes:
        raise ValueError("voice_config missing non-empty 'emotion_axes' list")

    axis_set = set(axes)
    styles = voice_cfg.get("styles", {})
    lines = dialog_cfg.get("lines", {})
    carriers = carriers_cfg.get("tiers", {})

    for tier in TIERS:
        if not carriers.get(tier):
            raise ValueError(f"carriers_config missing lines for tier '{tier}'")

    for emotion in axes:
        if emotion not in styles:
            raise ValueError(f"voice_config missing styles for emotion '{emotion}'")
        if emotion not in lines:
            raise ValueError(f"dialog_config missing lines for emotion '{emotion}'")
        for tier in TIERS:
            tier_style = styles[emotion].get(tier)
            if not isinstance(tier_style, dict) or "intensity" not in tier_style or "style" not in tier_style:
                raise ValueError(f"voice_config missing intensity/style for {emotion}.{tier}")
            tier_lines = lines[emotion].get(tier)
            if not isinstance(tier_lines, list) or not tier_lines:
                raise ValueError(f"dialog_config missing lines for {emotion}.{tier}")

    for emotion, bleed_map in voice_cfg.get("secondary_bleed", {}).items():
        if emotion not in axis_set:
            raise ValueError(f"secondary_bleed has unknown emotion '{emotion}'")
        for target in bleed_map:
            if target not in axis_set:
                raise ValueError(f"secondary_bleed[{emotion}] has unknown target '{target}'")

    return resolved_voice_id


def load_api_key(key_file: Path | None, direct_key: str | None) -> str:
    """Load Gemini API key strictly from explicit flag or local key file (never env vars)."""
    if direct_key:
        token = direct_key.strip()
        if not token:
            raise ValueError("--api-key was provided but is empty.")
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
            raise ValueError(f"API key file is empty: {candidate}")

    raise ValueError(
        "No Gemini API key found. Pass --key-file <path> / --api-key <key>, "
        f"or place gemini_api_key.txt in {Path.cwd()} or {TOOLKIT_ROOT}."
    )


def build_all_jobs(
    out_dir: Path,
    per_bucket: int,
    voice_cfg: dict[str, Any],
    dialog_cfg: dict[str, Any],
    carriers_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    axes = voice_cfg["emotion_axes"]
    axis_index = {axis: idx for idx, axis in enumerate(axes)}
    bleed_cfg = voice_cfg.get("secondary_bleed", {})
    guard = str(voice_cfg.get("no_artifacts_guard", "")).strip()
    rng = random.Random(int(voice_cfg.get("seed", 42)))

    jobs: list[dict[str, Any]] = []
    for emotion_idx, emotion in enumerate(axes):
        for tier_name in TIERS:
            tier_style = voice_cfg["styles"][emotion][tier_name]
            base_intensity = int(tier_style["intensity"])
            style = str(tier_style["style"])
            unique_lines = dialog_cfg["lines"][emotion][tier_name]
            carriers = carriers_cfg["tiers"][tier_name]

            if per_bucket <= 1:
                selected_unique = list(unique_lines[:1])
                selected_carriers: list[str] = []
            elif per_bucket <= 4:
                n_car = 1
                n_exp = min(len(unique_lines), per_bucket - n_car)
                selected_unique = list(unique_lines[:n_exp])
                selected_carriers = list(carriers[:n_car])
            else:
                n_car = min(len(carriers), max(1, per_bucket // 5 + 1))
                n_exp = min(len(unique_lines), per_bucket - n_car)
                selected_unique = list(unique_lines[:n_exp])
                selected_carriers = list(carriers[:n_car])

            all_lines = selected_unique + selected_carriers
            full_style = f"{style}; {guard}" if guard else style

            for line_idx, text in enumerate(all_lines):
                primary_val = max(20, min(255, base_intensity + rng.randint(-6, 6)))
                vec = [0] * len(axes)
                vec[emotion_idx] = primary_val
                for sec_emotion, ratio in bleed_cfg.get(emotion, {}).items():
                    if emotion == "neutral":
                        continue
                    sec_idx = axis_index[sec_emotion]
                    jitter = rng.randint(-5, 5)
                    vec[sec_idx] = max(0, min(255, int(round(primary_val * ratio)) + jitter))
                if emotion != "neutral":
                    vec[0] = max(0, min(255, int(round((255 - primary_val) * 0.65))))

                sample_id = f"{emotion}_{tier_name}_{line_idx:02d}"
                filename = f"{sample_id}.wav"
                jobs.append(
                    {
                        "id": sample_id,
                        "wav_path": filename,  # Portable relative path inside out_dir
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


def build_inline_requests(items: list[dict[str, Any]], voice_id: str, temperature: float) -> list[dict[str, Any]]:
    return [
        {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": item["text"], "speech_metadata": {"style": item["style"]}}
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
    for cand in getattr(raw_resp, "candidates", None) or []:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            inline = getattr(part, "inline_data", None)
            raw_data = getattr(inline, "data", None) if inline else None
            if isinstance(raw_data, bytes) and raw_data[:4] == b"RIFF" and len(raw_data) > 44:
                return raw_data
            if isinstance(raw_data, str) and raw_data:
                s = raw_data.strip()
                s += "=" * (-len(s) % 4)
                decoded = base64.b64decode(s)
                if decoded[:4] == b"RIFF" and len(decoded) > 44:
                    return decoded
    return None


def write_manifest_from_disk(
    all_jobs: list[dict[str, Any]],
    manifest_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    valid_jobs: list[dict[str, Any]] = []
    failed_jobs: list[dict[str, Any]] = []
    for item in all_jobs:
        wav_file = Path(item["_abs_wav_path"])
        ok, detail = audit_wav(wav_file)
        if ok:
            record = {k: v for k, v in item.items() if not k.startswith("_")}
            valid_jobs.append(record)
        else:
            failed_jobs.append({"id": item["id"], "reason": detail})
    with manifest_path.open("w", encoding="utf-8") as f:
        for rec in valid_jobs:
            f.write(json.dumps(rec) + "\n")
    return valid_jobs, failed_jobs


def poll_batch_until_done(client: Any, batch_name: str, poll_sec: float, max_retries: int = 5):
    terminal_states = {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
        "SUCCEEDED",
        "FAILED",
        "CANCELLED",
        "EXPIRED",
    }
    consecutive_errors = 0
    while True:
        try:
            batch = client.batches.get(name=batch_name)
            consecutive_errors = 0
        except Exception as exc:
            consecutive_errors += 1
            if consecutive_errors > max_retries:
                raise RuntimeError(
                    f"Polling {batch_name} failed after {max_retries} consecutive errors: {exc}"
                ) from exc
            backoff = min(60.0, poll_sec * (2 ** (consecutive_errors - 1)))
            print(f"[WARN] Poll error ({consecutive_errors}/{max_retries}): {exc}; retrying in {backoff:.1f}s")
            time.sleep(backoff)
            continue

        state_str = str(getattr(batch.state, "name", batch.state))
        print(f"Batch state: {state_str}")
        if state_str in terminal_states:
            return batch, state_str
        time.sleep(poll_sec)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-fetch",
        description="Batch-generate raw 11-axis voice WAVs + portable manifest.jsonl via the Google Gemini API.",
    )
    parser.add_argument("--voice-config", type=Path, required=True, help="Voice/style JSON config path")
    parser.add_argument("--dialog-config", type=Path, required=True, help="Dialog lines JSON config path")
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
    parser.add_argument("--out", type=Path, required=True, help="Output folder for raw WAVs + manifest.jsonl")
    parser.add_argument("--key-file", type=Path, default=None, help="Path to Gemini API key file")
    parser.add_argument("--api-key", type=str, default=None, help="Direct Gemini API key string")
    parser.add_argument("--per-bucket", type=int, default=5, help="Clips per bucket (3=99, 5=165, 10=330; default: 5)")
    parser.add_argument("--max-clips", type=int, default=165, help="Max remaining clips to generate this run (default: 165)")
    parser.add_argument("--batch-size", type=int, default=95, help="Max inline requests per Batch API job (1..=99; default: 95)")
    parser.add_argument(
        "--mode",
        choices=("batch", "realtime"),
        default="batch",
        help="API mode: batch (50%% off, default) or realtime (parallel generate_content)",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel threads for --mode realtime (default: 4)")
    parser.add_argument("--temp", type=float, default=None, help="Override temperature from voice config")
    parser.add_argument("--poll-sec", type=float, default=10.0, help="Batch polling interval in seconds (default: 10.0)")
    parser.add_argument("--resume-job", type=str, default=None, help="Resume an existing Batch API job (batches/...)")
    parser.add_argument("--dry-run", action="store_true", help="Validate configs and print job plan without calling API")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    batch_size = max(1, min(99, args.batch_size))
    voice_cfg = load_json(args.voice_config)
    dialog_cfg = load_json(args.dialog_config)
    carriers_cfg = load_json(args.carriers_config)
    voice_id = validate_configs(voice_cfg, dialog_cfg, carriers_cfg, args.voice_id)

    theme_name = str(voice_cfg.get("theme_name", args.out.name))
    model_id = str(voice_cfg["model_id"])
    temperature = float(voice_cfg.get("default_temperature", 0.35)) if args.temp is None else args.temp
    out_dir = args.out.expanduser().resolve()

    all_jobs = build_all_jobs(out_dir, args.per_bucket, voice_cfg, dialog_cfg, carriers_cfg)
    remaining_jobs = [j for j in all_jobs if not audit_wav(Path(j["_abs_wav_path"]))[0]]
    existing_count = len(all_jobs) - len(remaining_jobs)
    carrier_count = sum(1 for j in all_jobs if j["is_carrier"])
    to_submit = min(len(remaining_jobs), max(0, args.max_clips))
    n_chunks = math.ceil(to_submit / batch_size) if to_submit else 0

    if args.dry_run:
        print(
            f"[DRY-RUN] mode={args.mode} theme={theme_name} voice_id={voice_id} model={model_id} "
            f"temp={temperature} out={out_dir} | total={len(all_jobs)} (carriers={carrier_count}) | "
            f"valid_on_disk={existing_count} | to_submit={to_submit} ({n_chunks} chunk(s) of <= {batch_size})"
        )
        return 0

    from google import genai

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    active_job_path = out_dir / "active_batch_job.json"

    api_key = load_api_key(args.key_file, args.api_key)
    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    jobs_by_id = {j["id"]: j for j in all_jobs}

    t0 = time.time()
    total_newly_saved = 0
    total_failed = 0

    def process_completed_batch(batch_obj: Any, chunk_jobs: list[dict[str, Any]]) -> tuple[int, int]:
        inlined_responses = getattr(getattr(batch_obj, "dest", None), "inlined_responses", None) or []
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
            raw_resp = getattr(entry, "response", None)
            wav_bytes = extract_wav_bytes(raw_resp)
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

    # 1. Optional resume of an existing batch job
    if args.resume_job:
        if not active_job_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume '{args.resume_job}': missing job mapping file '{active_job_path}'"
            )
        saved_meta = json.loads(active_job_path.read_text(encoding="utf-8"))
        chunk_ids = saved_meta.get("item_ids", [])
        chunk_jobs = [jobs_by_id[cid] for cid in chunk_ids if cid in jobs_by_id]
        print(f"Resuming batch job {args.resume_job} ({len(chunk_jobs)} clips)...")
        batch, state_str = poll_batch_until_done(client, args.resume_job, args.poll_sec)
        if state_str not in ("JOB_STATE_SUCCEEDED", "SUCCEEDED"):
            raise RuntimeError(f"Resumed batch job ended in state {state_str}: {getattr(batch, 'error', None)}")
        s_n, f_n = process_completed_batch(batch, chunk_jobs)
        total_newly_saved += s_n
        total_failed += f_n
        active_job_path.unlink(missing_ok=True)
        valid_jobs, failed_jobs = write_manifest_from_disk(all_jobs, manifest_path)
        print(
            f"\nRESUME DONE in {time.time() - t0:.1f}s | saved={total_newly_saved} failed={total_failed} | "
            f"manifest_valid={len(valid_jobs)}/{len(all_jobs)} -> {manifest_path}"
        )
        return 0 if not failed_jobs else 1

    # 2. Fresh submission for remaining clips
    submit_jobs = remaining_jobs[:to_submit]
    if not submit_jobs:
        valid_jobs, _ = write_manifest_from_disk(all_jobs, manifest_path)
        print(f"All {len(valid_jobs)}/{len(all_jobs)} clips already valid on disk. Refreshed {manifest_path}.")
        return 0

    if args.mode == "realtime":
        print(
            f"Generating {len(submit_jobs)} clips via realtime API "
            f"(voice_id={voice_id}, model={model_id}, workers={args.workers})..."
        )

        def _fetch_one(item: dict[str, Any]) -> tuple[str, bool, str]:
            req = build_inline_requests([item], voice_id, temperature)[0]
            resp = client.models.generate_content(
                model=model_id,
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

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(_fetch_one, item) for item in submit_jobs]
            for idx, fut in enumerate(as_completed(futs), 1):
                cid, ok, detail = fut.result()
                if ok:
                    total_newly_saved += 1
                else:
                    total_failed += 1
                    print(f"[FAIL] {cid}: {detail}")
                if idx % 10 == 0 or idx == len(submit_jobs):
                    print(f"Progress: {idx}/{len(submit_jobs)} (saved={total_newly_saved}, failed={total_failed})")
    else:
        chunks = [submit_jobs[i : i + batch_size] for i in range(0, len(submit_jobs), batch_size)]
        for c_idx, chunk in enumerate(chunks, 1):
            print(
                f"\n=== Batch chunk {c_idx}/{len(chunks)}: {len(chunk)} clips "
                f"(voice_id={voice_id}, model={model_id}, temp={temperature}) ==="
            )
            inlined_reqs = build_inline_requests(chunk, voice_id, temperature)
            batch_job = client.batches.create(
                model=model_id,
                src=inlined_reqs,
                config={"display_name": f"voice-fetch-{theme_name}-c{c_idx}"},
            )
            batch_name = str(batch_job.name)
            active_job_path.write_text(
                json.dumps(
                    {
                        "batch_name": batch_name,
                        "voice_id": voice_id,
                        "model_id": model_id,
                        "item_ids": [j["id"] for j in chunk],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(f"Submitted {batch_name} (saved recovery map -> {active_job_path})")
            batch_done, state_str = poll_batch_until_done(client, batch_name, args.poll_sec)
            if state_str not in ("JOB_STATE_SUCCEEDED", "SUCCEEDED"):
                raise RuntimeError(
                    f"Batch {batch_name} ended in state {state_str}: {getattr(batch_done, 'error', None)}"
                )
            s_n, f_n = process_completed_batch(batch_done, chunk)
            total_newly_saved += s_n
            total_failed += f_n
            active_job_path.unlink(missing_ok=True)
            write_manifest_from_disk(all_jobs, manifest_path)
            print(f"Chunk {c_idx}/{len(chunks)} complete: saved={s_n}, failed={f_n}")

    valid_jobs, failed_jobs = write_manifest_from_disk(all_jobs, manifest_path)
    print(
        f"\nDONE in {time.time() - t0:.1f}s | newly_saved={total_newly_saved} failed={total_failed} | "
        f"manifest_valid={len(valid_jobs)}/{len(all_jobs)} -> {manifest_path}"
    )
    if failed_jobs:
        print(f"[WARN] {len(failed_jobs)} clip(s) missing/invalid. Re-run the same command to fill only gaps.")
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
