# Emotion-MLP Workspace, Credential & Packaging Convention Specification

| Field | Value |
| :--- | :--- |
| Document ID | `SPEC-WORKSPACE-001` |
| Version | `1.1.0` |
| Status | `ACTIVE` |
| Effective Date | `2026-12-20` |
| Audience | Designers |
| Applicability | `emotion-mlp` Rust binary, Python trainers/runners, PowerShell zero-flag playbook (`scripts/`), and Word Gremlin voice-skin ingestion |

**Preface:** Every voice profile in `emotion-mlp` MUST behave like a self-contained hardware module with deterministic pins, zero global state collisions, and a single credential boundary. This specification defines the canonical directory tree, API key resolution order, per-profile isolation contract, and release bundle schema shared across Rust, Python, and PowerShell tools.

## Revision History

| Rev | Date | Author | Summary |
| :--- | :--- | :--- | :--- |
| `1.1.0` | `2026-12-20` | Humiditron & Gemini | Synced with live repo: 3-file golden `bures + dual-hybrid` release packs (`head_a.safetensors` optional for `mlp` only), zero-flag `scripts/` playbook & OR-Tools CP-SAT tuner (`scripts/tune_voice.py`), `template.md` chat prompt asset, `0.45` nominal temperature, and corrected Appendix A script-home API key sources |
| `1.0.0` | `2026-12-19` | Humiditron & Gemini | Initial active blueprint unifying `profiles/<profile>/`, isolated script-home API key ingestion, and Word Gremlin `dist/voice_packs/` bundles |

---

## 1. Plain-Language Summary & Scope

`SPEC-WORKSPACE-001` establishes a single, predictable folder layout for the `emotion-mlp` repository so that training, auditioning, tuning, evaluation, and release packaging never scatter files into the repository root or collide across voice skins. Every voice profile stores its datasets, anchor pins, `.safetensors` weights, per-emotion tuning knobs, evaluation reports, and audition WAVs inside `profiles/<profile>/`. Each API-calling script folder acts as its own isolated credential boundary, reading `gemini_api_key.txt` (or `gemini-api-key.txt`) strictly from its own script home directory (`clean/`, `eval/`, or repo root for `chat`). When a skin finishes evaluation and tuning, `pack_skin.py` exports only the minimal runtime files required by Word Gremlin — `3` files for the golden `bures + dual-hybrid` stack (`anchor.safetensors`, `head_b.safetensors`, `voice_manifest.json`), or `4` files when `--steer-mode mlp` adds `head_a.safetensors` — into `dist/voice_packs/<skin_id>/voice/` and `dist/voice_packs/<skin_id>-voice.zip`.

## 2. Principles, Assumptions & Non-Goals

- **Single-Folder Profile Isolation:** Every mutable per-profile file (`anchors.json`, `tuning.json`, `datasets/`, `tensors/`, `eval/`, `demos/`) SHALL reside beneath `profiles/<profile>/`. Deleting `profiles/<profile>/` MUST cleanly remove 100% of working state for that profile without affecting any other skin or tracked repository source file.
- **Script-Home Credential Isolation:** Each script folder (`clean/`, `eval/`, and repo root for `chat` / `launch.ps1`) acts as an isolated working directory with its own gitignored `gemini_api_key.txt` (or `gemini-api-key.txt`). Subfolder tools (`clean/batch_generate_remix.py`, `eval/eval_tournament.py`) MUST read their own script-home key file and MUST NOT fall back to an out-of-scope repository-root key.
- **Assumptions:**
  - Repository root is a local NTFS or POSIX filesystem with UTF-8 paths and case-insensitive slug normalization (`[a-z0-9_-]`).
  - Python virtual environment resides at `.venv/` (gitignored) and Rust compiled binaries reside at `target/release/emotion-mlp-lab.exe` (or platform equivalent).
  - Base Pocket TTS weights (`100m`, `100m-v2`, `100m-rl`, `18m-base`, `18m-refl`) are cached externally by Hugging Face Hub and are NOT duplicated inside `profiles/` or `dist/`.
- **OUT-OF-SCOPE:**
  - Cloud object storage synchronization or remote artifact registries (all training and packaging operate strictly on local disk).
  - Bundling base Pocket TTS model weights (`~200 MB`) or raw training WAVs inside Word Gremlin release packs (Word Gremlin ships the base engine once and ingests only per-skin voice packs).
  - Automatic migration of legacy `emotion-mlp-lab` root files (`tensors/`, `*_tuning.json`, `dataset_pace_*`).

## 3. System / Directory / Data-Flow Architecture

```text
emotion-mlp/                                  [Git Repository Root]
├── gemini_api_key.txt  (or gemini-api-key.txt)  [Gitignored chat/test key for root commands]
├── template.md                               [Tracked prosody template required by `chat`]
├── scripts/                                  [Tracked zero-flag PowerShell & Python playbook]
│   ├── _common.ps1                           [Shared golden defaults (`raw-clone`, `100m-v2`) & helpers]
│   ├── README.md                             [Zero-flag playbook reference]
│   ├── build_{sourcherry,cybernetic,all}.ps1 [Prep -> extract -> extract-hidden -> train -> pack]
│   ├── tune_voice.py                         [OR-Tools CP-SAT 3D per-emotion voice tuner]
│   ├── tune_{sourcherry,cybernetic}.ps1      [Zero-flag CP-SAT tuner wrappers]
│   ├── audition_{sourcherry,cybernetic}.ps1  [11-emotion golden audition renderer]
│   ├── smoke_{sourcherry,cybernetic}[_raw].ps1 [Fast 1-clip sanity checks]
│   ├── eval_local_{sourcherry,cybernetic}.ps1 [$0.00 ECAPA + UTMOS + BS.1770-4 local eval]
│   ├── eval_temp_ab.py & eval_temp_ab_*.ps1  [Temperature A/B harness]
│   └── chat_{sourcherry,cybernetic}.ps1      [Live interactive chat launchers (`q80`)]
├── clean/
│   ├── gemini_api_key.txt                    [Gitignored Voice Design project key]
│   ├── batch_generate_remix.py               [Config-driven Batch TTS runner]
│   └── configs/
│       ├── carriers.json                     [Shared emotion-neutral carriers]
│       ├── <skin>_voice.json                 [Voice ID, model, guard, 11x3 styles]
│       └── <skin>_dialog.json                [11x3 in-character dialog lines]
├── eval/
│   ├── gemini_api_key.txt                    [Gitignored Decisions API project key]
│   └── eval_tournament.py                    [Tournament, `--local-only` eval & human-gated tuner]
├── profiles/                                 [Gitignored per-profile workspaces]
│   └── <profile>/                            [e.g., sourcherry, cybernetic, sourcherry_p110]
│       ├── anchors.json                      [Per-profile bucket anchor pins]
│       ├── tuning.json                       [Active 11-axis runtime knobs]
│       ├── tuning.cycle_<N>.bak.json         [Atomic pre-cycle backups]
│       ├── datasets/
│       │   ├── raw/                          [Batch TTS WAVs + manifest.jsonl]
│       │   ├── pace_090/                     [0.90x PRE_EXTRACT master]
│       │   ├── pace_100/                     [1.00x PRE_EXTRACT unpaced master]
│       │   └── pace_110/                     [1.10x PRE_EXTRACT master]
│       ├── tensors/
│       │   ├── <profile>_<model>.safetensors
│       │   ├── <profile>_dataset_<model>.safetensors
│       │   ├── <profile>_mlp_<model>.safetensors
│       │   ├── <profile>_hidden_<model>.safetensors
│       │   └── <profile>_hybrid_<model>.safetensors
│       ├── eval/                             [local_eval_report.json, Rounds 1-3, champion_manifest.json]
│       └── demos/                            [Auditions and rendered demo WAVs]
└── dist/                                     [Gitignored release exports]
    └── voice_packs/
        ├── <skin_id>/voice/                  [3-file golden bures+dual-hybrid (or 4-file mlp) folder]
        │   ├── voice_manifest.json
        │   ├── anchor.safetensors
        │   ├── head_b.safetensors
        │   └── head_a.safetensors            [Included only when `--steer-mode mlp` or present]
        └── <skin_id>-voice.zip               [SHA-256 verified release archive]
```

**Data Flow Across Stages:**
`clean/configs/*.json` + `clean/gemini_api_key.txt` -> `batch_generate_remix.py` -> `profiles/<p>/datasets/raw/` -> `vocal_pipeline_orch.py` -> `profiles/<p>/datasets/pace_{090,100,110}/` -> Rust `extract` & `extract-hidden` + Python `train_emotion_{mlp,hybrid}.py` -> `profiles/<p>/tensors/` -> `scripts/tune_voice.py` (OR-Tools CP-SAT) & `eval/eval_tournament.py` (`--local-only` or Decisions API) -> `profiles/<p>/{eval/,tuning.json}` -> `pack_skin.py` -> `dist/voice_packs/<skin_id>-voice.zip`.

## 4. Stage-by-Stage Component Specifications

### Stage 1: Script-Home Isolated API Key Resolution

Every Gemini API consumer SHALL parse the first non-empty, non-comment (`#`) UTF-8 line from the resolved key file and strip leading/trailing whitespace. The key value MUST NOT be printed to `stdout`, `stderr`, logs, or manifests.

- **Batch TTS Runner (`clean/batch_generate_remix.py`):**
  1. Explicit `--key-file` / `--api-key`.
  2. `clean/gemini_api_key.txt` (script home dir).
  3. `clean/gemini-api-key.txt` (script home dir).
  - MUST NOT fall back to `<repo_root>/gemini_api_key.txt` or environment variables, because custom Voice Design IDs (`voice_*`) are scoped to the specific Cloud project that owns them.
- **Evaluation Harness (`eval/eval_tournament.py`):**
  1. Explicit `--api-key-file`.
  2. `eval/gemini_api_key.txt` (script home dir).
  3. `eval/gemini-api-key.txt` (script home dir).
  4. Optional `<out_dir>/gemini_api_key.txt` or `<out_dir>/gemini-api-key.txt`.
  - MUST NOT fall back to `<repo_root>/gemini_api_key.txt` or `GEMINI_API_KEY` environment variables.
- **Interactive Chat (`src/commands/chat.rs`, `launch.ps1`):**
  1. Explicit `--key-file` / `-KeyFile`.
  2. `<repo_root>/gemini_api_key.txt`.
  3. `<repo_root>/gemini-api-key.txt`.
  4. Optional `GEMINI_API_KEY` environment variable fallback (chat only).

### Stage 2: Profile Slug Normalization & Path Derivation

Profile identifiers `p_raw` MUST be trimmed and lowercased to `p_slug`. Every byte `b` in `p_slug` SHALL satisfy `b in [a-z0-9_-]` with length `1 <= len(p_slug) <= 64`. Any path separator (`/`, `\`, `..`) or non-ASCII byte MUST be rejected immediately before filesystem access.

For a validated `(p_slug, model_slug)` pair, every tool derives identical relative paths:
- `profile_dir = profiles/{p_slug}`
- `anchors_file = profiles/{p_slug}/anchors.json`
- `tuning_file = profiles/{p_slug}/tuning.json`
- `tensors_dir = profiles/{p_slug}/tensors`
- `skin_file = profiles/{p_slug}/tensors/{p_slug}_{model_slug}.safetensors`
- `dataset_file = profiles/{p_slug}/tensors/{p_slug}_dataset_{model_slug}.safetensors`
- `mlp_file = profiles/{p_slug}/tensors/{p_slug}_mlp_{model_slug}.safetensors`
- `hidden_file = profiles/{p_slug}/tensors/{p_slug}_hidden_{model_slug}.safetensors`
- `hybrid_file = profiles/{p_slug}/tensors/{p_slug}_hybrid_{model_slug}.safetensors`
- `eval_dir = profiles/{p_slug}/eval`
- `demos_dir = profiles/{p_slug}/demos`

### Stage 3: Per-Profile Anchors & Tuning Persistence

- **Anchor Overrides (`profiles/<profile>/anchors.json`):** Optional per-bucket pin map read exclusively by Rust `extract` for that profile. Keys starting with `_` or having empty values are ignored. If absent, `extract` auto-selects the highest-scoring anchor per bucket without error.
- **Per-Emotion Tuning (`profiles/<profile>/tuning.json`):** Written atomically (`.json.tmp` -> `os.replace`) by `scripts/tune_voice.py` (OR-Tools CP-SAT tuner) and `eval/eval_tournament.py`, and auto-loaded by Rust `LoadedSkin::load`. Before overwriting during automated tuning cycles, `eval/eval_tournament.py` MUST copy the prior file to `profiles/<profile>/tuning.cycle_<N>.bak.json`.
- **Paced Sub-Profiles (`<profile>_p090`, `<profile>_p110`):** When `eval_tournament.py` evaluates paced masters, each paced variant receives its own isolated folder (`profiles/<profile>_p110/`) and inherits a copy of the base profile's `tuning.json` so A/B comparisons remain controlled.

### Stage 4: Word Gremlin Release Bundle (`pack_skin.py`)

`pack_skin.py` reads `profiles/<profile>/tensors/` and `profiles/<profile>/tuning.json`, copies only the active inference weights (`anchor.safetensors` plus `head_b.safetensors` for the golden `bures + dual-hybrid` path, and `head_a.safetensors` only when `--steer-mode mlp` is selected or present on disk), generates `voice_manifest.json` (`schema_version = 1`) with SHA-256 checksums, exact byte counts, and embedded `tuning.json` knobs, writes both `dist/voice_packs/<skin_id>/voice/` and `dist/voice_packs/<skin_id>-voice.zip`, and executes `verify_bundle()` immediately on both outputs.

## 5. Consolidated Parameter, Tolerance & Ratings Table

| Parameter (`Symbol`) | Nominal | Safe Range / Min-Max (Unit) | Risk if Exceeded |
| :--- | :--- | :--- | :--- |
| Profile slug length (`L_slug`) | `10 chars` | `1 to 64 chars` (`[a-z0-9_-]`) | Path traversal, OS `MAX_PATH` (`260 chars`) overflow on Windows |
| Emotion axis count (`N_axes`) | `11 axes` | `11 to 11 axes` (fixed canonical order) | Tensor shape mismatch in Head A (`11`-D input) and Head B |
| Bucket count (`N_buckets`) | `33 buckets` | `33 to 33 buckets` (`11 x 3` tiers) | Missing anchor tier in `anchor_sliders` |
| Clips per bucket (`N_clip`) | `5 clips` (`165 total`) | `3 to 10 clips` (`99 to 330 total`) | `< 3`: no carrier clip; `> 10`: diminishing PCA return |
| Key file search depth (`D_key`) | `2 script-home files` | `1 to 4 candidates` (file-only for `clean/` & `eval/`) | Silent fallback to unintended environment key or billing leak |
| Tuning backup retention (`N_bak`) | `<= 5 cycles` | `1 to 5 cycles` per tuning run | Unbounded disk growth if cycles are uncapped |
| Release pack file count (`N_pack`) | `3 files` (`bures + dual-hybrid`) | `2 to 4 files` (`bures + seed-only` to `mlp + dual-hybrid`) | Missing runtime head or accidental WAV/dataset bloat in Word Gremlin |
| Checksum digest (`H_sha256`) | `64 hex chars` | `64 to 64 hex chars` (`256 bits`) | Corrupt or truncated `.safetensors` loaded into inference memory |
| Nominal extraction / sweep temp (`T_tts`) | `0.45` | `0.30 to 0.70` tuned (`0.20 to 0.80` safe, unitless) | `> 0.70`: accent/timbre drift; `< 0.30`: overly robotic repetition |
| Isotropic RNG shell cap (`R_norm`) | `7.2` | `0.0` (disabled) or `6.0 to 9.0` (L2 units) | `< 6.0`: variance truncation; `noise_clamp > 0.0` re-introduces hypercube distortion |

## 6. Annotated Reference Implementation

The following standalone Python 3 reference resolver enforces every Stage 1 and Stage 2 invariant verbatim:

```python
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SLUG_MIN_LEN = 1
SLUG_MAX_LEN = 64
SLUG_RE = re.compile(r"^[a-z0-9_-]+$")
MODEL_SLUGS = {
    "100m": "100m",
    "100m-v2": "100m_v2",
    "100m-rl": "100m_rl",
    "18m-base": "18m_base",
    "18m-refl": "18m_refl",
}
CANONICAL_KEY_NAMES = ("gemini_api_key.txt", "gemini-api-key.txt")


@dataclass(frozen=True)
class ProfilePaths:
    profile_slug: str
    model_slug: str
    root: Path
    anchors_file: Path
    tuning_file: Path
    raw_dataset_dir: Path
    pace_100_dir: Path
    tensors_dir: Path
    skin_file: Path
    dataset_file: Path
    mlp_file: Path
    hidden_file: Path
    hybrid_file: Path
    eval_dir: Path
    demos_dir: Path


def resolve_profile_paths(repo_root: Path, profile_raw: str, tts_model: str) -> ProfilePaths:
    slug = profile_raw.strip().lower()
    if not (SLUG_MIN_LEN <= len(slug) <= SLUG_MAX_LEN) or not SLUG_RE.match(slug):
        raise ValueError(f"Invalid profile slug '{profile_raw}': expected 1..64 chars of [a-z0-9_-].")
    if tts_model not in MODEL_SLUGS:
        raise ValueError(f"Unknown tts_model '{tts_model}': expected one of {sorted(MODEL_SLUGS)}.")

    m = MODEL_SLUGS[tts_model]
    p_dir = repo_root / "profiles" / slug
    t_dir = p_dir / "tensors"
    return ProfilePaths(
        profile_slug=slug,
        model_slug=m,
        root=p_dir,
        anchors_file=p_dir / "anchors.json",
        tuning_file=p_dir / "tuning.json",
        raw_dataset_dir=p_dir / "datasets" / "raw",
        pace_100_dir=p_dir / "datasets" / "pace_100",
        tensors_dir=t_dir,
        skin_file=t_dir / f"{slug}_{m}.safetensors",
        dataset_file=t_dir / f"{slug}_dataset_{m}.safetensors",
        mlp_file=t_dir / f"{slug}_mlp_{m}.safetensors",
        hidden_file=t_dir / f"{slug}_hidden_{m}.safetensors",
        hybrid_file=t_dir / f"{slug}_hybrid_{m}.safetensors",
        eval_dir=p_dir / "eval",
        demos_dir=p_dir / "demos",
    )


def resolve_api_key_file_only(repo_root: Path, explicit_key_file: Path | None = None) -> str:
    candidates = [explicit_key_file] if explicit_key_file else [repo_root / n for n in CANONICAL_KEY_NAMES]
    for path in candidates:
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                token = line.strip()
                if token and not token.startswith("#"):
                    return token
            raise ValueError(f"API key file is empty: {path}")
    raise FileNotFoundError(
        f"No Gemini API key found in {[str(c) for c in candidates]} (env vars ignored)."
    )
```

## 7. Operating Envelope, Design Invariants & Failure Modes

- **Design Invariants (By Construction):**
  - `.gitignore` excludes `gemini_api_key.txt`, `gemini-api-key.txt`, `*.key`, `/profiles/`, `/dist/`, and `*.safetensors` so credentials and binary checkpoints cannot be staged accidentally by `git add .`.
  - Every writer (`extract`, `train_emotion_mlp.py`, `train_emotion_hybrid.py`, `scripts/tune_voice.py`, `eval/eval_tournament.py`, `pack_skin.py`) creates missing parent directories (`create_dir_all` / `mkdir(parents=True, exist_ok=True)`) before writing.
  - `pack_skin.py` verifies exact byte length and `256 bit` SHA-256 hashes immediately after creating both directory and `.zip` bundles.
- **Behavior Near Rated Limits (Derating Zone):**
  - On Windows without long-path registry support (`MAX_PATH = 260 chars`), combining a `64 char` profile slug with a deep repo path (`> 120 chars`) approaches path length limits inside `profiles/<profile>/eval/winner_eval/`. Keep repo paths under `80 chars` and profile slugs under `24 chars`.
- **Failure Modes & Fault Recovery (Beyond Limits):**
  - **Missing API Key:** Every API script exits non-zero (`exit 1` or `exit 2`) before creating remote batch jobs or spending tokens, printing the exact searched path(s).
  - **Missing `.safetensors` at Pack Time:** `pack_skin.py` fails atomically before creating or modifying `dist/voice_packs/<skin_id>/` and lists every missing source file.
  - **Interrupted Tuning Write:** Atomic `.json.tmp` -> `os.replace` prevents truncated `tuning.json` files; if a tuning cycle degrades voice quality, copy `tuning.cycle_<N>.bak.json` back over `tuning.json`.
- **Known Edge Cases & Trade-Offs:**
  - `src/commands/chat.rs` retains an optional `GEMINI_API_KEY` environment variable fallback after checking repo-root key files for interactive convenience, whereas `eval/eval_tournament.py` remains strictly file-only to prevent unintended Decisions API charges.
  - Paced sub-profiles (`<profile>_p090`, `<profile>_p110`) create sibling folders under `profiles/` rather than nested subdirectories so every Rust `--profile` CLI invocation resolves with one uniform formula.
- **Honest Boundary Disclosure:**
  - Concurrent multi-process writes to the same `profiles/<profile>/tuning.json` or `profiles/<profile>/anchors.json` are `TBD` (no OS advisory file locking is implemented; run one tuner or curator per profile at a time).

## 8. Appendices

### Appendix A: Tool-to-Directory Mapping Matrix

| Tool / Entrypoint | Reads | Writes | API Key Source |
| :--- | :--- | :--- | :--- |
| `clean/batch_generate_remix.py` | `clean/configs/*.json` | `profiles/<theme>/datasets/raw/` | Strictly script-home: `clean/gemini_api_key.txt` / `clean/gemini-api-key.txt` |
| `vocal_pipeline_orch.py` | `profiles/<p>/datasets/raw/` | `profiles/<p>/datasets/pace_{090,100,110}/` | None (offline DSP) |
| `emotion-mlp-lab.exe extract` & `extract-hidden` | `profiles/<p>/datasets/.../manifest.jsonl`, `profiles/<p>/anchors.json` | `profiles/<p>/tensors/*.safetensors` | None (local Mimi/Flow LM) |
| `train_emotion_{mlp,hybrid}.py` | `profiles/<p>/tensors/*_{dataset,hidden}_*.safetensors` | `profiles/<p>/tensors/*_{mlp,hybrid}_*.safetensors` | None |
| `scripts/build_<p>.ps1` / `scripts/build_all.ps1` | `profiles/<p>/datasets/raw/` | `profiles/<p>/{datasets/pace_100,tensors}/`, `dist/voice_packs/` | None (offline build + pack) |
| `scripts/tune_voice.py` / `scripts/tune_<p>.ps1` | `profiles/<p>/tensors/*.safetensors`, `profiles/<p>/datasets/pace_100/` | `profiles/<p>/tuning.json`, `profiles/<p>/eval/tune_report.json` | None (`$0.00` local OR-Tools CP-SAT) |
| `scripts/audition_<p>.ps1` / `scripts/smoke_<p>*.ps1` | `profiles/<p>/tensors/*.safetensors`, `profiles/<p>/tuning.json` | `profiles/<p>/demos/` | None (offline synthesis) |
| `eval/eval_tournament.py` / `scripts/eval_local_<p>.ps1` | `profiles/<p>/tensors/*.safetensors`, `profiles/<p>/datasets/pace_*` | `profiles/<p>/eval/`, `profiles/<p>/tuning.json` | None (`--local-only`); strictly script-home `eval/gemini_api_key.txt` for Decisions API |
| `emotion-mlp-lab.exe chat` / `scripts/chat_<p>.ps1` / `launch.ps1` | `template.md`, `profiles/<p>/tensors/*.safetensors`, `profiles/<p>/tuning.json` | `profiles/<p>/demos/` | Repo-root `gemini_api_key.txt` / `gemini-api-key.txt` (or `GEMINI_API_KEY` env) |
| `pack_skin.py` | `profiles/<p>/tensors/*.safetensors`, `profiles/<p>/tuning.json` | `dist/voice_packs/<skin_id>/{voice/,-voice.zip}` | None |

### Appendix B: Normative References

- `SPEC-META-001` — Formal Technical Specification Blueprint Standard.
- `SPEC-TTS-MLP-001` — Head A Style-Stat PCA & Emotion MLP Architecture.
- `SPEC-TTS-HYBRID-001` — Head B Flow LM Middle-Layer Norm-Preserving Residual Hook.
- `SPEC-TTS-EVAL-001` — Gemini Decisions API Tournament & Human-Gated Tuning Harness.
