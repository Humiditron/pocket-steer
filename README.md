# Voice Toolkit (`pocket-steer`)

Self-contained two-CLI toolchain for generating raw emotional voice datasets via the Google Gemini API and compiling them into SHA-256-verified `voice/` folders ready for Word Gremlin skins (`.wgs` v1). Pairs a Python 3.14 dataset/training/packing toolkit (`voice_tools/`) with a pure-Rust Edition 2024 Pocket TTS runtime and extractor (`emotion-mlp-lab`).

## Prerequisites

- **Rust** toolchain supporting Edition 2024 (`cargo`, `rustfmt`, `clippy`)
- **Python 3.14+** (`py -3.14` on Windows)

## Setup

1. **Build the Rust runtime**:
   ```powershell
   cargo build --release
   ```
2. **Create a Python 3.14 venv and install both CLIs** (editable install):
   ```powershell
   py -3.14 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install -e . --extra-index-url https://download.pytorch.org/whl/cpu
   ```
   After installation, `voice-fetch` and `voice-build` are available directly inside `.venv\Scripts\` (or via `python -m voice_tools.fetch_cli` and `python -m voice_tools.build_cli`).

## Usage

### `voice-fetch` — Gemini API Batch Clip Generator

Generates raw 11-axis emotional WAV clips and a portable `manifest.jsonl` over the Gemini `v1beta` Batch API (50% off) or parallel realtime mode. Pass the voice ID inside `--voice-config` or override it via `--voice-id`.

```powershell
# Dry-run config validation and chunk count (zero API cost)
voice-fetch `
  --voice-config .\configs\sourcherry_voice.json `
  --dialog-config .\configs\sourcherry_dialog.json `
  --voice-id voice_pb8em6ny92lh `
  --out .\work\myvoice_raw `
  --per-bucket 5 `
  --dry-run

# Submit a Batch API job (persists active_batch_job.json for resume)
voice-fetch `
  --voice-config .\configs\sourcherry_voice.json `
  --dialog-config .\configs\sourcherry_dialog.json `
  --voice-id voice_pb8em6ny92lh `
  --key-file .\assets\gemini_api_key.txt `
  --out .\work\myvoice_raw `
  --per-bucket 5

# Resume an interrupted batch job
voice-fetch `
  --voice-config .\configs\sourcherry_voice.json `
  --dialog-config .\configs\sourcherry_dialog.json `
  --key-file .\assets\gemini_api_key.txt `
  --out .\work\myvoice_raw `
  --resume-job "batches/YOUR_JOB_ID"
```

### `voice-build` — Audio to Word Gremlin `voice/` Compiler

Ingests raw WAVs + `manifest.jsonl`, applies linear `pre_extract` DSP conditioning, extracts `100m-v2` anchors and Flow LM hidden states via the Rust runtime, trains Head B (`11 -> 128 -> 1024`), exports the `18m-refl` lite fallback voice, runs OR-Tools CP-SAT tuning for both models, and packs a SHA-256-verified `<out>/voice/` folder.

`--tune` and `--with-lite` are **ON by default**; pass `--no-tune` or `--no-lite` to opt out.

```powershell
# Validate dataset and toolchain without running build stages
voice-build `
  --input .\assets\raw `
  --skin-id sourcherry `
  --out .\dist\sourcherry `
  --dry-run

# Full production build
voice-build `
  --input .\work\myvoice_raw `
  --skin-id myvoice `
  --out .\dist\myvoice
```

Output layout:

```text
<out>/voice/
├── voice_manifest.json          # schema_version=1, tuning, bures/hybrid config, SHA-256 checksums
├── anchor.safetensors           # 33-anchor 100m-v2 speaker/timbre lock
├── head_b.safetensors           # Flow LM Layer 3 residual steering head
└── voice_18m_refl.safetensors   # 18m-refl lite KV-cache fallback (omitted with --no-lite)
```

### Batch Scripts (`build_all.ps1` & `demo_all.ps1`)

For multi-voice workflows staged under `.\assets\*_raw`:

```powershell
.\build_all.ps1                                   # Build every *_raw folder into .\dist\<skin_id>\voice
.\build_all.ps1 -BuildRust -Only cybernetic,gremlin
.\demo_all.ps1 -NoPlay                            # Synthesize 11 emotes per built pack into .\demo_clips
.\demo_all.ps1 -Only cybernetic,gremlin,sourcherry
```

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — system overview, Rust/Python module map, and key invariants
- [AGENTS.md](AGENTS.md) — setup, lint, type-check, format, and test commands for contributors and agents
- [CHANGELOG.md](CHANGELOG.md) — chronological technical changelog (Keep a Changelog v2.0)
- [RELEASE_NOTES.md](RELEASE_NOTES.md) — curated user-facing release highlights and upgrade steps
- [CONTRIBUTING.md](CONTRIBUTING.md) — local verification gates and Conventional Comments review rubric
- `docs/decisions/` — MADR 4.0.0 architecture decision records ([0001](docs/decisions/0001-dual-language-rust-python-split.md), [0002](docs/decisions/0002-rust-edition-2024-and-clippy-ratchets.md), [0003](docs/decisions/0003-python-314-and-pydantic-boundaries.md))
- `docs/_legacy_spec/` — archived historical specifications (`SPEC-DSP-*`, `SPEC-TTS-*`, `SPEC-WORKSPACE-001`)

## Contributors

- **Humiditron**
- **Antigravity (Google DeepMind)**

## License

[MIT](LICENSE) © 2026 Humiditron
