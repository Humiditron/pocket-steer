# Release Notes — `pocket-steer` (Unreleased)

This release upgrades both runtimes to **Rust Edition 2024** (`emotion-mlp-lab v0.2.0`) and **Python 3.14+** (`voice-toolkit v0.1.0`), hardens external HTTP/subprocess timeouts and boundary validation, and introduces a full static-analysis and documentation baseline.

## Upgrade Actions

1. **Recreate your Python virtual environment on Python 3.14+** (previous venvs on 3.12 should be replaced):
   ```powershell
   py -3.14 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install -e . --extra-index-url https://download.pytorch.org/whl/cpu
   ```
   `audiostretchy` is now declared directly in `pyproject.toml` dependencies.
2. **Rebuild the Rust runtime with an Edition 2024 toolchain**:
   ```powershell
   cargo build --release
   ```
3. **Removed script:** `scripts/proto_anchor_opt.py` has been deleted (it was unused by `build_all.ps1` and `demo_all.ps1`).

## Highlights

- **Reliability & timeouts:** Gemini HTTP requests in Rust (`chat`) now enforce explicit `10s` connect and `60s` total timeouts; Python batch polling (`voice-fetch`) enforces a monotonic deadline and retries only transient network / HTTP `429`/`5xx` errors; Python subprocess runners (`voice-build`, `tune.py`) enforce explicit `timeout_s` bounds.
- **Safer Rust runtime:** `unsafe_code = "forbid"`, zero production `expect()`/`unwrap()`/`panic!()`, and `hf_hub::HFClientBuilder` token configuration replacing `std::env::set_var`.
- **Stricter Python boundaries:** Pydantic v2 validation for `active_batch_job.json`, `tuning.json` overrides, and `manifest.jsonl` rows, plus clean `ruff`, `ty`, and `pyright` checks.
- **Repository documentation:** Added `ARCHITECTURE.md`, `AGENTS.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, and `docs/decisions/` (MADR 4.0.0 ADRs).

## Supported Artifacts & Platforms

- **Platform:** Windows PowerShell workflow (`.venv\Scripts\`, `build_all.ps1`, `demo_all.ps1`); Rust crate builds with standard Cargo toolchains supporting Edition 2024.
- **Output Pack:** `<out>/voice/` containing `voice_manifest.json` (`schema_version = 1`), `anchor.safetensors`, `head_b.safetensors`, and optional `voice_18m_refl.safetensors`.
