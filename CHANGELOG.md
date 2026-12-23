# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - 2026-12-22

### Added
- `clippy.toml` with ratcheted thresholds (`cognitive-complexity-threshold = 25`, `too-many-arguments-threshold = 7`, `too-many-lines-threshold = 60`, `max-fn-params-bools = 1`, `allow-unwrap-in-tests = true`, `allow-expect-in-tests = true`, `check-private-items = true`).
- `[tool.pyright]` configuration in `pyproject.toml` pinned to `.venv` and Python `3.14` scoped to `voice_tools`.
- Pydantic v2 boundary validation schemas: `ActiveBatchJobState` (`voice_tools/fetch_cli.py`), `TuningOverride` and `FallbackTuningFile` (`voice_tools/pack.py`), and `_MANIFEST_ROW_ADAPTER` (`voice_tools/dsp.py`).
- Explicit `audiostretchy` dependency in `pyproject.toml`.
- `ARCHITECTURE.md`, `AGENTS.md`, and `CHANGELOG.md` aligned with the Public Repository Documentation Standard.

### Changed
- Upgraded Rust crate `emotion-mlp-lab` and `rustfmt.toml` to Edition 2024 (`style_edition = "2024"`), reformatted all 21 `src/**/*.rs` modules with 54-char ASCII headers and grouped `Item`-granularity imports, and applied Edition 2024 `let`-chain and match ergonomics updates.
- Promoted `unsafe_code` to `"forbid"` and enabled `[lints.clippy]` ratchets in `Cargo.toml` (`correctness`, `suspicious`, `cognitive_complexity`, `unwrap_used`, `expect_used`, `unwrap_in_result`, `panic`, `todo`, `unimplemented`, `wildcard_imports`, `wildcard_enum_match_arm`, `clone_on_ref_ptr`).
- Bumped Python requirement and Ruff target in `pyproject.toml` from `3.12` to `3.14`, refactored all 9 `voice_tools/` modules to Google-style docstrings and modern typing (`TYPE_CHECKING` guards for `pathlib.Path` under PEP 649/749), and switched OR-Tools `CpModel` calls in `voice_tools/tune.py` to canonical snake_case (`new_bool_var`, `new_int_var`, `add`, `maximize`).
- Narrowed SciPy filter/DCT outputs in `voice_tools/dsp.py` and `voice_tools/metrics.py` with `np.asarray(..., dtype=np.float64)` and cast `torch.hub.load` in `voice_tools/metrics.py` for clean `ty` and `pyright` checks.
- Excluded `docs/_legacy_spec` from Ruff via `extend-exclude` in `pyproject.toml`.
- Updated `README.md` to reference `py -3.14`, link to `ARCHITECTURE.md`/`AGENTS.md`/`CHANGELOG.md`, and include the MIT license section.

### Removed
- Deleted unused `scripts/proto_anchor_opt.py` and removed its exclusion from `pyproject.toml`.

### Fixed
- Added explicit connect (`10s`) and request (`60s`) timeouts via `ureq::AgentBuilder` for Gemini API calls in `src/commands/chat.rs`.
- Replaced the lone production `.expect("batch len is 1")` in `src/synth.rs` with `.context("decode batch unexpectedly empty")?`.
- Bounded `poll_batch_until_done` with a monotonic `timeout_s` deadline and restricted retries to transient network and HTTP `429`/`5xx` errors (using named constants and guarding against `bool` status codes) in `voice_tools/fetch_cli.py`.
- Added explicit `timeout_s` bounds and `TimeoutExpired` → `RuntimeError` wrapping to subprocess runners in `voice_tools/build_cli.py` and `voice_tools/tune.py`.
- Replaced the `std::env::set_var("HF_TOKEN", ...)` call in `src/assets.rs` with `hf_hub::HFClientBuilder::new().token(token).build_sync()?` for Edition 2024 safety.
