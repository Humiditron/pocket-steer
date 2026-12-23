# Agent & Contributor Guide (`AGENTS.md`)

See [ARCHITECTURE.md](ARCHITECTURE.md) for the module map, data flow, and system invariants before making changes.

## Environment Setup

```powershell
# Rust (Edition 2024)
cargo build --release

# Python (3.14+)
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e . --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install ruff ty pyright mypy pytest
```

## Verification Gates

### Rust (`Cargo.toml`, `rustfmt.toml`, `clippy.toml`)

```powershell
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

### Python (`pyproject.toml`)

Always run `ruff check --fix` **before** `ruff format`:

```powershell
ruff check .
ruff format --check .
ty check
pyright
python -m voice_tools.dsp --self-test
python -m voice_tools.train_head_b --self-test
```

## Conventions & Guardrails

- **Rust (`src/`):** Edition 2024 (`style_edition = "2024"`), 54-char ASCII file header blocks, `Item`-granularity grouped imports (`std`, external, `crate::`), `unsafe_code = "forbid"`, and no `unwrap()`/`expect()`/`panic!()` in production code (tests allow unwrap/expect via `clippy.toml`).
- **Python (`voice_tools/`):** Python 3.14 (`target-version = "py314"`), Google-style docstrings, explicit `__all__`, keyword-only boolean/config flags (`*`), Pydantic v2 boundary parsing, and canonical snake_case OR-Tools `CpModel` methods (`new_bool_var`, `new_int_var`, `add`, `maximize`).
- **Timeouts:** All external HTTP calls and subprocess invocations must enforce explicit timeouts.
- **Historical specs:** Leave `docs/_legacy_spec/` untouched unless explicitly asked to archive or migrate a spec; Ruff excludes it via `extend-exclude`.
- **Lint ratchets:** `clippy.toml` tracks current high-water marks so CI stays green while preventing regressions. Tighten thresholds incrementally when refactoring flagged functions.
