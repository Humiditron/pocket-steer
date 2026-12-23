# Contributing to `pocket-steer`

Thank you for contributing. Before opening a pull request, read [ARCHITECTURE.md](ARCHITECTURE.md) for the module map and invariants and [AGENTS.md](AGENTS.md) for setup commands.

## Development Setup

```powershell
# Rust runtime (Edition 2024)
cargo build --release

# Python toolkit (3.14+)
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e . --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install ruff ty pyright mypy pytest
```

## Local Verification Gates

Run the gates for whichever side(s) your change touches:

```powershell
# Rust
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test

# Python (run `ruff check --fix` before `ruff format`)
ruff check .
ruff format --check .
ty check
pyright
python -m voice_tools.dsp --self-test
python -m voice_tools.train_head_b --self-test
```

## Pull Request & Code Review Rubric

- Keep formatting changes separate from logic changes.
- Respect the lint ratchets in `Cargo.toml` and `clippy.toml`: never introduce `unsafe`, production `unwrap()`/`expect()`/`panic!()`, or unbounded HTTP/subprocess calls.
- Parse external JSON/JSONL payloads at the boundary with Pydantic v2 (`voice_tools/`) or `serde` (`src/`).
- Document architectural trade-offs as a new numbered MADR record under `docs/decisions/` rather than rewriting accepted decisions.

Reviews use **Conventional Comments** labels:

- `issue (blocking):` — concrete defect, race, panic path, or broken invariant that must be fixed before merge.
- `suggestion (blocking):` — structural readability or logic issue likely to cause future defects.
- `suggestion (non-blocking):` — clarity or type-safety improvement optional for this PR.
- `todo:` — bounded follow-up (e.g., docs sync or ratchet tightening).
- `question:` — genuine ambiguity in behavior or invariants.
- `nitpick (non-blocking):` — minor style preference.
- `praise:` — notably clean design, invariant, or test.
