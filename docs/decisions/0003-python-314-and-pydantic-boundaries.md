# 0003. Python 3.14 Target, Pydantic v2 Boundaries, and Type Checkers

- **Status:** Accepted
- **Date:** 2026-12-22

## Context and Problem Statement

`voice_tools/` previously targeted Python 3.12 with raw `json.loads` boundary reads, no static type checker config, and legacy CamelCase OR-Tools `CpModel` method calls.

## Decision

Bump `requires-python = ">=3.14"` and Ruff `target-version = "py314"` in `pyproject.toml`, configure `[tool.pyright]` against `.venv` and Python `3.14`, validate external JSON/JSONL inputs at the edge with Pydantic v2 (`ActiveBatchJobState`, `TuningOverride`, `FallbackTuningFile`, `_MANIFEST_ROW_ADAPTER`), and use canonical snake_case OR-Tools `CpModel` methods (`new_bool_var`, `new_int_var`, `add`, `maximize`).

## Consequences

- **Positive:** `ruff check .`, `ruff format --check .`, `ty check`, and `pyright` all enforce clean boundaries and Python 3.14 idioms (including PEP 649/749 `TYPE_CHECKING` imports).
- **Negative:** Existing Python 3.12 virtual environments must be recreated on Python 3.14+.
