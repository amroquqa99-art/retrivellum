# Contributing to Retrivellum

Thank you for contributing to **Retrivellum**!

## Development Setup

1. Install [uv](https://docs.astral.sh/uv/) and Python 3.11+.
2. Clone the repository and sync dependencies:
   ```bash
   git clone https://github.com/jeromeprince777/retrivellum.git
   cd retrivellum
   uv sync --locked --group dev
   ```
3. Run the verification suite:
   ```bash
   uv run ruff check .
   uv run ruff format --check .
   uv run pyright
   uv run pytest --cov=retrivellum
   ```

## Workflow

- Fork or branch from `main` using a descriptive branch name (e.g., `feat/12-custom-metric`, `fix/45-offset-edge-case`).
- Follow [Conventional Commits](https://www.conventionalcommits.org/).
- Keep core dependencies minimal; optional ML/LLM integrations must use lazy imports and optional dependency extras in `pyproject.toml`.
- Add unit or regression tests for all bug fixes and new features. Do not require external API keys in automated tests.
- Ensure all CI checks pass and reference the relevant issue (`Closes #<number>`) in your Pull Request.

## Code Quality Standards

- Strict type annotations compatible with `pyright`.
- Clean formatting and linting via `ruff`.
- Explicit handling of edge cases (empty results, duplicate chunks, missing labels, Unicode code-point offsets).
