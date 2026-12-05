# AGENTS.md — Retrivellum Engineering Guidelines

## Project Identity
- **Name:** Retrivellum (`retrivellum`)
- **Tagline:** Every retrieval change. Explained.
- **License:** MIT
- **Python Package / CLI:** `retrivellum`
- **Env Prefix:** `RETRIVELLUM_`
- **Config File:** `retrivellum.yaml`

## Core Engineering Principles
1. **Offline-First & Deterministic Core:** All core schemas, dataset validation, retrieval metrics, deterministic generation metrics, source-span evidence alignment, comparison, diagnostics, quality gates, reports, and `retrivellum demo` must work without paid API keys, cloud services, or a mandatory vector database.
2. **Optional Heavy Dependencies:** ML/vector/LLM libraries (`litellm`, `ragas`, `sentence-transformers`, `qdrant-client`, `rank-bm25`) belong strictly in optional extras and must be imported lazily.
3. **Truthful Attribution:** Never fabricate metrics, causal root causes, or test results. Strictly distinguish observed stage transitions from hypothesized causes and deterministic metrics from model-judged scores.
4. **Security & Privacy:**
   - Use `yaml.safe_load` exclusively.
   - Escape all untrusted retrieved/generated text in HTML reports (`autoescape=True`, zero external CDNs).
   - Enforce input file size bounds and path traversal checks.
   - Never call paid inference providers in offline mode or without explicit authorization.
   - Redact sensitive patterns when configured or by default in shared reports.

## Standard Quality Checks
Run before opening or updating any pull request:
```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest --cov=retrivellum
uv build
```

## GitHub Flow
- Never commit feature work directly to `main`.
- Create a branch per issue (e.g., `feat/6-evidence-alignment`, `chore/2-project-bootstrap`).
- Use Conventional Commits (`feat(alignment): ...`, `fix(metrics): ...`, `docs: ...`, `ci: ...`).
- Reference the linked issue in every PR (`Closes #<number>`).
- Never merge PRs autonomously; wait for maintainer review and merge.
