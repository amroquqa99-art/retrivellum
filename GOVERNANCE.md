# Project Governance

## Overview

**Retrivellum** is an open-source project licensed under the [MIT License](LICENSE) and maintained on GitHub at `jeromeprince777/retrivellum`.

## Roles

### Contributors
Anyone who submits issues, documentation improvements, test fixtures, bug fixes, or feature pull requests in accordance with [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md).

### Maintainer
- **Jerome Prince** (`@jeromeprince777`) — Lead maintainer with merge authority over pull requests, release tags (`v*`), PyPI publication, and repository settings.

## Decision-Making & Workflow

1. Architectural decisions are documented as ADRs under `docs/decisions/` (beginning with [ADR 0001](docs/decisions/0001-core-architecture.md)).
2. All changes enter `main` via pull requests backed by automated CI checks (`ruff`, `pyright`, `pytest --cov=retrivellum`, `uv build`, dependency security audit, and offline RAG regression gate).
3. Core invariants — offline-first deterministic core, optional heavy ML extras, truthful attribution, and strict untrusted-data security — require explicit maintainer review before any relaxation.
