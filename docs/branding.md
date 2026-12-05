# Retrivellum Branding & Migration Record

## Overview

- **Product Name:** Retrivellum
- **Previous Working Name:** RAGDiff (`ragdiff` / `rag-diff`)
- **Tagline:** *Every retrieval change. Explained.*
- **Target Release:** `v0.1.0`
- **License:** MIT
- **Repository:** `https://github.com/jeromeprince777/retrivellum`
- **Owner:** `jeromeprince777` (Jerome Prince)

## Name Availability Verification (2026-12-05)

All public registries and search checks were executed prior to repository bootstrap:

| Surface | Query / Endpoint | Result | Status |
|---|---|---|---|
| GitHub | `gh search repos "retrivellum"` | Only `jeromeprince777/retrivellum` (empty repo created 2026-12-05T14:47:22Z) | Available / Owned |
| PyPI | `GET https://pypi.org/pypi/retrivellum/json` | HTTP `404 Not Found` | Available |
| npm | `GET https://registry.npmjs.org/retrivellum` | HTTP `404 Not Found` | Available |
| Public Web & Trademarks | Web search for `"retrivellum"` across registries | No conflicting product, package, or trademark registration found | Clear |

## Canonical Naming Convention

| Artifact / Identifier | Canonical Value |
|---|---|
| GitHub repository | `retrivellum` |
| Python distribution | `retrivellum` |
| Python import package | `retrivellum` |
| CLI executable | `retrivellum` |
| Environment variable prefix | `RETRIVELLUM_` |
| Configuration file | `retrivellum.yaml` |
| Docker image | `retrivellum` |
| Documentation title | `Retrivellum` |
| Release title | `Retrivellum v0.1.0` |
| Git tag | `v0.1.0` |

## Migration History (`RAGDiff` -> `Retrivellum`)

1. Early design notes used the working title **RAGDiff** (`ragdiff`, `rag-diff`).
2. Before initial code publication, the project was permanently named **Retrivellum** (*retrieval* + *vellum* — an archival record of every retrieval change).
3. No prior `jeromeprince777/ragdiff` GitHub repository or published PyPI/npm package existed (`gh repo view jeromeprince777/ragdiff` returned HTTP 404). Therefore, no downstream package deprecation shim was required.
4. Historical references to `RAGDiff` are retained only in this migration document to explain project origin. All active code, schemas, CLI commands, configuration files, environment variables, and CI workflows use `retrivellum` / `RETRIVELLUM_`.
