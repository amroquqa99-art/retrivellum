# CLI Reference

All commands work offline without an API server or paid LLM credentials.

## Global Options

```bash
retrivellum --help
retrivellum --version   # Prints "retrivellum 0.1.0" and exits 0
```

## Documented Exit Codes

| Exit Code | Constant | Meaning |
|---|---|---|
| `0` | `EXIT_PASS` | Command succeeded or quality gate **PASSED**. |
| `1` | `EXIT_FAIL` | Quality gate **FAILED** (regression threshold or critical-case policy violated). |
| `2` | `EXIT_INCONCLUSIVE` | Quality gate **INCONCLUSIVE** (incompatible runs, low coverage, or missing mandatory metric). |
| `3` | `EXIT_INVALID_CONFIG` | Invalid YAML configuration, invalid CLI arguments, malformed dataset/trace, or missing query ID. |
| `4` | `EXIT_OPERATIONAL_FAILURE` | Pipeline execution or SQLite history storage failure. |

---

## Commands

### `retrivellum init`
Initialize a starter `retrivellum.yaml` policy file.
```bash
retrivellum init [--dir PATH] [--force]
```

### `retrivellum dataset validate`
Validate a JSONL dataset against `EvaluationCase` schema rules and optional corpus Unicode offsets.
```bash
retrivellum dataset validate DATASET_PATH [--corpus CORPUS_PATH] [--json]
```
Exits `3` if schema errors, duplicate `query_id`s, out-of-bounds offsets, or text mismatches exist.

### `retrivellum run`
Execute an offline deterministic pipeline run from a `PipelineRunConfig` YAML file.
```bash
retrivellum run --config CONFIG_YAML [--output RUN_JSON] [--json]
```

### `retrivellum import`
Normalize a `.json` or `.jsonl` external trace file into canonical `RunTrace` JSON.
```bash
retrivellum import TRACES_PATH [--output OUT_JSON] [--run-id ID] [--json]
```
Supports single `RunTrace` JSON, single-line `RunTrace` JSONL, `run_header` + `QueryTrace` JSONL rows, or `QueryTrace`-only JSONL rows.

### `retrivellum compare`
Compare baseline and candidate `RunTrace` runs across metrics, source-span alignment, rankings, and 15 diagnostic categories.
```bash
retrivellum compare BASELINE CANDIDATE [--dataset DATASET_JSONL] [--output OUT_JSON] [--allow-corpus-change] [--save-history] [--db HISTORY_DB] [--json]
```

### `retrivellum explain`
Inspect detailed evidence alignment links, span coverage, and stage diagnostics for a single query.
```bash
retrivellum explain --query QID [--comparison COMPARISON_JSON | --baseline BASE --candidate CAND] [--dataset DATASET_JSONL] [--json]
```

### `retrivellum report`
Render standalone offline HTML, Markdown, JSON, or Rich terminal reports.
```bash
retrivellum report [--format html|markdown|json|terminal] [--comparison COMPARISON_JSON | --baseline BASE --candidate CAND] [--dataset DATASET_JSONL] [--policy POLICY_YAML] [--output FILE] [--no-redact]
```

### `retrivellum gate`
Evaluate a comparison against a YAML policy and exit with `0` (PASS), `1` (FAIL), or `2` (INCONCLUSIVE).
```bash
retrivellum gate [--policy retrivellum.yaml] [--comparison COMPARISON_JSON | --baseline BASE --candidate CAND] [--dataset DATASET_JSONL] [--report-html FILE] [--report-md FILE] [--save-history] [--db HISTORY_DB] [--json]
```

### `retrivellum history`
List recorded comparisons from the local SQLite registry.
```bash
retrivellum history [--db .retrivellum/history.db] [--verdict PASS|FAIL|INCONCLUSIVE] [--limit 20] [--json]
```

### `retrivellum demo`
Run the bundled 32-case synthetic offline regression demo and emit `retrivellum-demo-report.html`.
```bash
retrivellum demo [--output-dir .] [--json]
```
