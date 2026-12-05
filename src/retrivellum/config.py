"""Configuration loading and runtime settings for Retrivellum."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from retrivellum.security.guards import (
    SecurityGuardError,
    enforce_file_size_limit,
    ensure_safe_path,
)


class ConfigLoadError(ValueError):
    """Raised when a pipeline run configuration file is malformed or invalid."""


class RuntimeSettings(BaseModel):
    """Environment-backed runtime and safety settings."""

    model_config = ConfigDict(extra="forbid")

    offline: bool = True
    allow_paid_inference: bool = False
    redact_secrets: bool = True
    history_db_path: Path = Path(".retrivellum/history.db")

    @classmethod
    def from_env(cls) -> RuntimeSettings:
        """Load runtime settings from RETRIVELLUM_* environment variables."""
        offline_raw = os.getenv("RETRIVELLUM_OFFLINE", "true").strip().lower()
        paid_raw = os.getenv("RETRIVELLUM_ALLOW_PAID_INFERENCE", "false").strip().lower()
        redact_raw = os.getenv("RETRIVELLUM_REDACT_SECRETS", "true").strip().lower()
        db_raw = os.getenv("RETRIVELLUM_HISTORY_DB", ".retrivellum/history.db").strip()
        return cls(
            offline=offline_raw not in {"0", "false", "no", "off"},
            allow_paid_inference=paid_raw in {"1", "true", "yes", "on"},
            redact_secrets=redact_raw not in {"0", "false", "no", "off"},
            history_db_path=Path(db_raw),
        )


class PipelineRunConfig(BaseModel):
    """Declarative YAML configuration for executing a local/reference RAG run."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    run_id: str
    dataset_path: Path
    corpus_path: Path
    output_path: Path | None = None
    retrieval_strategy: Literal["keyword", "vector", "hybrid", "degraded"] = "hybrid"
    chunk_size: int = Field(default=280, gt=20)
    chunk_overlap: int = Field(default=60, ge=0)
    top_k: int = Field(default=5, gt=0)
    use_reranker: bool = True
    rerank_top_k: int = Field(default=4, gt=0)
    max_context_chunks: int = Field(default=4, gt=0)
    generation_mode: Literal["deterministic_mock", "litellm"] = "deterministic_mock"
    embedding_model: str = "retrivellum-deterministic-hash-v1"
    generation_model: str = "retrivellum-deterministic-extractive-v1"
    prompt_template_version: str = "v1"
    simulate_reranker_drop_doc: str | None = None
    simulate_context_truncation: bool = False
    simulate_latency_multiplier: float = Field(default=1.0, gt=0.0)


def load_run_config_yaml(
    path: Path,
    *,
    base_dir: Path | None = None,
    max_bytes: int | None = None,
) -> PipelineRunConfig:
    """Safely load and validate a PipelineRunConfig YAML file."""
    try:
        safe_path = ensure_safe_path(path, base_dir=base_dir)
        enforce_file_size_limit(safe_path, max_bytes=max_bytes)
    except (FileNotFoundError, SecurityGuardError) as exc:
        raise ConfigLoadError(str(exc)) from exc

    try:
        raw = yaml.safe_load(safe_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        msg = f"Malformed YAML in '{safe_path}': {exc}"
        raise ConfigLoadError(msg) from exc

    if not isinstance(raw, dict):
        msg = f"Run config '{safe_path}' must be a YAML mapping"
        raise ConfigLoadError(msg)

    try:
        cfg = PipelineRunConfig.model_validate(raw)
    except ValidationError as exc:
        msg = f"Invalid run config '{safe_path}': {exc}"
        raise ConfigLoadError(msg) from exc

    if cfg.chunk_overlap >= cfg.chunk_size:
        msg = f"chunk_overlap ({cfg.chunk_overlap}) must be < chunk_size ({cfg.chunk_size})"
        raise ConfigLoadError(msg)

    # Resolve relative dataset/corpus paths relative to config file directory if not found in CWD
    cfg_dir = safe_path.parent
    resolved_updates: dict[str, Path] = {}
    if not cfg.dataset_path.is_absolute() and not cfg.dataset_path.exists():
        candidate_ds = (cfg_dir / cfg.dataset_path).resolve()
        if candidate_ds.exists():
            resolved_updates["dataset_path"] = candidate_ds
    if not cfg.corpus_path.is_absolute() and not cfg.corpus_path.exists():
        candidate_cp = (cfg_dir / cfg.corpus_path).resolve()
        if candidate_cp.exists():
            resolved_updates["corpus_path"] = candidate_cp
    if resolved_updates:
        cfg = cfg.model_copy(update=resolved_updates)
    return cfg
