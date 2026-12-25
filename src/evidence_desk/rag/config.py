"""Pipeline configuration loading and SMOKE-safe `make adopt-selected`."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from evidence_desk.retrieval.bm25_index import BM25Backend
from evidence_desk.retrieval.embeddings import DEFAULT_EMBED_MODEL
from evidence_desk.retrieval.index_io import SearchMode

PromptVariant = Literal["A", "B", "C", "D", "E"]
RenderMode = Literal["evidence_list", "claims"]


class PipelineRetrievalConfig(BaseModel):
    """Retrieval settings used by the RAG answer generator."""

    chunker: str = "section_256"
    index_ref: str | None = None
    embedding_model: str = DEFAULT_EMBED_MODEL
    mode: SearchMode = "hybrid"
    bm25_backend: BM25Backend = "bm25s"
    reranker: str | None = None
    per_doc_cap: int | None = Field(default=None, ge=1)
    top_k: int = Field(default=5, ge=1)
    fusion_pool_k: int = Field(default=30, ge=1)
    rerank_pool_k: int = Field(default=30, ge=1)
    rrf_k: int = Field(default=60, ge=0)

    def resolved_index_ref(self) -> str:
        return self.index_ref or self.chunker


class PipelineAnswererConfig(BaseModel):
    """Answerer role and prompt settings."""

    role: Literal["answerer"] = "answerer"
    prompt_variant: PromptVariant = "B"
    allow_failover: bool = False
    render_mode: RenderMode = "evidence_list"
    strict_rendering: bool = False
    min_quote_words: int = Field(default=4, ge=1)
    max_quote_words: int = Field(default=80, ge=10)
    display_quote_words: int = Field(default=25, ge=5)


class PipelineGateConfig(BaseModel):
    """Optional retrieval cosine gate settings."""

    enabled: bool = False
    threshold: float = 0.0
    config_path: Path = Field(default=Path("configs/gate.yaml"))


class PipelineConfig(BaseModel):
    """Top-level pipeline config loaded from configs/pipeline.yaml."""

    retrieval: PipelineRetrievalConfig = Field(default_factory=PipelineRetrievalConfig)
    answerer: PipelineAnswererConfig = Field(default_factory=PipelineAnswererConfig)
    gate: PipelineGateConfig = Field(default_factory=PipelineGateConfig)
    queries_log_path: Path = Field(default=Path("logs/queries.jsonl"))


def load_pipeline_config(path: Path = Path("configs/pipeline.yaml")) -> PipelineConfig:
    """Load and validate configs/pipeline.yaml."""
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return PipelineConfig.model_validate(raw)


def save_pipeline_config(cfg: PipelineConfig, path: Path = Path("configs/pipeline.yaml")) -> Path:
    """Atomically write PipelineConfig to YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
    tmp.replace(path)
    return path


def adopt_selected_config(
    *,
    selected_yaml_path: Path = Path("configs/experiments/selected.yaml"),
    pipeline_yaml_path: Path = Path("configs/pipeline.yaml"),
) -> PipelineConfig:
    """Copy a non-SMOKE selected.yaml retrieval config into pipeline.yaml."""
    if not selected_yaml_path.exists():
        raise FileNotFoundError(
            f"Selected config file not found: {selected_yaml_path}. "
            "Run `make run-stages` on eval/dev.jsonl first."
        )
    raw_text = selected_yaml_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML structure in {selected_yaml_path}")

    is_smoke_stamped = (
        bool(data.get("smoke_only", False))
        or "SMOKE -" in raw_text.upper()
        or any("smoke" in str(data.get(key, "")).lower() for key in ("label", "split", "stage"))
    )
    if is_smoke_stamped:
        raise ValueError(
            f"Refusing to adopt '{selected_yaml_path}': file carries a SMOKE stamp. "
            "Run `make run-stages` on the real dev split before adopting."
        )
    sel = data.get("selected")
    if not isinstance(sel, dict):
        raise ValueError(f"Missing 'selected' mapping in {selected_yaml_path}")

    cfg = (
        load_pipeline_config(pipeline_yaml_path)
        if pipeline_yaml_path.exists()
        else PipelineConfig()
    )
    updated_retrieval = PipelineRetrievalConfig(
        chunker=str(sel["chunker"]),
        index_ref=sel.get("index_ref"),
        embedding_model=str(sel.get("embedding_model", DEFAULT_EMBED_MODEL)),
        mode=sel.get("mode", "hybrid"),
        bm25_backend=sel.get("bm25_backend", "bm25s"),
        reranker=sel.get("reranker"),
        per_doc_cap=sel.get("per_doc_cap"),
        top_k=int(cfg.retrieval.top_k),
        fusion_pool_k=int(sel.get("fusion_pool_k", 30)),
        rerank_pool_k=int(sel.get("rerank_pool_k", 30)),
        rrf_k=int(sel.get("rrf_k", 60)),
    )
    updated = cfg.model_copy(update={"retrieval": updated_retrieval})
    save_pipeline_config(updated, pipeline_yaml_path)
    return updated
