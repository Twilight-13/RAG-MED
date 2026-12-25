"""End-to-end cited RAG answer generation with refusal checks and JSONL logging."""

import json
import time
from datetime import UTC, datetime
from pathlib import Path

from evidence_desk.llm.client import LLMClient
from evidence_desk.llm.config import ModelTarget
from evidence_desk.rag.config import PipelineConfig, PromptVariant
from evidence_desk.rag.models import LLMAnswerOutput, LLMClaimAnswerOutput, RAGResponse
from evidence_desk.rag.prompts import build_answer_messages
from evidence_desk.rag.verify import (
    DEFAULT_REFUSAL_TEXT,
    append_disclaimer,
    verify_and_finalize_answer,
    verify_and_finalize_claim_answer,
)
from evidence_desk.retrieval.embeddings import Embedder
from evidence_desk.retrieval.index_io import LoadedSearchIndex, load_search_index
from evidence_desk.retrieval.reranker import Reranker
from evidence_desk.utils.logging import get_run_id


def _append_query_log(log_path: Path, response: RAGResponse) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "run_id": get_run_id(),
        "prompt_variant": response.prompt_variant,
        "provider": response.provider,
        "model": response.model,
        "failover_used": response.failover_used,
        "invalid_for_eval": response.invalid_for_eval,
        "gate_blocked": response.gate_blocked,
        "answerable": response.answerable,
        "refusal_reason": response.refusal_reason,
        "raw_citation_count": response.raw_citation_count,
        "valid_citation_count": response.valid_citation_count,
        "sentence_citation_coverage": response.sentence_citation_coverage,
        "raw_sentence_citation_coverage": response.raw_sentence_citation_coverage,
        "removed_uncited_sentences": response.removed_uncited_sentences,
        "strict_rendered_refusal": response.strict_rendered_refusal,
        "flags": response.flags,
        "top1_dense_cosine": response.top1_dense_cosine,
        "prompt_tokens": response.prompt_tokens,
        "completion_tokens": response.completion_tokens,
        "total_tokens": response.total_tokens,
        "stage_timings_ms": response.timings_ms,
    }
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def answer_question(
    question: str,
    *,
    pipeline_config: PipelineConfig,
    llm_client: LLMClient,
    loaded_index: LoadedSearchIndex | None = None,
    index_base_dir: Path = Path("data/indexes"),
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    prompt_variant: PromptVariant | None = None,
    pinned_target: ModelTarget | None = None,
    allow_failover: bool | None = None,
    bypass_cache: bool = False,
    log_query: bool = True,
) -> RAGResponse:
    """Retrieve passages, run answerer role, verify citations deterministically, and log."""
    total_start = time.perf_counter()
    ret_cfg = pipeline_config.retrieval
    variant: PromptVariant = prompt_variant or pipeline_config.answerer.prompt_variant
    eff_failover = (
        pipeline_config.answerer.allow_failover if allow_failover is None else allow_failover
    )
    if pinned_target is not None:
        eff_failover = False

    active_index = loaded_index or load_search_index(
        index_base_dir / ret_cfg.resolved_index_ref(),
        mode=ret_cfg.mode,
        bm25_backend=ret_cfg.bm25_backend,
        embedder=embedder,
        reranker=reranker,
        rerank_model=ret_cfg.reranker,
        warm=True,
        need_dense_for_telemetry=True,
    )

    search_res = active_index.search(
        question,
        top_k=ret_cfg.top_k,
        mode=ret_cfg.mode,
        rrf_k=ret_cfg.rrf_k,
        fusion_pool_k=ret_cfg.fusion_pool_k,
        rerank_pool_k=ret_cfg.rerank_pool_k,
        per_doc_cap=ret_cfg.per_doc_cap,
        return_dense_top1=True,
        include_load_in_total=False,
    )
    chunks = [h.chunk for h in search_res.hits]
    chunk_ids = [h.chunk.chunk_id for h in search_res.hits]
    scores = [round(float(h.score), 6) for h in search_res.hits]
    top1_cos = (
        round(float(search_res.top1_dense_cosine), 6)
        if search_res.top1_dense_cosine is not None
        else None
    )

    # Optional retrieval cosine gate (skips LLM call when enabled and below threshold)
    if (
        pipeline_config.gate.enabled
        and top1_cos is not None
        and top1_cos < pipeline_config.gate.threshold
    ):
        body = DEFAULT_REFUSAL_TEXT["not_in_sources"]
        timings = {
            **search_res.timings_ms,
            "llm_ms": 0.0,
            "verify_ms": 0.0,
            "total_ms": round((time.perf_counter() - total_start) * 1000.0, 2),
        }
        resp = RAGResponse(
            question=question,
            answerable=False,
            refusal_reason="not_in_sources",
            body_answer=body,
            answer=append_disclaimer(body),
            citations=[],
            retrieved_chunk_ids=chunk_ids,
            retrieved_scores=scores,
            top1_dense_cosine=top1_cos,
            timings_ms=timings,
            prompt_variant=variant,
            flags=["blocked_by_retrieval_gate"],
            gate_blocked=True,
        )
        if log_query:
            _append_query_log(pipeline_config.queries_log_path, resp)
        return resp

    messages = build_answer_messages(question, chunks, variant=variant)
    llm_start = time.perf_counter()
    schema_cls = LLMClaimAnswerOutput if variant == "E" else LLMAnswerOutput
    if pinned_target is not None:
        llm_out, llm_resp = llm_client.complete_json_target(
            "answerer",
            pinned_target,
            messages,
            schema_cls,
            bypass_cache=bypass_cache,
        )
    else:
        llm_out, llm_resp = llm_client.complete_json(
            "answerer",
            messages,
            schema_cls,
            allow_failover=eff_failover,
            bypass_cache=bypass_cache,
        )
    llm_ms = (time.perf_counter() - llm_start) * 1000.0

    verify_start = time.perf_counter()
    if variant == "E":
        assert isinstance(llm_out, LLMClaimAnswerOutput)
        verified = verify_and_finalize_claim_answer(
            llm_out,
            chunks,
            min_quote_words=pipeline_config.answerer.min_quote_words,
            max_quote_words=pipeline_config.answerer.max_quote_words,
            display_quote_words=pipeline_config.answerer.display_quote_words,
        )
        eff_render_mode = "claims"
    else:
        assert isinstance(llm_out, LLMAnswerOutput)
        verified = verify_and_finalize_answer(
            llm_out,
            chunks,
            min_quote_words=pipeline_config.answerer.min_quote_words,
            max_quote_words=pipeline_config.answerer.max_quote_words,
            display_quote_words=pipeline_config.answerer.display_quote_words,
            strict_rendering=pipeline_config.answerer.strict_rendering,
        )
        eff_render_mode = pipeline_config.answerer.render_mode
    verify_ms = (time.perf_counter() - verify_start) * 1000.0
    total_ms = (time.perf_counter() - total_start) * 1000.0

    flags = list(verified.flags)
    invalid_for_eval = False
    if llm_resp.failover_used:
        flags.append("failover_used")
        if not eff_failover:
            invalid_for_eval = True

    timings = {
        **search_res.timings_ms,
        "llm_ms": round(llm_ms, 2),
        "verify_ms": round(verify_ms, 2),
        "total_ms": round(total_ms, 2),
    }
    resp = RAGResponse(
        question=question,
        answerable=verified.answerable,
        refusal_reason=verified.refusal_reason,
        body_answer=verified.body_answer,
        answer=verified.final_answer,
        citations=verified.citations,
        retrieved_chunk_ids=chunk_ids,
        retrieved_scores=scores,
        top1_dense_cosine=top1_cos,
        timings_ms=timings,
        prompt_tokens=llm_resp.prompt_tokens,
        completion_tokens=llm_resp.completion_tokens,
        total_tokens=llm_resp.total_tokens,
        provider=llm_resp.provider,
        model=llm_resp.model,
        failover_used=llm_resp.failover_used,
        prompt_variant=variant,
        flags=flags,
        raw_citation_count=verified.raw_citation_count,
        valid_citation_count=verified.valid_citation_count,
        sentence_count=verified.sentence_count,
        cited_sentence_count=verified.cited_sentence_count,
        sentence_citation_coverage=verified.sentence_citation_coverage,
        raw_sentence_count=verified.raw_sentence_count,
        raw_cited_sentence_count=verified.raw_cited_sentence_count,
        raw_sentence_citation_coverage=verified.raw_sentence_citation_coverage,
        removed_uncited_sentences=verified.removed_uncited_sentences,
        strict_rendered_refusal=verified.strict_rendered_refusal,
        claims=verified.claims,
        total_claims_emitted=verified.total_claims_emitted,
        claims_removed=verified.claims_removed,
        render_mode=eff_render_mode,
        evidence_list=verified.evidence_list,
        invalid_for_eval=invalid_for_eval,
    )
    if log_query:
        _append_query_log(pipeline_config.queries_log_path, resp)
    return resp
