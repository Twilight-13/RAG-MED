"""Pooled evidence verification (eval-pool) after human review on keep/edit items."""

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from evidence_desk.eval.models import CandidateRecord, GoldSpan
from evidence_desk.eval.review import load_candidates
from evidence_desk.eval.sampling import verify_quote_in_canonical
from evidence_desk.ingestion.corpus_manifest import assert_corpus_matches, load_corpus_manifest
from evidence_desk.ingestion.models import DocumentRecord
from evidence_desk.ingestion.report import load_documents
from evidence_desk.llm.client import LLMClient
from evidence_desk.llm.config import ModelTarget
from evidence_desk.llm.rate_limit import DailyTokenBudgetExceededError, QuotaExhaustedError
from evidence_desk.retrieval.bm25_index import BM25Index
from evidence_desk.retrieval.canonical import canonical_text
from evidence_desk.retrieval.chunking import ChunkRecord, format_author_citation
from evidence_desk.retrieval.embeddings import Embedder
from evidence_desk.retrieval.hybrid import rrf_fuse
from evidence_desk.retrieval.index_io import load_chunks_jsonl
from evidence_desk.retrieval.vector_index import ExactNumpyIndex
from evidence_desk.utils.logging import get_logger

logger = get_logger(__name__)

POOL_FLAGS_CSV_COLUMNS = [
    "id",
    "type",
    "question",
    "original_pmcids",
    "other_answering_pmcids",
    "n_other_docs",
    "n_relevant_docs",
    "extra_evidence_quotes",
    "extra_source_titles",
    "extra_source_urls",
    "review_status",
    "decision_notes",
]


class _PoolChunkJudgment(BaseModel):
    chunk_num: int = Field(ge=1)
    label: Literal["yes", "partial", "no"]
    quote: str = ""


class _PoolBatchOut(BaseModel):
    judgments: list[_PoolChunkJudgment] = Field(min_length=1)


@dataclass(frozen=True)
class PoolSummary:
    """Summary counts for pooled evidence retrieval and verification."""

    reviewed_eligible: int
    processed: int
    total_extra_spans_added: int
    flagged_non_unique: int
    pool_flags_csv_path: Path
    stopped_due_to_budget: bool
    stop_reason: str = ""


def _resolve_pinned_gemini_lite(llm_client: LLMClient) -> ModelTarget:
    for role_name in ("answerer", "question_gen"):
        chain = llm_client.config.roles[role_name]
        for target in [chain.primary, *chain.fallbacks]:
            if target.provider == "gemini" and "3.5-flash-lite" in target.model:
                return target.model_copy(update={"temperature": 0.0, "max_tokens": 2048})
    return ModelTarget(
        provider="gemini", model="gemini-3.5-flash-lite", temperature=0.0, max_tokens=2048
    )


def _question_key(cand_id: str, question: str) -> str:
    q_hash = hashlib.sha256(question.strip().encode("utf-8")).hexdigest()[:16]
    return f"{cand_id}:{q_hash}"


def _pool_judge_messages(
    question: str, numbered_chunks: list[tuple[int, ChunkRecord]]
) -> list[dict[str, str]]:
    block = "\n\n".join(
        f"[{num}] ({chunk.pmcid} | {chunk.heading_path})\n{chunk.text[:1400]}"
        for num, chunk in numbered_chunks
    )
    return [
        {
            "role": "system",
            "content": (
                "You are a strict evidence annotator for a biomedical RAG benchmark. "
                "Evaluate each numbered chunk independently and return ONLY valid JSON."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\n"
                f"Chunks:\n{block}\n\n"
                "For EACH numbered chunk above, decide:\n"
                '- "yes": chunk contains sufficient evidence to answer the question directly.\n'
                '- "partial": chunk directly answers part of the question or a key sub-claim.\n'
                '- "no": chunk does not answer the question.\n'
                'For "yes" or "partial", copy ONE exact verbatim answering sentence/clause '
                "character-for-character from THAT chunk into 'quote'. For 'no', use \"\".\n"
                'Return JSON: {"judgments": [{"chunk_num": int, "label": "yes|partial|no", '
                '"quote": str}]}'
            ),
        },
    ]


def _verify_chunk_quote_to_canonical(
    quote: str,
    chunk: ChunkRecord,
    doc: DocumentRecord,
    canonical_str: str,
    label: Literal["yes", "partial"],
) -> GoldSpan | None:
    # Step 1: verify verbatim against chunk.text itself
    chunk_offsets = verify_quote_in_canonical(quote, chunk.text)
    if chunk_offsets is None:
        return None
    matched_chunk_quote = chunk.text[chunk_offsets[0] : chunk_offsets[1]]

    # Step 2: resolve canonical offsets anchored inside [chunk.start, chunk.end]
    chunk_slice = canonical_str[chunk.start : chunk.end]
    rel_offsets = verify_quote_in_canonical(matched_chunk_quote, chunk_slice)
    if rel_offsets is not None:
        start = chunk.start + rel_offsets[0]
        end = chunk.start + rel_offsets[1]
    else:
        abs_offsets = verify_quote_in_canonical(matched_chunk_quote, canonical_str)
        if abs_offsets is None:
            return None
        start, end = abs_offsets

    return GoldSpan(
        pmcid=doc.pmcid,
        start=start,
        end=end,
        quote=canonical_str[start:end],
        author_citation=format_author_citation(doc.authors),
        title=doc.title,
        journal=doc.journal,
        year=doc.year,
        doi=doc.doi,
        license=doc.license,
        article_url=doc.article_url,
        source="pooled",
        pool_label=label,
    )


def _write_pool_flags_csv(rows: list[dict[str, str | int]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=POOL_FLAGS_CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp_path.replace(out_path)


def _write_candidates_atomic(candidates: list[CandidateRecord], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for cand in candidates:
            handle.write(cand.model_dump_json() + "\n")
    tmp_path.replace(out_path)


def pool_eval_evidence(
    *,
    review_csv_path: Path,
    candidates_path: Path,
    documents_path: Path,
    corpus_manifest_path: Path,
    index_dir: Path,
    llm_client: LLMClient,
    embedder: Embedder,
    pool_flags_csv_path: Path = Path("eval/review/pool_flags.csv"),
    state_path: Path | None = None,
    bypass_cache: bool = False,
    batch_size: int = 10,
) -> PoolSummary:
    """Pool top-10 hybrid + top-10 dense evidence on keep/edit answerable rows.

    Only modifies ``extra_gold_spans`` (``source="pooled"``) and ``flags`` on
    ``CandidateRecord`` entries; never overwrites original ``gold_spans``.
    """
    if not review_csv_path.exists():
        raise FileNotFoundError(f"Review CSV not found: {review_csv_path}")

    corpus_manifest = load_corpus_manifest(corpus_manifest_path)
    corpus_sha256 = assert_corpus_matches(corpus_manifest["corpus_sha256"], documents_path)

    index_manifest_path = index_dir / "manifest.json"
    if not index_manifest_path.exists():
        raise FileNotFoundError(f"Index manifest not found: {index_manifest_path}")
    index_manifest = json.loads(index_manifest_path.read_text(encoding="utf-8"))
    if index_manifest.get("corpus_sha256") != corpus_sha256:
        raise ValueError(
            "section_256 index corpus_sha256 does not match frozen corpus_manifest.json; "
            "rebuild index"
        )
    rrf_k = int(index_manifest.get("rrf_k_default", 60))

    candidates = load_candidates(candidates_path)
    candidates_by_id = {c.id: c for c in candidates}

    # Parse reviewed keep/edit single_doc and multi_doc rows
    eligible_items: list[tuple[str, str, str]] = []  # (cand_id, active_question, status)
    with review_csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            status = (row.get("status") or "").strip().lower()
            if status not in {"keep", "edit"}:
                continue
            cand_id = (row.get("id") or "").strip()
            cand = candidates_by_id.get(cand_id)
            if cand is None or cand.type not in {"single_doc", "multi_doc"}:
                continue
            active_q = (row.get("edited_question") or "").strip() or (
                row.get("question") or cand.question
            ).strip()
            if active_q:
                eligible_items.append((cand_id, active_q, status))

    if not eligible_items:
        raise ValueError(
            "No reviewed keep/edit single_doc or multi_doc rows found in review CSV; "
            "mark status as keep or edit before running eval-pool"
        )

    docs = load_documents(documents_path)
    docs_by_pmcid = {doc.pmcid: doc for doc in docs}
    canonical_by_pmcid = {doc.pmcid: canonical_text(doc).text for doc in docs}
    chunks = load_chunks_jsonl(index_dir / "chunks.jsonl")
    vector_index = ExactNumpyIndex.load(index_dir)
    bm25_index = BM25Index.load(index_dir)
    gemini_lite_target = _resolve_pinned_gemini_lite(llm_client)

    # Load resumable pool state keyed by (cand_id, question_sha16)
    pool_state_file = state_path or Path("data/cache/eval/pool_state.jsonl")
    completed_state: dict[str, list[dict[str, object]]] = {}
    if pool_state_file.exists() and not bypass_cache:
        for line in pool_state_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
                completed_state[str(rec["key"])] = list(rec["spans"])
            except Exception:
                continue

    pool_state_file.parent.mkdir(parents=True, exist_ok=True)
    processed_count = 0
    total_extra_added = 0
    stopped_due_to_budget = False
    stop_reason = ""
    flag_rows: list[dict[str, str | int]] = []

    try:
        for cand_id, question, review_status in eligible_items:
            cand = candidates_by_id[cand_id]
            q_key = _question_key(cand_id, question)
            orig_span_keys = {(sp.pmcid, sp.start, sp.end) for sp in cand.gold_spans}
            orig_pmcids = set(cand.source_pmcids) | {sp.pmcid for sp in cand.gold_spans}

            if q_key in completed_state:
                pooled_spans = [GoldSpan.model_validate(sp) for sp in completed_state[q_key]]
            else:
                q_vec = embedder.embed_query(question)
                dense_cand = vector_index.search(q_vec, top_k=50)
                bm25_cand = bm25_index.search(question, top_k=50)
                hybrid_top10 = rrf_fuse([dense_cand, bm25_cand], k=rrf_k, top_k=10)
                dense_top10 = dense_cand[:10]

                union_indices: list[int] = []
                seen_idx: set[int] = set()
                for idx_hit, _ in [*hybrid_top10, *dense_top10]:
                    if idx_hit not in seen_idx and 0 <= idx_hit < len(chunks):
                        seen_idx.add(idx_hit)
                        union_indices.append(idx_hit)
                union_chunks = [chunks[i] for i in union_indices]

                pooled_spans = []
                seen_pooled_keys: set[tuple[str, int, int]] = set(orig_span_keys)

                for start_pos in range(0, len(union_chunks), batch_size):
                    batch = union_chunks[start_pos : start_pos + batch_size]
                    numbered = [
                        (offset + 1, chunk) for offset, chunk in enumerate(batch, start=start_pos)
                    ]
                    chunk_by_num = dict(numbered)
                    batch_out, _ = llm_client.complete_json_target(
                        "judge",
                        gemini_lite_target,
                        _pool_judge_messages(question, numbered),
                        _PoolBatchOut,
                        bypass_cache=bypass_cache,
                    )
                    for item in batch_out.judgments:
                        if item.label not in {"yes", "partial"} or not item.quote.strip():
                            continue
                        chunk = chunk_by_num.get(item.chunk_num)
                        if chunk is None:
                            continue
                        doc = docs_by_pmcid.get(chunk.pmcid)
                        canon = canonical_by_pmcid.get(chunk.pmcid)
                        if doc is None or canon is None:
                            continue
                        span = _verify_chunk_quote_to_canonical(
                            item.quote, chunk, doc, canon, item.label
                        )
                        if span is None:
                            continue
                        sp_key = (span.pmcid, span.start, span.end)
                        if sp_key in seen_pooled_keys:
                            continue
                        seen_pooled_keys.add(sp_key)
                        pooled_spans.append(span)

                # Persist completed item immediately for crash/quota resumability
                state_entry = {
                    "key": q_key,
                    "spans": [sp.model_dump() for sp in pooled_spans],
                }
                with pool_state_file.open("a", encoding="utf-8") as state_handle:
                    state_handle.write(json.dumps(state_entry) + "\n")
                completed_state[q_key] = list(state_entry["spans"])

            # Never overwrite cand.gold_spans; merge new deduplicated pooled spans only
            existing_extra_keys = {(sp.pmcid, sp.start, sp.end) for sp in cand.extra_gold_spans}
            merged_extras = list(cand.extra_gold_spans)
            for sp in pooled_spans:
                sp_key = (sp.pmcid, sp.start, sp.end)
                if sp_key not in orig_span_keys and sp_key not in existing_extra_keys:
                    existing_extra_keys.add(sp_key)
                    merged_extras.append(sp)
                    total_extra_added += 1

            other_pmcids = sorted({sp.pmcid for sp in merged_extras} - orig_pmcids)
            all_relevant_pmcids = orig_pmcids | {sp.pmcid for sp in merged_extras}
            updated_flags = [f for f in cand.flags if f != "non_unique"]
            if len(other_pmcids) >= 3:
                updated_flags.append("non_unique")
                other_spans = [sp for sp in merged_extras if sp.pmcid in set(other_pmcids)]
                flag_rows.append(
                    {
                        "id": cand.id,
                        "type": cand.type,
                        "question": question,
                        "original_pmcids": "; ".join(sorted(orig_pmcids)),
                        "other_answering_pmcids": "; ".join(other_pmcids),
                        "n_other_docs": len(other_pmcids),
                        "n_relevant_docs": len(all_relevant_pmcids),
                        "extra_evidence_quotes": " | ".join(
                            f"[{sp.pmcid} ({sp.pool_label})] {sp.quote}" for sp in other_spans
                        ),
                        "extra_source_titles": " | ".join(
                            dict.fromkeys(sp.title for sp in other_spans)
                        ),
                        "extra_source_urls": " | ".join(
                            dict.fromkeys(sp.article_url for sp in other_spans)
                        ),
                        "review_status": review_status,
                        "decision_notes": "",
                    }
                )

            cand.extra_gold_spans = merged_extras
            cand.flags = updated_flags
            processed_count += 1
            if processed_count % 10 == 0:
                _write_candidates_atomic(candidates, candidates_path)

    except (DailyTokenBudgetExceededError, QuotaExhaustedError) as exc:
        stopped_due_to_budget = True
        stop_reason = str(exc)
        logger.warning(
            "eval-pool stopped gracefully on quota/budget floor",
            extra={"processed": processed_count, "reason": stop_reason},
        )

    _write_candidates_atomic(candidates, candidates_path)
    _write_pool_flags_csv(flag_rows, pool_flags_csv_path)
    return PoolSummary(
        reviewed_eligible=len(eligible_items),
        processed=processed_count,
        total_extra_spans_added=total_extra_added,
        flagged_non_unique=len(flag_rows),
        pool_flags_csv_path=pool_flags_csv_path,
        stopped_due_to_budget=stopped_due_to_budget,
        stop_reason=stop_reason,
    )
