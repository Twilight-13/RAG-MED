"""Offline unit tests for Step 4b staged pipeline, hash lock, and paraphrase generation."""

import json
from pathlib import Path

import httpx
import pytest
import yaml

from evidence_desk.eval.experiments import (
    ConfigEvalResult,
    RetrievalVariantConfig,
    format_config_id,
    select_stage_winner,
)
from evidence_desk.eval.models import EvalExample, GoldSpan
from evidence_desk.eval.paraphrase import generate_paraphrase_set
from evidence_desk.eval.retrieval_metrics import AnswerableQueryMetrics
from evidence_desk.eval.stages import (
    DEFAULT_CHUNKING_NAMES,
    run_final_test_pipeline,
    run_staged_pipeline,
)
from evidence_desk.ingestion.corpus_manifest import write_corpus_manifest
from evidence_desk.ingestion.models import DocumentRecord, LicenseInfo, Section
from evidence_desk.llm.client import LLMClient
from evidence_desk.llm.config import (
    LLMConfig,
    ModelQuotaOverride,
    ModelTarget,
    ProviderConfig,
    RoleChainConfig,
)
from evidence_desk.llm.rate_limit import ProviderRateLimiter
from evidence_desk.retrieval.bm25_index import BM25Index, BM25SIndex, load_lexical_index
from evidence_desk.retrieval.chunking import ChunkingConfig
from evidence_desk.retrieval.embeddings import FakeEmbedder
from evidence_desk.retrieval.index_io import build_index, load_search_index
from evidence_desk.retrieval.reranker import FakeReranker

_LICENSE = LicenseInfo(type="CC BY", url="https://creativecommons.org/licenses/by/4.0/")


def _make_dummy_result(
    config_id: str,
    *,
    per_query_mrr: list[float],
    total_p95_ms: float,
    index_bytes: int,
) -> ConfigEvalResult:
    cfg = RetrievalVariantConfig(
        config_id=config_id,
        chunker="section_256",
        mode="hybrid",
        top_k=10,
    )
    ans = {
        f"q{i}": AnswerableQueryMetrics(
            question_id=f"q{i}",
            question_type="single_doc",
            span_hit_at_1=1.0 if m == 1.0 else 0.0,
            span_hit_at_3=1.0 if m >= 1 / 3 else 0.0,
            span_hit_at_5=1.0 if m >= 0.2 else 0.0,
            span_hit_at_10=1.0 if m > 0.0 else 0.0,
            doc_hit_at_1=1.0 if m == 1.0 else 0.0,
            doc_hit_at_3=1.0 if m >= 1 / 3 else 0.0,
            doc_hit_at_5=1.0 if m >= 0.2 else 0.0,
            doc_hit_at_10=1.0 if m > 0.0 else 0.0,
            span_mrr=m,
            doc_mrr=m,
            ndcg_at_10=m,
            first_span_hit_rank=1 if m == 1.0 else None,
            first_doc_hit_rank=1 if m == 1.0 else None,
        )
        for i, m in enumerate(per_query_mrr)
    }
    mean_mrr = sum(per_query_mrr) / len(per_query_mrr)
    return ConfigEvalResult(
        stage="stage_b",
        split_name="dev",
        is_smoke=False,
        config=cfg,
        corpus_sha256="abc",
        eval_file_sha256="def",
        git_sha="000",
        git_dirty=False,
        chunk_config={},
        index_throughput={},
        answerable_metrics=ans,
        index_bytes=index_bytes,
        metric_summaries={
            "span_mrr": {"mean": round(mean_mrr, 4), "ci_low": 0.0, "ci_high": 1.0},
        },
        latency_summary={
            "embed": {"p50_ms": 1.0, "p95_ms": 1.5},
            "dense": {"p50_ms": 1.0, "p95_ms": 1.5},
            "bm25": {"p50_ms": 1.0, "p95_ms": 1.5},
            "fusion": {"p50_ms": 0.2, "p95_ms": 0.4},
            "rerank": {"p50_ms": 0.0, "p95_ms": 0.0},
            "total": {"p50_ms": total_p95_ms * 0.7, "p95_ms": total_p95_ms},
            "cpu": {"p50_ms": total_p95_ms * 0.6, "p95_ms": total_p95_ms * 0.9},
        },
    )


def test_format_config_id_and_noise_aware_selection() -> None:
    cid = format_config_id(
        "section_256",
        "BAAI/bge-small-en-v1.5",
        "hybrid+rerank",
        reranker="Xenova/ms-marco-MiniLM-L-6-v2",
        rerank_pool_k=20,
        per_doc_cap=2,
        bm25_backend="bm25s",
    )
    assert "ms-marco-minilm-l-6-v2" in cid
    assert "pool20" in cid
    assert "cap2" in cid
    assert cid.endswith("__bm25s")

    # Peak has slightly higher MRR (0.60) and high p95 (90ms).
    # Fast config (0.55) differs only on 1 item -> diff CI includes 0 -> picked by lower p95.
    # Tied fast config with smaller index_bytes wins tie-break.
    # Clearly inferior config (0.0 on all queries) has negative CI strictly below 0 -> excluded.
    peak = _make_dummy_result(
        "peak_slow",
        per_query_mrr=[1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0],
        total_p95_ms=90.0,
        index_bytes=5000,
    )
    fast_big = _make_dummy_result(
        "within_noise_fast_big",
        per_query_mrr=[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0],
        total_p95_ms=12.0,
        index_bytes=4000,
    )
    fast_small = _make_dummy_result(
        "within_noise_fast_small",
        per_query_mrr=[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0],
        total_p95_ms=12.0,
        index_bytes=1000,
    )
    much_worse = _make_dummy_result(
        "strictly_worse_ultrafast",
        per_query_mrr=[0.0] * 10,
        total_p95_ms=2.0,
        index_bytes=500,
    )

    trace = select_stage_winner([peak, fast_big, fast_small, much_worse], bootstrap_resamples=500)
    assert trace.best_mrr_config_id == "peak_slow"
    assert "strictly_worse_ultrafast" not in trace.within_noise_config_ids
    assert set(trace.within_noise_config_ids) == {
        "peak_slow",
        "within_noise_fast_big",
        "within_noise_fast_small",
    }
    assert trace.winner_config_id == "within_noise_fast_small"


def _build_synthetic_workspace(tmp_path: Path) -> tuple[Path, Path, Path, Path, str]:
    docs = [
        DocumentRecord(
            pmcid="PMC901",
            title="Levodopa response in Parkinson disease",
            authors=["Alice Smith"],
            journal="J Neurol",
            year=2025,
            article_type="review-article",
            license=_LICENSE,
            article_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC901/",
            inclusion_reason="preferred_type=review-article",
            sections=[
                Section(
                    heading="Results",
                    text=(
                        "Levodopa combined with carbidopa improved motor UPDRS scores by "
                        "24 points across early-stage cohorts over 12 months."
                    ),
                )
            ],
        ),
        DocumentRecord(
            pmcid="PMC902",
            title="Orthostatic hypotension therapy",
            authors=["Bob Jones"],
            journal="Mov Disord",
            year=2024,
            article_type="review-article",
            license=_LICENSE,
            article_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC902/",
            inclusion_reason="preferred_type=review-article",
            sections=[
                Section(
                    heading="Management",
                    text=(
                        "Midodrine increased standing systolic blood pressure by 18 mmHg "
                        "in neurogenic orthostatic hypotension trials."
                    ),
                )
            ],
        ),
        DocumentRecord(
            pmcid="PMC903",
            title="Subthalamic stimulation outcomes",
            authors=["Cara Lee"],
            journal="Brain",
            year=2023,
            article_type="review-article",
            license=_LICENSE,
            article_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC903/",
            inclusion_reason="preferred_type=review-article",
            sections=[
                Section(
                    heading="Outcomes",
                    text=(
                        "Bilateral subthalamic nucleus deep brain stimulation reduced off-time "
                        "duration by 4.2 hours daily compared with medical therapy."
                    ),
                )
            ],
        ),
    ]
    docs_path = tmp_path / "documents.jsonl"
    docs_path.write_text("\n".join(d.model_dump_json() for d in docs) + "\n", encoding="utf-8")
    cm_path = tmp_path / "corpus_manifest.json"
    cm = write_corpus_manifest(
        docs_path,
        cm_path,
        excluded_by_reason={},
        topic="Parkinson's disease",
        min_words=0,
        exclude_article_types=[],
        license_allowlist=["CC BY", "CC0"],
    )
    corpus_sha = cm["corpus_sha256"]

    cfg_dir = tmp_path / "chunk_cfgs"
    cfg_dir.mkdir()
    index_base = tmp_path / "indexes"
    fake_emb = FakeEmbedder(dimension=64, model_name="BAAI/bge-small-en-v1.5")

    for name in DEFAULT_CHUNKING_NAMES:
        strategy = "fixed" if name.startswith("fixed") else "section"
        max_tok = 64 if "512" in name else 32
        prepend = "noheader" not in name
        c_cfg = ChunkingConfig(
            name=name,
            strategy=strategy,
            max_tokens=max_tok,
            overlap_tokens=4,
            prepend_header=prepend,
        )
        (cfg_dir / f"{name}.yaml").write_text(
            yaml.safe_dump(c_cfg.model_dump(), sort_keys=False), encoding="utf-8"
        )
        build_index(
            documents_path=docs_path,
            chunking_config=c_cfg,
            out_dir=index_base / name,
            embedder=fake_emb,
        )
    return docs_path, cm_path, cfg_dir, index_base, corpus_sha


def _make_eval_rows(corpus_sha: str, split: str = "dev") -> list[EvalExample]:
    def _span(pmcid: str, quote: str) -> GoldSpan:
        return GoldSpan(
            pmcid=pmcid,
            start=8,
            end=48,
            quote=quote,
            author_citation="Author et al.",
            title=f"Title {pmcid}",
            journal="J Neurol",
            year=2025,
            doi=f"10.1000/{pmcid}",
            license=_LICENSE,
            article_url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
        )

    return [
        EvalExample(
            id="ex_1",
            split=split,
            type="single_doc",
            question="How much did levodopa plus carbidopa improve UPDRS motor scores?",
            reference_answer="By 24 points over 12 months.",
            gold_spans=[
                _span(
                    "PMC901",
                    "Levodopa combined with carbidopa improved motor UPDRS scores by 24 points",
                )
            ],
            corpus_sha256=corpus_sha,
            generator_provider="groq",
            generator_model="openai/gpt-oss-120b",
        ),
        EvalExample(
            id="ex_2",
            split=split,
            type="single_doc",
            question="By how much did midodrine raise standing systolic blood pressure?",
            reference_answer="By 18 mmHg.",
            gold_spans=[
                _span(
                    "PMC902",
                    "Midodrine increased standing systolic blood pressure by 18 mmHg",
                )
            ],
            corpus_sha256=corpus_sha,
            generator_provider="groq",
            generator_model="openai/gpt-oss-120b",
        ),
        EvalExample(
            id="ex_3",
            split=split,
            type="unanswerable_adjacent",
            subtype="unanswerable_hard",
            question="What is the cash pharmacy price of carbidopa in Munich?",
            corpus_sha256=corpus_sha,
            generator_provider="groq",
            generator_model="openai/gpt-oss-120b",
        ),
    ]


def test_staged_pipeline_and_final_test_lock_offline(tmp_path: Path) -> None:
    docs_path, cm_path, cfg_dir, index_base, corpus_sha = _build_synthetic_workspace(tmp_path)
    smoke_path = tmp_path / "smoke.jsonl"
    smoke_rows = _make_eval_rows(corpus_sha, split="dev")
    smoke_path.write_text(
        "\n".join(r.model_dump_json() for r in smoke_rows) + "\n", encoding="utf-8"
    )

    # Fail fast when eval file does not exist
    with pytest.raises(FileNotFoundError, match="eval-finalize"):
        run_staged_pipeline(
            eval_file_path=tmp_path / "missing_dev.jsonl",
            corpus_manifest_path=cm_path,
            documents_path=docs_path,
            chunking_configs_dir=cfg_dir,
            index_base_dir=index_base,
            mlruns_dir=tmp_path / "mlruns",
            out_results_dir=tmp_path / "results",
            selected_yaml_path=tmp_path / "selected.yaml",
            is_smoke=False,
        )

    fake_emb = FakeEmbedder(dimension=64, model_name="BAAI/bge-small-en-v1.5")
    fake_rr = FakeReranker()
    results_dir = tmp_path / "results"
    selected_yaml = tmp_path / "selected.yaml"

    summary = run_staged_pipeline(
        eval_file_path=smoke_path,
        corpus_manifest_path=cm_path,
        documents_path=docs_path,
        chunking_configs_dir=cfg_dir,
        index_base_dir=index_base,
        mlruns_dir=tmp_path / "mlruns",
        out_results_dir=results_dir,
        selected_yaml_path=selected_yaml,
        is_smoke=True,
        bootstrap_resamples=100,
        embedder_override=fake_emb,
        reranker_override=fake_rr,
    )
    assert summary.is_smoke is True
    assert selected_yaml.exists()
    assert set(summary.stage_traces.keys()) == {"stage_a", "stage_b_pre", "stage_b", "stage_c"}
    stage_b_md = (results_dir / "smoke_stage_b.md").read_text(encoding="utf-8")
    assert "SMOKE - harness check only" in stage_b_md
    assert "## Paraphrase-Aware Selection Trace" in stage_b_md
    assert "Latency Tie Tolerance:" in stage_b_md
    assert "## Reranking Latency Cost by `rerank_pool_k`" in stage_b_md
    assert "Per-query CPU estimate" in stage_b_md

    # Build paraphrased smoke file and verify run_final_test_pipeline lock + --force + table
    para_path = tmp_path / "smoke_paraphrased.jsonl"
    para_rows = list(smoke_rows)
    para_rows[0] = para_rows[0].model_copy(
        update={"question": "What UPDRS change occurred under levodopa-carbidopa?"}
    )
    para_path.write_text("\n".join(r.model_dump_json() for r in para_rows) + "\n", encoding="utf-8")

    lock_path = tmp_path / "final_test.lock.json"
    lock_1 = run_final_test_pipeline(
        selected_yaml_path=selected_yaml,
        eval_file_path=smoke_path,
        paraphrased_file_path=para_path,
        lock_file_path=lock_path,
        corpus_manifest_path=cm_path,
        documents_path=docs_path,
        index_base_dir=index_base,
        mlruns_dir=tmp_path / "mlruns",
        out_results_dir=results_dir,
        is_smoke=True,
        force=False,
        bootstrap_resamples=100,
        embedder_override=fake_emb,
        reranker_override=fake_rr,
    )
    assert lock_1["forced"] is False
    assert lock_path.exists()

    final_md = (results_dir / "smoke_final_test.md").read_text(encoding="utf-8")
    assert "## Original vs Paraphrased Robustness" in final_md
    res_json = json.loads((results_dir / "results.json").read_text(encoding="utf-8"))
    assert len(res_json["stages"]["smoke_final_test"]["paraphrased_runs"]) >= 1

    # Refuses re-run without force=True
    with pytest.raises(RuntimeError, match="--force"):
        run_final_test_pipeline(
            selected_yaml_path=selected_yaml,
            eval_file_path=smoke_path,
            lock_file_path=lock_path,
            corpus_manifest_path=cm_path,
            documents_path=docs_path,
            index_base_dir=index_base,
            mlruns_dir=tmp_path / "mlruns",
            out_results_dir=results_dir,
            is_smoke=True,
            force=False,
            embedder_override=fake_emb,
            reranker_override=fake_rr,
        )

    lock_2 = run_final_test_pipeline(
        selected_yaml_path=selected_yaml,
        eval_file_path=smoke_path,
        paraphrased_file_path=para_path,
        lock_file_path=lock_path,
        corpus_manifest_path=cm_path,
        documents_path=docs_path,
        index_base_dir=index_base,
        mlruns_dir=tmp_path / "mlruns",
        out_results_dir=results_dir,
        is_smoke=True,
        force=True,
        bootstrap_resamples=100,
        embedder_override=fake_emb,
        reranker_override=fake_rr,
    )
    assert lock_2["forced"] is True
    assert len(lock_2["previous_locks"]) == 1


def test_paraphrase_generation_and_budget_resume_offline(tmp_path: Path) -> None:
    docs_path, cm_path, _cfg_dir, _index_base, corpus_sha = _build_synthetic_workspace(tmp_path)
    dev_path = tmp_path / "dev.jsonl"
    rows = _make_eval_rows(corpus_sha, split="dev")
    dev_path.write_text("\n".join(r.model_dump_json() for r in rows) + "\n", encoding="utf-8")

    llm_cfg = LLMConfig(
        cache_dir=tmp_path / "llm_cache",
        calls_log_path=tmp_path / "llm_calls.jsonl",
        providers={
            "gemini": ProviderConfig(
                base_url="https://mock.gemini.local/v1beta/openai",
                api_key_env="GEMINI_API_KEY",
                rpm=60,
                rpd=200,
                tpm=100000,
                models={
                    "gemini-3.5-flash-lite": ModelQuotaOverride(
                        rpm=60, rpd=200, tpm=100000, tpd=None
                    )
                },
            ),
            "groq": ProviderConfig(
                base_url="https://mock.groq.local/openai/v1",
                api_key_env="GROQ_API_KEY",
                rpm=60,
                rpd=200,
                tpm=100000,
                tpd=120,  # tiny budget -> triggers clean stop after 1st verify on pass 1!
                tpd_stop_reserve_fraction=0.10,
                models={
                    "openai/gpt-oss-120b": ModelQuotaOverride(
                        rpm=60, rpd=200, tpm=100000, tpd=200000
                    ),
                    "qwen/qwen3.8-27b": ModelQuotaOverride(
                        rpm=60, rpd=200, tpm=100000, tpd=120, tpd_stop_reserve_fraction=0.10
                    ),
                },
            ),
        },
        roles={
            "question_gen": RoleChainConfig(
                primary=ModelTarget(provider="groq", model="openai/gpt-oss-120b")
            ),
            "judge": RoleChainConfig(
                primary=ModelTarget(provider="groq", model="openai/gpt-oss-120b"),
                fallbacks=[ModelTarget(provider="groq", model="qwen/qwen3.8-27b")],
            ),
            "self_contained": RoleChainConfig(
                primary=ModelTarget(provider="gemini", model="gemini-3.5-flash-lite"),
                fallbacks=[ModelTarget(provider="groq", model="qwen/qwen3.8-27b")],
            ),
            "answerer": RoleChainConfig(
                primary=ModelTarget(provider="gemini", model="gemini-3.5-flash-lite")
            ),
        },
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        if "gemini" in model:
            payload = {
                "paraphrased_question": (
                    "What change in motor symptoms followed therapy in Parkinson disease?"
                ),
                "preserved_key_terms": ["levodopa", "midodrine"],
            }
            toks = 20
        else:
            payload = {
                "key_terms_original": ["Parkinson disease"],
                "key_terms_present": ["Parkinson disease"],
                "key_terms_missing": [],
                "nonstandard_substitutions": [],
                "same_meaning": True,
                "answerable_from_same_evidence": True,
            }
            toks = 110  # Leaves 10 tokens (below 12-token reserve) so next item pauses
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(payload)}}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": toks - 10,
                    "total_tokens": toks,
                },
            },
        )

    out_para = tmp_path / "dev_paraphrased.jsonl"
    state_path = tmp_path / "para_state.jsonl"
    client_1 = LLMClient(
        llm_cfg,
        api_keys={"gemini": "k1", "groq": "k2"},
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
        rate_limiter=ProviderRateLimiter(sleep_fn=lambda _: None),
    )
    sum_1 = generate_paraphrase_set(
        eval_file_path=dev_path,
        out_path=out_para,
        corpus_manifest_path=cm_path,
        documents_path=docs_path,
        llm_client=client_1,
        state_path=state_path,
    )
    client_1.close()
    assert sum_1.stopped_due_to_budget is True
    assert sum_1.paraphrased_verified == 1

    # Resume next day with generous Groq Qwen budget -> 1st item read from state_path, 2nd finishes
    llm_cfg_2 = llm_cfg.model_copy(
        update={
            "calls_log_path": tmp_path / "llm_calls_day2.jsonl",
            "providers": {
                **llm_cfg.providers,
                "groq": ProviderConfig(
                    base_url="https://mock.groq.local/openai/v1",
                    api_key_env="GROQ_API_KEY",
                    rpm=60,
                    rpd=200,
                    tpm=100000,
                    tpd=50000,
                    tpd_stop_reserve_fraction=0.10,
                    models={
                        "openai/gpt-oss-120b": ModelQuotaOverride(
                            rpm=60, rpd=200, tpm=100000, tpd=200000
                        ),
                        "qwen/qwen3.8-27b": ModelQuotaOverride(
                            rpm=60, rpd=200, tpm=100000, tpd=50000, tpd_stop_reserve_fraction=0.10
                        ),
                    },
                ),
            },
        }
    )
    client_2 = LLMClient(
        llm_cfg_2,
        api_keys={"gemini": "k1", "groq": "k2"},
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
        rate_limiter=ProviderRateLimiter(sleep_fn=lambda _: None),
    )
    sum_2 = generate_paraphrase_set(
        eval_file_path=dev_path,
        out_path=out_para,
        corpus_manifest_path=cm_path,
        documents_path=docs_path,
        llm_client=client_2,
        state_path=state_path,
    )
    client_2.close()
    assert sum_2.stopped_due_to_budget is False
    assert sum_2.paraphrased_verified == 2
    out_rows = [
        EvalExample.model_validate_json(line)
        for line in out_para.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(out_rows) == 3
    assert out_rows[0].gold_spans == rows[0].gold_spans
    # Non-answerable row unchanged
    assert out_rows[2].question == rows[2].question


def test_bm25s_robertson_parity_upgrade_and_cpu_timing(tmp_path: Path) -> None:
    texts = [
        "transcranial sonography substantia nigra hyperechogenicity parkinson tremor diagnosis",
        "levodopa carbidopa motor fluctuations off time dyskinesia early therapy",
        "midodrine fludrocortisone neurogenic orthostatic hypotension systolic pressure",
        "subthalamic nucleus deep brain stimulation refractory tremor gait outcome",
        "safinamide rasagiline mao b inhibitor adjunct motor fluctuations trial",
        "amantadine extended release levodopa induced dyskinesia clinical efficacy",
        "rotigotine transdermal patch nocturnal akinesia early parkinson sleep quality",
        "entacapone opicapone comt inhibitor wearing off duration reduction",
        "pimavanserin hallucinations psychosis non motor symptoms cognitive safety",
        "apomorphine subcutaneous infusion severe off episodes rescue therapy",
    ]
    bm25_idx = BM25Index.build(texts)
    bm25s_idx = BM25SIndex.build(texts)
    assert bm25s_idx.method == "robertson"

    # Simulate stale pre-Step-4b lucene meta.json -> load_lexical_index rebuilds to robertson
    idx_dir = tmp_path / "idx"
    bm25_idx.save(idx_dir)
    bm25s_idx.save(idx_dir)
    meta_path = idx_dir / "bm25s_index" / "meta.json"
    stale_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    stale_meta["method"] = "lucene"
    meta_path.write_text(json.dumps(stale_meta), encoding="utf-8")

    reloaded = load_lexical_index(idx_dir, backend="bm25s")
    assert isinstance(reloaded, BM25SIndex)
    assert reloaded.method == "robertson"
    assert json.loads(meta_path.read_text(encoding="utf-8"))["method"] == "robertson"

    for q in [
        "transcranial sonography parkinson tremor",
        "orthostatic hypotension midodrine systolic",
        "deep brain stimulation off time",
    ]:
        r1 = [i for i, _ in bm25_idx.search(q, top_k=5)]
        r2 = [i for i, _ in reloaded.search(q, top_k=5)]
        assert r1 == r2

    # Verify cpu_ms telemetry in LoadedSearchIndex.search
    docs_path, _cm, _cfg, index_base, _sha = _build_synthetic_workspace(tmp_path)
    loaded = load_search_index(
        index_base / "section_256",
        mode="hybrid",
        embedder=FakeEmbedder(dimension=64, model_name="BAAI/bge-small-en-v1.5"),
    )
    res = loaded.search("levodopa carbidopa UPDRS", top_k=2, mode="hybrid")
    assert "cpu_ms" in res.timings_ms
    assert res.timings_ms["cpu_ms"] >= 0.0
    assert docs_path.exists()
