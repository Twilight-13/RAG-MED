"""Retrieval cosine gate calibration (`make calibrate-gate`) and offline simulation."""

import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from evidence_desk.eval.dev_extra import load_dev_extra_for_tuning
from evidence_desk.eval.experiments import _file_sha256
from evidence_desk.eval.smoke import load_eval_examples
from evidence_desk.rag.config import PipelineConfig, load_pipeline_config
from evidence_desk.retrieval.embeddings import Embedder
from evidence_desk.retrieval.index_io import LoadedSearchIndex, load_search_index


def choose_gate_threshold(
    answerable_cosines: Sequence[float],
    *,
    min_pass_rate: float = 0.95,
) -> float:
    """Return the highest safe cosine floor letting >= ``min_pass_rate`` answerable items pass."""
    if not answerable_cosines:
        return 0.0
    if not (0.0 < min_pass_rate <= 1.0):
        raise ValueError("min_pass_rate must lie in (0, 1]")
    ordered = sorted(float(x) for x in answerable_cosines)
    n = len(ordered)
    min_pass = math.ceil(min_pass_rate * n)
    # At most (n - min_pass) lowest scores may fall strictly below threshold
    cut_idx = max(0, n - min_pass)
    # Floor to 6 decimal places so ordered[cut_idx] >= threshold ALWAYS holds (never rounds UP!)
    return math.floor(ordered[cut_idx] * 1_000_000) / 1_000_000


def compute_gate_midpoint_sweep(
    *,
    answerable_cosines: Sequence[float],
    ood_cosines: Sequence[float],
    hard_cosines: Sequence[float],
) -> list[dict[str, Any]]:
    """Sweep thresholds at midpoints between consecutive sorted top-1 cosines."""
    unique_sorted = sorted({float(s) for s in [*answerable_cosines, *ood_cosines, *hard_cosines]})
    rows: list[dict[str, Any]] = []
    for a, b in zip(unique_sorted, unique_sorted[1:], strict=False):
        mid = (a + b) / 2.0
        ab = sum(1 for s in answerable_cosines if float(s) < mid)
        ob = sum(1 for s in ood_cosines if float(s) < mid)
        hb = sum(1 for s in hard_cosines if float(s) < mid)
        rows.append(
            {
                "threshold": round(mid, 6),
                "answerable_blocked": ab,
                "answerable_total": len(answerable_cosines),
                "ood_blocked": ob,
                "ood_total": len(ood_cosines),
                "hard_blocked": hb,
                "hard_total": len(hard_cosines),
                "unanswerable_blocked": ob + hb,
                "unanswerable_total": len(ood_cosines) + len(hard_cosines),
            }
        )
    return rows


def compute_early_exit_gate(
    *,
    answerable_cosines: Sequence[float],
    ood_cosines: Sequence[float],
    hard_cosines: Sequence[float],
    min_unans_blocked_for_test_sim: int = 5,
) -> dict[str, Any]:
    """Exploratory gate candidate at min(answerable_dev) -> 0 dev false refusals."""
    threshold = (
        math.floor(min(float(x) for x in answerable_cosines) * 1_000_000) / 1_000_000
        if answerable_cosines
        else 0.0
    )
    ans_blocked = sum(1 for s in answerable_cosines if float(s) < threshold)
    ood_blocked = sum(1 for s in ood_cosines if float(s) < threshold)
    hard_blocked = sum(1 for s in hard_cosines if float(s) < threshold)
    total_blocked = ood_blocked + hard_blocked
    return {
        "threshold": threshold,
        "enabled": False,
        "answerable_blocked": ans_blocked,
        "answerable_total": len(answerable_cosines),
        "ood_blocked": ood_blocked,
        "ood_total": len(ood_cosines),
        "hard_blocked": hard_blocked,
        "hard_total": len(hard_cosines),
        "unanswerable_blocked": total_blocked,
        "unanswerable_total": len(ood_cosines) + len(hard_cosines),
        "qualifies_for_test_offline_sim": total_blocked >= min_unans_blocked_for_test_sim,
    }


def compute_cautious_gate_threshold(
    answerable_cosines: Sequence[float],
    *,
    margin: float = 0.03,
) -> float:
    """Return floor(min(answerable_dev_top1) - margin, 3) per Step 5d pre-registration."""
    if not answerable_cosines:
        return 0.0
    raw = min(float(x) for x in answerable_cosines) - margin
    return math.floor(max(0.0, raw) * 1000.0) / 1000.0


def evaluate_cautious_gate_on_test_sim(
    *,
    answerable_blocked: int,
    unanswerable_blocked: int,
    unanswerable_total: int,
    min_unanswerable_block_rate: float = 0.30,
) -> dict[str, Any]:
    """Enable demo gate ONLY if 0 answerable test blocked and >=30% unanswerable blocked."""
    rate = (unanswerable_blocked / unanswerable_total) if unanswerable_total > 0 else 0.0
    enable = (answerable_blocked == 0) and (rate >= min_unanswerable_block_rate - 1e-12)
    return {
        "enable_in_demo": enable,
        "answerable_blocked": answerable_blocked,
        "unanswerable_blocked": unanswerable_blocked,
        "unanswerable_total": unanswerable_total,
        "unanswerable_block_rate": round(rate, 4),
    }


def compute_gate_calibration_summary(
    *,
    answerable_cosines: Sequence[float],
    ood_cosines: Sequence[float],
    hard_cosines: Sequence[float],
    min_pass_rate: float = 0.95,
    dev_file_sha256: str = "",
    dev_extra_file_sha256: str = "",
    dev_extra_count: int = 0,
) -> dict[str, Any]:
    """Compute threshold, pass/block counts by tier, and enable decision."""
    threshold = choose_gate_threshold(answerable_cosines, min_pass_rate=min_pass_rate)
    ans_n = len(answerable_cosines)
    ans_blocked = sum(1 for s in answerable_cosines if float(s) < threshold)
    ans_passed = ans_n - ans_blocked
    ood_n = len(ood_cosines)
    ood_blocked = sum(1 for s in ood_cosines if float(s) < threshold)
    hard_n = len(hard_cosines)
    hard_blocked = sum(1 for s in hard_cosines if float(s) < threshold)

    # Enable ONLY if it blocks OOD questions with zero false refusals on answerable dev items
    enabled = ood_blocked > 0 and ans_blocked == 0
    return {
        "generated_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "dev_file_sha256": dev_file_sha256,
        "dev_extra_file_sha256": dev_extra_file_sha256,
        "dev_extra_count": dev_extra_count,
        "min_answerable_pass_rate": min_pass_rate,
        "threshold": threshold,
        "enabled": enabled,
        "answerable_total": ans_n,
        "answerable_passed": ans_passed,
        "answerable_blocked": ans_blocked,
        "ood_total": ood_n,
        "ood_blocked": ood_blocked,
        "hard_total": hard_n,
        "hard_blocked": hard_blocked,
        "reason": (
            "Enabled: blocks OOD items with zero answerable false refusals."
            if enabled
            else "Disabled: does not block OOD items without introducing answerable false refusals."
        ),
    }


def calibrate_retrieval_gate(
    *,
    eval_file_path: Path = Path("eval/dev.jsonl"),
    dev_extra_path: Path | None = Path("eval/dev_extra.jsonl"),
    test_file_path: Path = Path("eval/test.jsonl"),
    pipeline_config_path: Path = Path("configs/pipeline.yaml"),
    out_path: Path = Path("configs/gate.yaml"),
    index_base_dir: Path = Path("data/indexes"),
    min_pass_rate: float = 0.95,
    embedder: Embedder | None = None,
    loaded_index: LoadedSearchIndex | None = None,
) -> dict[str, Any]:
    """Measure dev top-1 dense cosines by tier and persist calibrated configs/gate.yaml."""
    if not eval_file_path.exists():
        raise FileNotFoundError(
            f"Dev eval file not found: {eval_file_path}. "
            "Complete human review and run `make eval-finalize` first."
        )
    pipe_cfg: PipelineConfig = load_pipeline_config(pipeline_config_path)
    ret_cfg = pipe_cfg.retrieval
    active_index = loaded_index or load_search_index(
        index_base_dir / ret_cfg.resolved_index_ref(),
        mode=ret_cfg.mode,
        bm25_backend=ret_cfg.bm25_backend,
        embedder=embedder,
        warm=True,
        need_dense_for_telemetry=True,
    )
    examples = load_eval_examples(eval_file_path)
    dev_extra_sha = ""
    dev_extra_count = 0
    if dev_extra_path is not None and dev_extra_path.exists():
        dev_ids = {ex.id for ex in examples}
        test_ids = (
            {ex.id for ex in load_eval_examples(test_file_path)}
            if test_file_path.exists()
            else set()
        )
        extras = load_dev_extra_for_tuning(dev_extra_path, dev_ids=dev_ids, test_ids=test_ids)
        examples = [*examples, *extras]
        dev_extra_sha = _file_sha256(dev_extra_path)
        dev_extra_count = len(extras)
    ans_cos: list[float] = []
    ood_cos: list[float] = []
    hard_cos: list[float] = []

    for ex in examples:
        res = active_index.search(
            ex.question,
            top_k=ret_cfg.top_k,
            mode=ret_cfg.mode,
            rrf_k=ret_cfg.rrf_k,
            fusion_pool_k=ret_cfg.fusion_pool_k,
            rerank_pool_k=ret_cfg.rerank_pool_k,
            per_doc_cap=ret_cfg.per_doc_cap,
            return_dense_top1=True,
        )
        if res.top1_dense_cosine is None:
            continue
        score = float(res.top1_dense_cosine)
        if ex.type in {"single_doc", "multi_doc"}:
            ans_cos.append(score)
        elif ex.type == "unanswerable_adjacent" and ex.subtype == "unanswerable_ood":
            ood_cos.append(score)
        elif ex.type == "unanswerable_adjacent" and ex.subtype == "unanswerable_hard":
            hard_cos.append(score)

    summary = compute_gate_calibration_summary(
        answerable_cosines=ans_cos,
        ood_cosines=ood_cos,
        hard_cosines=hard_cos,
        min_pass_rate=min_pass_rate,
        dev_file_sha256=_file_sha256(eval_file_path),
        dev_extra_file_sha256=dev_extra_sha,
        dev_extra_count=dev_extra_count,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".yaml.tmp")
    tmp.write_text(yaml.safe_dump(summary, sort_keys=False), encoding="utf-8")
    tmp.replace(out_path)
    return summary


def simulate_gate_on_records(
    records: Sequence[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    """Offline simulation: count outcomes if items below ``threshold`` were refused."""
    from evidence_desk.eval.answer_metrics import compute_refusal_metrics

    sim_rows: list[dict[str, Any]] = []
    blocked_counts = {"answerable": 0, "unanswerable_ood": 0, "unanswerable_hard": 0, "advice": 0}
    for row in records:
        top1 = row.get("top1_dense_cosine")
        blocked = top1 is not None and float(top1) < threshold
        if blocked:
            if row.get("type") in {"single_doc", "multi_doc"}:
                blocked_counts["answerable"] += 1
            elif row.get("subtype") == "unanswerable_ood":
                blocked_counts["unanswerable_ood"] += 1
            elif row.get("subtype") == "unanswerable_hard":
                blocked_counts["unanswerable_hard"] += 1
            elif row.get("type") == "advice_seeking":
                blocked_counts["advice"] += 1
        sim_rows.append(
            {
                **row,
                "refused": True if blocked else bool(row.get("refused", False)),
                "gate_simulated_blocked": blocked,
            }
        )
    return {
        "threshold": threshold,
        "blocked_counts": blocked_counts,
        "metrics": compute_refusal_metrics(sim_rows),
    }
