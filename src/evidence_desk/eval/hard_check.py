"""No-LLM sanity check for unanswerable_hard rows against the frozen retrieval index."""

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from evidence_desk.retrieval.embeddings import Embedder
from evidence_desk.retrieval.index_io import LoadedSearchIndex, load_search_index

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'-]*")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_GENERIC_STOPWORDS = frozenset(
    {
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "will",
        "are",
        "is",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "for",
        "from",
        "with",
        "without",
        "into",
        "onto",
        "over",
        "under",
        "between",
        "among",
        "about",
        "after",
        "before",
        "during",
        "than",
        "then",
        "that",
        "this",
        "these",
        "those",
        "the",
        "and",
        "but",
        "not",
        "any",
        "all",
        "exact",
        "specific",
        "typical",
        "recommended",
        "average",
        "rate",
        "dose",
        "dosing",
        "price",
        "cost",
        "brand",
        "name",
        "status",
        "available",
        "availability",
        "country",
        "year",
        "years",
        "month",
        "months",
        "day",
        "days",
        "week",
        "weeks",
        "patient",
        "patients",
        "person",
        "people",
        "disease",
        "parkinson",
        "parkinson's",
        "parkinsons",
        "syndrome",
        "symptom",
        "symptoms",
        "treatment",
        "therapy",
        "clinical",
        "compared",
        "versus",
        "used",
        "give",
        "take",
        "taking",
        "starting",
        "initial",
        "schedule",
        "titration",
    }
)
_DRUG_SUFFIXES = (
    "dopa",
    "pram",
    "prazole",
    "statin",
    "lol",
    "pril",
    "sartan",
    "mab",
    "nib",
    "tide",
    "pexole",
    "role",
    "pine",
    "zine",
    "mine",
    "mycin",
    "cillin",
    "vir",
    "giline",
    "capone",
    "mide",
    "done",
    "xetine",
    "triptan",
    "caine",
    "formin",
    "gliptin",
    "gliflozin",
    "fenac",
    "profen",
    "one",
    "ine",
)


@dataclass(frozen=True)
class HardCheckSummary:
    """Summary counts from the no-LLM unanswerable_hard retrieval audit."""

    questions_checked: int
    questions_with_possible_answer: int
    possible_answer_hits: int
    output_path: Path


def extract_distinctive_terms(question: str) -> list[str]:
    """Extract numbers, capitalised terms, acronyms, and drug-like terms from a question."""
    found: list[str] = []
    seen_lower: set[str] = set()

    def _add(term: str) -> None:
        key = term.lower().strip(".,;:?!'\"()")
        if len(key) < 2 and not key.isdigit():
            return
        if key in _GENERIC_STOPWORDS or key in seen_lower:
            return
        seen_lower.add(key)
        found.append(key)

    # 1) Numeric values
    for num in _NUMBER_RE.findall(question):
        _add(num)

    # 2) Capitalised terms (mid-sentence or acronyms) and drug-like suffixes
    tokens = _TOKEN_RE.findall(question)
    for idx, tok in enumerate(tokens):
        cleaned = tok.strip(".,;:?!'\"()")
        low = cleaned.lower()
        if not cleaned or low in _GENERIC_STOPWORDS:
            continue
        is_acronym = cleaned.isupper() and len(cleaned) >= 2
        is_mid_cap = idx > 0 and cleaned[0].isupper()
        is_drug_like = len(low) >= 6 and any(low.endswith(suf) for suf in _DRUG_SUFFIXES)
        if is_acronym or is_mid_cap or is_drug_like:
            _add(cleaned)

    # Fallback: if fewer than 2 terms extracted, keep longest informative content words
    if len(found) < 2:
        extras = sorted(
            (t.lower() for t in tokens if len(t) >= 5 and t.lower() not in _GENERIC_STOPWORDS),
            key=len,
            reverse=True,
        )
        for ex in extras:
            _add(ex)
            if len(found) >= 4:
                break
    return found


def find_matched_distinctive_terms(text: str, terms: list[str]) -> list[str]:
    """Return distinctive terms appearing in ``text`` (word-boundary, case-insensitive)."""
    low_text = text.lower()
    matched: list[str] = []
    for term in terms:
        if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", low_text):
            matched.append(term)
    return matched


def run_hard_check(
    *,
    review_csv_path: Path = Path("eval/review/review.csv"),
    index_dir: Path = Path("data/indexes/section_256"),
    out_path: Path = Path("eval/review/hard_check.md"),
    top_k: int = 5,
    embedder: Embedder | None = None,
    loaded_index: LoadedSearchIndex | None = None,
) -> HardCheckSummary:
    """Run no-LLM hybrid bm25s top-k search on kept unanswerable_hard rows."""
    if not review_csv_path.exists():
        raise FileNotFoundError(f"Review CSV not found: {review_csv_path}")

    with review_csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        hard_rows = [
            row
            for row in reader
            if (row.get("subtype") or "").strip().lower() == "unanswerable_hard"
            and (row.get("status") or "").strip().lower() == "keep"
        ]

    active_index = loaded_index or load_search_index(
        index_dir,
        mode="hybrid",
        bm25_backend="bm25s",
        embedder=embedder,
        warm=True,
    )

    lines: list[str] = [
        "# Unanswerable Hard Retrieval Audit (`eval-hard-check`)\n",
        "- **Mode:** `hybrid` (`bm25s`), index `"
        + str(index_dir)
        + f"`, top-{top_k} (no LLM calls)",
        f"- **Rows checked (`subtype=unanswerable_hard`, `status=keep`):** `{len(hard_rows)}`",
        "- **Flag rule:** `POSSIBLE ANSWER` when a chunk contains >= 2 distinctive terms "
        "(numbers, capitalised/acronym terms, or drug-like names) from the question.\n",
    ]

    questions_flagged = 0
    total_flagged_hits = 0

    for row in hard_rows:
        qid = (row.get("id") or "").strip()
        question = (row.get("edited_question") or "").strip() or (row.get("question") or "").strip()
        terms = extract_distinctive_terms(question)
        search_res = active_index.search(question, top_k=top_k, mode="hybrid")

        q_had_flag = False
        lines.append(f"## `{qid}` — {question}\n")
        lines.append(f"- **Distinctive terms:** {', '.join(f'`{t}`' for t in terms) or 'none'}\n")

        for hit in search_res.hits:
            matched = find_matched_distinctive_terms(hit.chunk.text, terms)
            flag_str = ""
            if len(matched) >= 2:
                flag_str = (
                    f" — **POSSIBLE ANSWER** (matched: {', '.join(f'`{m}`' for m in matched)})"
                )
                q_had_flag = True
                total_flagged_hits += 1
            snippet = re.sub(r"\s+", " ", hit.chunk.text).strip()[:300]
            lines.append(
                f"{hit.rank}. **`{hit.chunk.pmcid}`** | `{hit.chunk.heading_path}` | "
                f"score={hit.score:.4f}{flag_str}\n"
                f"   > {snippet}"
            )
        lines.append("")
        if q_had_flag:
            questions_flagged += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".md.tmp")
    tmp_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    tmp_path.replace(out_path)
    return HardCheckSummary(
        questions_checked=len(hard_rows),
        questions_with_possible_answer=questions_flagged,
        possible_answer_hits=total_flagged_hits,
        output_path=out_path,
    )
