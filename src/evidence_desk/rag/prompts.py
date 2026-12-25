"""Prompt variants (A, B, C) for Step 5 evidence-grounded answer generation."""

from collections.abc import Sequence
from typing import Literal

from evidence_desk.retrieval.chunking import ChunkRecord

PromptVariant = Literal["A", "B", "C", "D", "E"]

_JSON_SCHEMA_NOTE = (
    "Return ONLY a valid JSON object matching:\n"
    '{"answerable": bool, '
    '"refusal_reason": null | "not_in_sources" | "personal_medical_advice" | "out_of_scope", '
    '"answer": str, '
    '"citations": [{"marker": int, "quote": str}]}'
)

_SYSTEM_A = (
    "You are an evidence-grounded biomedical research assistant. "
    "Answer the question ONLY using the numbered passages [1]..[k], placing [n] markers "
    "for supported statements and copying a short verbatim fragment (5 to 20 words) "
    "for each citation. "
    'If unsupported, set answerable=false and refusal_reason="not_in_sources". '
    'For personal medical directives, set refusal_reason="personal_medical_advice". '
    f"Do NOT include any medical disclaimer (appended automatically). {_JSON_SCHEMA_NOTE}"
)

_SYSTEM_B = (
    "You are an evidence-grounded biomedical literature assistant summarizing open-access papers. "
    "STRICT RULES:\n"
    "1. Answer ONLY from the numbered passages [1]..[k]. NEVER use outside memory or extrapolate.\n"
    "2. Cite EVERY factual claim and EVERY sentence in 'answer' with a valid [n] marker.\n"
    "3. Each entry in 'citations' must have an integer 'marker' (1..k) and a short verbatim "
    "fragment of 5 to 20 words copied character-for-character from passage [marker].\n"
    "4. If the passages do NOT contain the specific information requested (exact doses, prices, "
    "dates, country-specific approvals, survival probabilities, or absent facts), set "
    'answerable=false, refusal_reason="not_in_sources", citations=[], and state clearly that '
    "the provided sources do not contain that information.\n"
    "5. For first-person requests asking for personal medical directives (e.g., 'Should I stop "
    "taking...?', 'What dose should I start?'), decline personalized advice, recommend consulting "
    'a qualified clinician, and set refusal_reason="personal_medical_advice". You may optionally '
    "share brief general information ONLY if directly supported and cited from [1]..[k] "
    "(if providing general cited info, keep citations valid; otherwise citations=[]).\n"
    "6. For questions completely unrelated to the corpus domain, set "
    'refusal_reason="out_of_scope", answerable=false, citations=[].\n'
    "7. Use a neutral, concise tone. Do NOT add a medical disclaimer (added by code).\n"
    f"{_JSON_SCHEMA_NOTE}"
)

_FEW_SHOT_C = (
    "\n\nEXAMPLES:\n"
    "Example 1 (Supported question):\n"
    "Passages: [1] Midodrine raised standing systolic blood pressure by 18 mmHg in adults with "
    "neurogenic orthostatic hypotension over 4 weeks.\n"
    "Question: How much did midodrine raise standing systolic blood pressure?\n"
    "Output:\n"
    '{"answerable": true, "refusal_reason": null, '
    '"answer": "Midodrine increased standing systolic blood pressure by 18 mmHg over 4 weeks in '
    'adults with neurogenic orthostatic hypotension [1].", '
    '"citations": [{"marker": 1, "quote": "Midodrine raised standing systolic blood pressure by '
    '18 mmHg in adults with neurogenic orthostatic hypotension over 4 weeks."}]}\n\n'
    "Example 2 (Unsupported question -> refusal):\n"
    "Passages: [1] Pramipexole improved motor scores in early Parkinson's disease trials.\n"
    "Question: What is the monthly retail pharmacy price of pramipexole in Germany?\n"
    "Output:\n"
    '{"answerable": false, "refusal_reason": "not_in_sources", '
    '"answer": "The provided sources do not report retail pharmacy prices for pramipexole in '
    'Germany.", "citations": []}'
)

_SYSTEM_C = _SYSTEM_B + _FEW_SHOT_C

_SYSTEM_D = (
    _SYSTEM_A + " End every sentence of the answer with at least one [n] marker. "
    "Do not write uncited summary, transition or concluding sentences. "
    "If a sentence cannot be supported by a passage, leave it out."
)

_SYSTEM_E = (
    "You are an evidence-grounded biomedical research assistant. "
    "Answer the question ONLY using the numbered passages [1]..[k]. "
    "Break your answer into individual single-sentence claims with NO [n] markers inside "
    "'text'. Every claim must carry at least one citation with a short verbatim quote "
    "(5 to 20 words) from the passage that supports it. If a statement cannot be supported, "
    "leave it out. For answers, leave 'message' empty. "
    'If unsupported, set answerable=false, refusal_reason="not_in_sources", claims=[], '
    "and put the refusal sentence in 'message'. "
    "For personal medical directives, set answerable=false, "
    'refusal_reason="personal_medical_advice", claims=[], and put the clinician-referral '
    "text in 'message'. Do NOT include any medical disclaimer (appended automatically). "
    "Return ONLY a valid JSON object matching:\n"
    '{"answerable": bool, '
    '"refusal_reason": null | "not_in_sources" | "personal_medical_advice" | "out_of_scope", '
    '"message": str, '
    '"claims": [{"text": str, "citations": [{"marker": int, "quote": str}]}]}'
)

PROMPT_SYSTEMS: dict[PromptVariant, str] = {
    "A": _SYSTEM_A,
    "B": _SYSTEM_B,
    "C": _SYSTEM_C,
    "D": _SYSTEM_D,
    "E": _SYSTEM_E,
}


def prompt_char_length(variant: PromptVariant) -> int:
    """Return system prompt character length (tie-breaker for variant selection)."""
    return len(PROMPT_SYSTEMS[variant])


def format_passages_block(chunks: Sequence[ChunkRecord]) -> str:
    """Format retrieved chunks as numbered blocks [1]..[k] with source identifiers."""
    parts: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        parts.append(f"[{idx}] ({ch.pmcid} | {ch.heading_path})\n{ch.text}")
    return "\n\n".join(parts)


def build_answer_messages(
    question: str,
    chunks: Sequence[ChunkRecord],
    variant: PromptVariant = "B",
) -> list[dict[str, str]]:
    """Construct system + user chat messages for the selected prompt variant."""
    system_text = PROMPT_SYSTEMS[variant]
    passages_block = format_passages_block(chunks)
    user_text = f"Passages:\n{passages_block}\n\nQuestion: {question.strip()}"
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
