"""Evidence-grounded RAG answer generation, verification, and configuration."""

from evidence_desk.rag.config import (
    PipelineAnswererConfig,
    PipelineConfig,
    PipelineGateConfig,
    PipelineRetrievalConfig,
    PromptVariant,
    adopt_selected_config,
    load_pipeline_config,
    save_pipeline_config,
)
from evidence_desk.rag.models import (
    DISCLAIMER,
    LLMAnswerOutput,
    RAGResponse,
    RawCitation,
    RefusalReason,
    ValidCitation,
)
from evidence_desk.rag.pipeline import answer_question
from evidence_desk.rag.prompts import (
    PROMPT_SYSTEMS,
    build_answer_messages,
    format_passages_block,
    prompt_char_length,
)
from evidence_desk.rag.verify import (
    DEFAULT_REFUSAL_TEXT,
    VerificationResult,
    append_disclaimer,
    normalize_ws,
    split_sentences,
    verify_and_finalize_answer,
)

__all__ = [
    "DEFAULT_REFUSAL_TEXT",
    "DISCLAIMER",
    "PROMPT_SYSTEMS",
    "LLMAnswerOutput",
    "PipelineAnswererConfig",
    "PipelineConfig",
    "PipelineGateConfig",
    "PipelineRetrievalConfig",
    "PromptVariant",
    "RAGResponse",
    "RawCitation",
    "RefusalReason",
    "ValidCitation",
    "VerificationResult",
    "adopt_selected_config",
    "answer_question",
    "append_disclaimer",
    "build_answer_messages",
    "format_passages_block",
    "load_pipeline_config",
    "normalize_ws",
    "prompt_char_length",
    "save_pipeline_config",
    "split_sentences",
    "verify_and_finalize_answer",
]
