import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np

from citegraph.embeddings.fastembed_provider import EmbeddingProvider, FakeEmbeddingProvider
from citegraph.gateway.types import (
    PROMPT_CONTEXT_PREFIX,
    CompletionRequest,
    LLMGateway,
    ModelTier,
)
from citegraph.ingestion.types import (
    ChunkDraft,
    ChunkingStrategy,
    ParsedBlock,
    ParsedDocument,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_ATOMIC_BLOCK_TYPES = frozenset({"table", "visual_page"})


def compute_chunk_hash(text: str) -> str:
    """Normalized chunk text SHA-256 used for near-duplicate overlap comparison."""
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def select_auto_chunking_strategy(document: ParsedDocument) -> ChunkingStrategy:
    """Deterministically pick the best default chunker from ParsedDocument signals."""
    ext = Path(document.filename).suffix.lower()
    if ext in {".py", ".md", ".markdown"} or document.source_mime in {
        "text/x-python",
        "application/x-python-code",
        "text/markdown",
        "text/x-markdown",
    }:
        return ChunkingStrategy.STRUCTURE_AST

    has_structure = any(
        block.block_type in {"heading", "table", "visual_page"} for block in document.blocks
    )
    if has_structure:
        return ChunkingStrategy.CONTEXTUAL_RETRIEVAL

    return ChunkingStrategy.SEMANTIC_EMBEDDING


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    n = len(text)
    s = max(0, min(start, n))
    e = max(s, min(end, n))
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    if e <= s:
        return None
    return s, e


def _primary_block_for_span(document: ParsedDocument, start: int, end: int) -> ParsedBlock | None:
    best_block: ParsedBlock | None = None
    best_overlap = -1
    for block in document.blocks:
        overlap = min(end, block.char_end) - max(start, block.char_start)
        if overlap > best_overlap:
            best_overlap = overlap
            best_block = block
    if best_block is not None and best_overlap > 0:
        return best_block
    return document.blocks[0] if document.blocks else None


def _build_draft(
    document: ParsedDocument,
    *,
    chunk_index: int,
    start: int,
    end: int,
    parent_chunk_index: int | None = None,
    is_parent: bool = False,
    extra_metadata: dict[str, Any] | None = None,
) -> ChunkDraft | None:
    trimmed = _trim_span(document.canonical_text, start, end)
    if trimmed is None:
        return None
    s, e = trimmed
    snippet = document.canonical_text[s:e]
    block = _primary_block_for_span(document, s, e)
    metadata: dict[str, Any] = {
        "chunk_hash": compute_chunk_hash(snippet),
        "block_type": block.block_type if block else "paragraph",
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    return ChunkDraft(
        chunk_index=chunk_index,
        text=snippet,
        char_start=s,
        char_end=e,
        page_number=block.page_number if block else None,
        section_path=block.section_path_str if block else "",
        clause_id=block.clause_id if block else None,
        parent_chunk_index=parent_chunk_index,
        is_parent=is_parent,
        metadata=metadata,
    )


def _split_span_fixed(
    text: str, start: int, end: int, max_chars: int, overlap: int
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    step = max(1, max_chars - max(0, min(overlap, max_chars - 1)))
    cursor = start
    while cursor < end:
        win_end = min(end, cursor + max_chars)
        trimmed = _trim_span(text, cursor, win_end)
        if trimmed is not None:
            spans.append(trimmed)
        if win_end >= end:
            break
        cursor += step
    return spans


def _split_span_recursive(
    text: str,
    start: int,
    end: int,
    max_chars: int,
    overlap: int,
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " "),
) -> list[tuple[int, int]]:
    trimmed = _trim_span(text, start, end)
    if trimmed is None:
        return []
    s, e = trimmed
    if (e - s) <= max_chars:
        return [(s, e)]

    if not separators:
        return _split_span_fixed(text, s, e, max_chars, overlap)

    sep = separators[0]
    segment = text[s:e]
    pieces: list[tuple[int, int]] = []
    pos = 0
    while pos < len(segment):
        idx = segment.find(sep, pos)
        if idx == -1:
            pieces.append((s + pos, e))
            break
        cut = idx + len(sep)
        pieces.append((s + pos, s + cut))
        pos = cut

    if len(pieces) == 1:
        return _split_span_recursive(text, s, e, max_chars, overlap, separators[1:])

    merged: list[tuple[int, int]] = []
    cur_start: int | None = None
    cur_end: int | None = None

    for p_start, p_end in pieces:
        if (p_end - p_start) > max_chars:
            if cur_start is not None and cur_end is not None:
                t = _trim_span(text, cur_start, cur_end)
                if t is not None:
                    merged.append(t)
                cur_start = None
                cur_end = None
            merged.extend(
                _split_span_recursive(text, p_start, p_end, max_chars, overlap, separators[1:])
            )
            continue

        if cur_start is None:
            cur_start = p_start
            cur_end = p_end
        elif (p_end - cur_start) <= max_chars:
            cur_end = p_end
        else:
            if cur_end is not None:
                t = _trim_span(text, cur_start, cur_end)
                if t is not None:
                    merged.append(t)
            if overlap > 0 and cur_end is not None:
                ov_start = max(cur_start, cur_end - overlap)
                cur_start = min(ov_start, p_start)
            else:
                cur_start = p_start
            cur_end = p_end

    if cur_start is not None and cur_end is not None:
        t = _trim_span(text, cur_start, cur_end)
        if t is not None:
            merged.append(t)

    return merged


def _structure_spans(document: ParsedDocument, *, max_chars: int) -> list[tuple[int, int]]:
    is_python = Path(document.filename).suffix.lower() == ".py" or document.source_mime in {
        "text/x-python",
        "application/x-python-code",
    }
    spans: list[tuple[int, int]] = []
    group_start: int | None = None
    group_end: int | None = None
    group_section: tuple[str, ...] | None = None

    def _flush() -> None:
        nonlocal group_start, group_end, group_section
        if group_start is not None and group_end is not None:
            if (group_end - group_start) <= max_chars:
                t = _trim_span(document.canonical_text, group_start, group_end)
                if t is not None:
                    spans.append(t)
            else:
                spans.extend(
                    _split_span_recursive(
                        document.canonical_text,
                        group_start,
                        group_end,
                        max_chars,
                        overlap=60,
                    )
                )
        group_start = None
        group_end = None
        group_section = None

    for block in document.blocks:
        if is_python or block.block_type in _ATOMIC_BLOCK_TYPES:
            _flush()
            spans.append((block.char_start, block.char_end))
            continue

        sec_key = tuple(block.section_path)
        if block.block_type == "heading":
            _flush()
            group_start = block.char_start
            group_end = block.char_end
            group_section = sec_key
            continue

        if group_start is None:
            group_start = block.char_start
            group_end = block.char_end
            group_section = sec_key
        elif sec_key == group_section and (block.char_end - group_start) <= max_chars:
            group_end = block.char_end
        else:
            _flush()
            group_start = block.char_start
            group_end = block.char_end
            group_section = sec_key

    _flush()
    return spans


def _extract_sentence_spans(text: str, base_start: int, base_end: int) -> list[tuple[int, int]]:
    segment = text[base_start:base_end]
    spans: list[tuple[int, int]] = []
    pos = 0
    for match in _SENTENCE_SPLIT_RE.finditer(segment):
        end_rel = match.start()
        t = _trim_span(text, base_start + pos, base_start + end_rel)
        if t is not None:
            spans.append(t)
        pos = match.end()
    t = _trim_span(text, base_start + pos, base_end)
    if t is not None:
        spans.append(t)
    return spans


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


async def _semantic_spans(
    document: ParsedDocument,
    *,
    embedding_provider: EmbeddingProvider,
    max_chars: int,
    similarity_threshold: float,
) -> list[tuple[int, int]]:
    final_spans: list[tuple[int, int]] = []
    prose_sentences: list[tuple[int, int]] = []

    async def _flush_prose() -> None:
        nonlocal prose_sentences
        if not prose_sentences:
            return
        if len(prose_sentences) == 1:
            s, e = prose_sentences[0]
            if (e - s) <= max_chars:
                final_spans.append((s, e))
            else:
                final_spans.extend(
                    _split_span_recursive(document.canonical_text, s, e, max_chars, overlap=60)
                )
            prose_sentences = []
            return

        sent_texts = [document.canonical_text[s:e] for s, e in prose_sentences]
        vectors = await embedding_provider.embed_dense(sent_texts)

        chunk_start, chunk_end = prose_sentences[0]
        for idx in range(1, len(prose_sentences)):
            s_start, s_end = prose_sentences[idx]
            sim = _cosine_similarity(vectors[idx - 1], vectors[idx])
            would_exceed = (s_end - chunk_start) > max_chars
            if sim < similarity_threshold or would_exceed:
                final_spans.append((chunk_start, chunk_end))
                chunk_start, chunk_end = s_start, s_end
            else:
                chunk_end = s_end
        final_spans.append((chunk_start, chunk_end))
        prose_sentences = []

    for block in document.blocks:
        if block.block_type in _ATOMIC_BLOCK_TYPES:
            await _flush_prose()
            final_spans.append((block.char_start, block.char_end))
            continue
        prose_sentences.extend(
            _extract_sentence_spans(document.canonical_text, block.char_start, block.char_end)
        )

    await _flush_prose()
    return final_spans


async def _generate_context_prefix(
    *,
    gateway: LLMGateway | None,
    document: ParsedDocument,
    chunk_text: str,
    section_path: str,
    doc_title: str | None,
    effective_date: str | None,
) -> str:
    title = doc_title or document.filename
    date_part = f" (effective {effective_date})" if effective_date else ""
    section_part = f", section '{section_path}'" if section_path else ""

    if gateway is None:
        return f"From {title}{date_part}{section_part}: excerpt from {document.filename}."

    response = await gateway.complete(
        CompletionRequest(
            tier=ModelTier.FAST,
            prompt_template=PROMPT_CONTEXT_PREFIX,
            user_prompt=(
                f"Document: {title}{date_part}{section_part}.\nChunk excerpt:\n{chunk_text[:800]}"
            ),
            temperature=0.0,
            max_output_tokens=160,
        )
    )
    prefix = " ".join(response.text.strip().split())
    return prefix or f"From {title}{date_part}{section_part}."


async def chunk_document(
    document: ParsedDocument,
    *,
    strategy: ChunkingStrategy | str = ChunkingStrategy.STRUCTURE_AST,
    embedding_provider: EmbeddingProvider | None = None,
    gateway: LLMGateway | None = None,
    doc_title: str | None = None,
    effective_date: str | None = None,
    max_chars: int = 800,
    overlap: int = 80,
    similarity_threshold: float = 0.25,
) -> list[ChunkDraft]:
    """Chunk a redacted ParsedDocument while preserving exact canonical char offsets."""
    if not document.canonical_text.strip():
        return []

    resolved = (
        select_auto_chunking_strategy(document)
        if strategy == "auto"
        else ChunkingStrategy(strategy)
    )
    text_len = len(document.canonical_text)

    if resolved is ChunkingStrategy.FIXED:
        spans = _split_span_fixed(document.canonical_text, 0, text_len, max_chars, overlap)
        return [
            draft
            for idx, (s, e) in enumerate(spans)
            if (draft := _build_draft(document, chunk_index=idx, start=s, end=e)) is not None
        ]

    if resolved is ChunkingStrategy.RECURSIVE:
        spans = _split_span_recursive(document.canonical_text, 0, text_len, max_chars, overlap)
        return [
            draft
            for idx, (s, e) in enumerate(spans)
            if (draft := _build_draft(document, chunk_index=idx, start=s, end=e)) is not None
        ]

    if resolved is ChunkingStrategy.STRUCTURE_AST:
        spans = _structure_spans(document, max_chars=max_chars)
        return [
            draft
            for idx, (s, e) in enumerate(spans)
            if (draft := _build_draft(document, chunk_index=idx, start=s, end=e)) is not None
        ]

    if resolved is ChunkingStrategy.SEMANTIC_EMBEDDING:
        provider = embedding_provider or FakeEmbeddingProvider()
        spans = await _semantic_spans(
            document,
            embedding_provider=provider,
            max_chars=max_chars,
            similarity_threshold=similarity_threshold,
        )
        return [
            draft
            for idx, (s, e) in enumerate(spans)
            if (draft := _build_draft(document, chunk_index=idx, start=s, end=e)) is not None
        ]

    if resolved is ChunkingStrategy.HIERARCHICAL_PARENT_CHILD:
        parent_limit = max(max_chars, 1000)
        child_limit = max(200, min(350, max_chars // 2))
        parent_spans = _structure_spans(document, max_chars=parent_limit)
        drafts: list[ChunkDraft] = []
        next_idx = 0
        for p_start, p_end in parent_spans:
            parent_draft = _build_draft(
                document,
                chunk_index=next_idx,
                start=p_start,
                end=p_end,
                is_parent=True,
                extra_metadata={"hierarchy_level": "parent"},
            )
            if parent_draft is None:
                continue
            parent_idx = parent_draft.chunk_index
            drafts.append(parent_draft)
            next_idx += 1

            child_spans = _split_span_recursive(
                document.canonical_text,
                parent_draft.char_start,
                parent_draft.char_end,
                max_chars=child_limit,
                overlap=min(50, child_limit // 4),
            )
            for c_start, c_end in child_spans:
                child_draft = _build_draft(
                    document,
                    chunk_index=next_idx,
                    start=c_start,
                    end=c_end,
                    parent_chunk_index=parent_idx,
                    is_parent=False,
                    extra_metadata={"hierarchy_level": "child"},
                )
                if child_draft is not None:
                    drafts.append(child_draft)
                    next_idx += 1
        return drafts

    if resolved is ChunkingStrategy.CONTEXTUAL_RETRIEVAL:
        spans = _structure_spans(document, max_chars=max_chars)
        drafts = []
        for idx, (s, e) in enumerate(spans):
            draft = _build_draft(document, chunk_index=idx, start=s, end=e)
            if draft is None:
                continue
            prefix = await _generate_context_prefix(
                gateway=gateway,
                document=document,
                chunk_text=draft.text,
                section_path=draft.section_path,
                doc_title=doc_title,
                effective_date=effective_date,
            )
            draft.metadata["context_prefix"] = prefix
            drafts.append(draft)
        return drafts

    raise ValueError(f"Unsupported chunking strategy: {strategy}")
