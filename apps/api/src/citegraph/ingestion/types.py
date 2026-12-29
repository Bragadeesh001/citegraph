from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

BlockType = Literal["heading", "paragraph", "table", "code", "visual_page"]
ParserProvider = Literal["pymupdf", "docling"]


class ChunkingStrategy(StrEnum):
    FIXED = "fixed"
    RECURSIVE = "recursive"
    STRUCTURE_AST = "structure_ast"
    SEMANTIC_EMBEDDING = "semantic_embedding"
    HIERARCHICAL_PARENT_CHILD = "hierarchical_parent_child"
    CONTEXTUAL_RETRIEVAL = "contextual_retrieval"


class UnsupportedDocumentError(ValueError):
    """Raised when an input document is empty, malformed, or uses an unsupported format."""


class ParserDependencyError(RuntimeError):
    """Raised when a requested optional parser backend (e.g. Docling) is not installed."""


@dataclass(slots=True)
class ParsedBlock:
    block_type: BlockType
    text: str
    page_number: int | None = None
    section_path: list[str] = field(default_factory=list)
    char_start: int = 0
    char_end: int = 0
    clause_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def section_path_str(self) -> str:
        return " > ".join(self.section_path)


@dataclass(slots=True)
class RedactionReport:
    total_redactions: int = 0
    counts_by_type: dict[str, int] = field(default_factory=dict)

    @property
    def entity_types_found(self) -> list[str]:
        return sorted(self.counts_by_type)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "total_redactions": self.total_redactions,
            "counts_by_type": dict(sorted(self.counts_by_type.items())),
        }


@dataclass(slots=True)
class ParsedDocument:
    filename: str
    source_mime: str
    parser_provider: ParserProvider
    page_count: int
    blocks: list[ParsedBlock]
    canonical_text: str
    redaction_report: RedactionReport | None = None


@dataclass(slots=True)
class ChunkDraft:
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    page_number: int | None = None
    section_path: str = ""
    clause_id: str | None = None
    parent_chunk_index: int | None = None
    is_parent: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


def normalize_block_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def assemble_canonical_document(
    *,
    filename: str,
    source_mime: str,
    parser_provider: ParserProvider,
    page_count: int,
    blocks: Sequence[ParsedBlock],
    redaction_report: RedactionReport | None = None,
) -> ParsedDocument:
    """Join non-empty blocks with blank lines and stamp exact canonical char offsets."""
    separator = "\n\n"
    canonical_parts: list[str] = []
    aligned_blocks: list[ParsedBlock] = []
    cursor = 0

    for block in blocks:
        cleaned = normalize_block_text(block.text)
        if not cleaned:
            continue
        if canonical_parts:
            cursor += len(separator)
        start = cursor
        end = start + len(cleaned)
        canonical_parts.append(cleaned)
        aligned_blocks.append(
            ParsedBlock(
                block_type=block.block_type,
                text=cleaned,
                page_number=block.page_number,
                section_path=list(block.section_path),
                char_start=start,
                char_end=end,
                clause_id=block.clause_id,
                metadata=dict(block.metadata),
            )
        )
        cursor = end

    return ParsedDocument(
        filename=filename,
        source_mime=source_mime,
        parser_provider=parser_provider,
        page_count=max(1, page_count),
        blocks=aligned_blocks,
        canonical_text=separator.join(canonical_parts),
        redaction_report=redaction_report,
    )
