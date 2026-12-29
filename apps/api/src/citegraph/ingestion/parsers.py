import ast
import asyncio
import hashlib
import io
import re
import statistics
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

import pdfplumber
import pymupdf
from markdown_it import MarkdownIt

from citegraph.config import Settings, get_settings
from citegraph.gateway.types import (
    PROMPT_VISUAL_PAGE_EXTRACT,
    CompletionRequest,
    LLMGateway,
    ModelTier,
)
from citegraph.ingestion.types import (
    ParsedBlock,
    ParsedDocument,
    ParserDependencyError,
    ParserProvider,
    UnsupportedDocumentError,
    assemble_canonical_document,
)

_CLAUSE_RE = re.compile(r"\b((?:Clause|Section|Article)\s+\d+(?:\.\d+)*)\b", re.IGNORECASE)
_PYMUPDF: Any = pymupdf

_IMAGE_MIME_BY_EXT: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

_OFFICE_AND_HTML_MIME_BY_EXT: dict[str, str] = {
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".html": "text/html",
    ".htm": "text/html",
}

_CORE_MIME_BY_EXT: dict[str, str] = {
    ".pdf": "application/pdf",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".py": "text/x-python",
    ".txt": "text/plain",
}

_SUPPORTED_MIMES: dict[str, str] = {
    "application/pdf": "pdf",
    "text/markdown": "markdown",
    "text/x-markdown": "markdown",
    "text/x-python": "python",
    "application/x-python-code": "python",
    "text/plain": "text",
    "image/png": "image",
    "image/jpeg": "image",
    "image/webp": "image",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "office",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": "office",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "office",
    "text/html": "office",
}

_DOCLING_SEMAPHORES: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[int, asyncio.Semaphore]] = (
    WeakKeyDictionary()
)


def _get_docling_semaphore(max_concurrency: int) -> asyncio.Semaphore:
    limit = max(1, max_concurrency)
    loop = asyncio.get_running_loop()
    per_loop = _DOCLING_SEMAPHORES.setdefault(loop, {})
    semaphore = per_loop.get(limit)
    if semaphore is None:
        semaphore = asyncio.Semaphore(limit)
        per_loop[limit] = semaphore
    return semaphore


def _extract_clause_id(text: str) -> str | None:
    match = _CLAUSE_RE.search(text)
    return match.group(1) if match else None


def _resolve_format(filename: str, mime_type: str | None) -> tuple[str, str]:
    ext = Path(filename).suffix.lower()
    normalized_mime = (mime_type or "").split(";", 1)[0].strip().lower()

    if normalized_mime:
        if normalized_mime in _SUPPORTED_MIMES:
            kind = _SUPPORTED_MIMES[normalized_mime]
            if normalized_mime == "text/plain":
                if ext in {".md", ".markdown"}:
                    return "markdown", "text/markdown"
                if ext == ".py":
                    return "python", "text/x-python"
            return kind, normalized_mime
        if normalized_mime != "application/octet-stream":
            raise UnsupportedDocumentError(
                f"Unsupported MIME type '{normalized_mime}' for '{filename}'. "
                "Supported formats: PDF, Markdown, Python, plain text, images, "
                "and Office/HTML (with PARSER_PROVIDER=docling)."
            )

    if ext in _CORE_MIME_BY_EXT:
        inferred = _CORE_MIME_BY_EXT[ext]
        return _SUPPORTED_MIMES[inferred], inferred
    if ext in _IMAGE_MIME_BY_EXT:
        return "image", _IMAGE_MIME_BY_EXT[ext]
    if ext in _OFFICE_AND_HTML_MIME_BY_EXT:
        return "office", _OFFICE_AND_HTML_MIME_BY_EXT[ext]

    raise UnsupportedDocumentError(
        f"Unsupported file format for '{filename}' (mime='{normalized_mime or 'unknown'}'). "
        "Upload a supported PDF, Markdown, Python, text, image, or Office/HTML document."
    )


def _rows_to_markdown_table(rows: list[list[str | None]]) -> str:
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cells = [" ".join((cell or "").split()) for cell in row]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    divider = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, divider, *body])


def _decode_utf8(content: bytes, filename: str) -> str:
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UnsupportedDocumentError(f"File '{filename}' is not valid UTF-8 text.") from exc
    if not text.strip():
        raise UnsupportedDocumentError(f"File '{filename}' contains no readable text.")
    return text


def _parse_text(content: bytes, *, filename: str, source_mime: str) -> ParsedDocument:
    text = _decode_utf8(content, filename)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    blocks = [
        ParsedBlock(
            block_type="paragraph",
            text=para,
            page_number=1,
            clause_id=_extract_clause_id(para),
        )
        for para in paragraphs
    ]
    return assemble_canonical_document(
        filename=filename,
        source_mime=source_mime,
        parser_provider="pymupdf",
        page_count=1,
        blocks=blocks,
    )


def _parse_markdown(
    content: bytes,
    *,
    filename: str,
    source_mime: str,
    provider: ParserProvider = "pymupdf",
) -> ParsedDocument:
    text = _decode_utf8(content, filename)
    md = MarkdownIt("commonmark").enable("table")
    tokens = md.parse(text)

    blocks: list[ParsedBlock] = []
    heading_stack: list[tuple[int, str]] = []
    idx = 0
    total = len(tokens)

    while idx < total:
        tok = tokens[idx]
        if tok.type == "heading_open":
            level = int(tok.tag[1]) if len(tok.tag) == 2 and tok.tag[1].isdigit() else 1
            heading_text = ""
            if idx + 1 < total and tokens[idx + 1].type == "inline":
                heading_text = tokens[idx + 1].content.strip()
            heading_stack = [(lvl, title) for lvl, title in heading_stack if lvl < level]
            if heading_text:
                heading_stack.append((level, heading_text))
                blocks.append(
                    ParsedBlock(
                        block_type="heading",
                        text=heading_text,
                        page_number=1,
                        section_path=[title for _, title in heading_stack],
                        clause_id=_extract_clause_id(heading_text),
                        metadata={"heading_level": level},
                    )
                )
            idx += 3
            continue

        if tok.type in {"fence", "code_block"}:
            code_text = tok.content.strip("\n")
            if code_text:
                blocks.append(
                    ParsedBlock(
                        block_type="code",
                        text=code_text,
                        page_number=1,
                        section_path=[title for _, title in heading_stack],
                        metadata={"language": tok.info.strip()} if tok.info else {},
                    )
                )
            idx += 1
            continue

        if tok.type == "table_open":
            table_rows: list[list[str | None]] = []
            current_row: list[str | None] = []
            idx += 1
            while idx < total and tokens[idx].type != "table_close":
                sub = tokens[idx]
                if sub.type == "tr_open":
                    current_row = []
                elif sub.type == "inline":
                    current_row.append(sub.content.strip())
                elif sub.type == "tr_close":
                    table_rows.append(current_row)
                idx += 1
            table_md = _rows_to_markdown_table(table_rows)
            if table_md:
                blocks.append(
                    ParsedBlock(
                        block_type="table",
                        text=table_md,
                        page_number=1,
                        section_path=[title for _, title in heading_stack],
                    )
                )
            idx += 1
            continue

        if tok.type == "paragraph_open":
            para_text = ""
            if idx + 1 < total and tokens[idx + 1].type == "inline":
                para_text = tokens[idx + 1].content.strip()
            if para_text:
                blocks.append(
                    ParsedBlock(
                        block_type="paragraph",
                        text=para_text,
                        page_number=1,
                        section_path=[title for _, title in heading_stack],
                        clause_id=_extract_clause_id(para_text),
                    )
                )
            idx += 3
            continue

        idx += 1

    if not blocks:
        raise UnsupportedDocumentError(f"Markdown file '{filename}' produced no content blocks.")

    return assemble_canonical_document(
        filename=filename,
        source_mime=source_mime,
        parser_provider=provider,
        page_count=1,
        blocks=blocks,
    )


def _slice_lines(lines: list[str], start_line: int, end_line: int) -> str:
    return "\n".join(lines[max(0, start_line - 1) : end_line]).strip()


def _parse_python(
    content: bytes,
    *,
    filename: str,
    source_mime: str,
    provider: ParserProvider = "pymupdf",
) -> ParsedDocument:
    source = _decode_utf8(content, filename)
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        raise UnsupportedDocumentError(
            f"Python file '{filename}' has invalid syntax at line {exc.lineno}: {exc.msg}"
        ) from exc

    lines = source.splitlines()
    module_name = Path(filename).stem
    blocks: list[ParsedBlock] = []

    first_symbol_line = len(lines) + 1
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            first_symbol_line = min(first_symbol_line, node.lineno)

    if first_symbol_line > 1:
        preamble = _slice_lines(lines, 1, first_symbol_line - 1)
        if preamble:
            blocks.append(
                ParsedBlock(
                    block_type="code",
                    text=preamble,
                    page_number=1,
                    section_path=[module_name],
                    metadata={
                        "symbol_type": "module",
                        "symbol_name": module_name,
                        "line_start": 1,
                        "line_end": first_symbol_line - 1,
                    },
                )
            )

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end_line = node.end_lineno or node.lineno
            snippet = _slice_lines(lines, node.lineno, end_line)
            if snippet:
                blocks.append(
                    ParsedBlock(
                        block_type="code",
                        text=snippet,
                        page_number=1,
                        section_path=[module_name, node.name],
                        metadata={
                            "symbol_type": "function",
                            "symbol_name": node.name,
                            "line_start": node.lineno,
                            "line_end": end_line,
                        },
                    )
                )
        elif isinstance(node, ast.ClassDef):
            end_line = node.end_lineno or node.lineno
            methods = [
                child
                for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            if not methods:
                snippet = _slice_lines(lines, node.lineno, end_line)
                if snippet:
                    blocks.append(
                        ParsedBlock(
                            block_type="code",
                            text=snippet,
                            page_number=1,
                            section_path=[module_name, node.name],
                            metadata={
                                "symbol_type": "class",
                                "symbol_name": node.name,
                                "line_start": node.lineno,
                                "line_end": end_line,
                            },
                        )
                    )
            else:
                class_header_end = methods[0].lineno - 1
                header_text = _slice_lines(lines, node.lineno, class_header_end)
                if header_text:
                    blocks.append(
                        ParsedBlock(
                            block_type="code",
                            text=header_text,
                            page_number=1,
                            section_path=[module_name, node.name],
                            metadata={
                                "symbol_type": "class",
                                "symbol_name": node.name,
                                "line_start": node.lineno,
                                "line_end": class_header_end,
                            },
                        )
                    )
                for method in methods:
                    m_end = method.end_lineno or method.lineno
                    m_text = _slice_lines(lines, method.lineno, m_end)
                    if m_text:
                        blocks.append(
                            ParsedBlock(
                                block_type="code",
                                text=m_text,
                                page_number=1,
                                section_path=[module_name, node.name, method.name],
                                metadata={
                                    "symbol_type": "method",
                                    "symbol_name": f"{node.name}.{method.name}",
                                    "line_start": method.lineno,
                                    "line_end": m_end,
                                },
                            )
                        )

    if not blocks:
        blocks.append(
            ParsedBlock(
                block_type="code",
                text=source.strip(),
                page_number=1,
                section_path=[module_name],
                metadata={
                    "symbol_type": "module",
                    "symbol_name": module_name,
                    "line_start": 1,
                    "line_end": len(lines),
                },
            )
        )

    return assemble_canonical_document(
        filename=filename,
        source_mime=source_mime,
        parser_provider=provider,
        page_count=1,
        blocks=blocks,
    )


@dataclass(slots=True)
class _ExtractedPdfPage:
    page_number: int
    blocks: list[ParsedBlock]
    section_path_at_end: list[str]
    visual_png_bytes: bytes | None = None


def _point_in_bbox(x: float, y: float, bbox: tuple[float, float, float, float]) -> bool:
    x0, top, x1, bottom = bbox
    return (x0 - 2.0) <= x <= (x1 + 2.0) and (top - 2.0) <= y <= (bottom + 2.0)


def _extract_pdf_pymupdf_sync(content: bytes, filename: str) -> tuple[int, list[_ExtractedPdfPage]]:
    try:
        pdf_doc: Any = _PYMUPDF.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise UnsupportedDocumentError(f"Malformed or unreadable PDF '{filename}': {exc}") from exc

    if len(pdf_doc) == 0:
        pdf_doc.close()
        raise UnsupportedDocumentError(f"PDF '{filename}' contains zero pages.")

    pages_out: list[_ExtractedPdfPage] = []
    running_section: list[str] = []

    try:
        with pdfplumber.open(io.BytesIO(content)) as plumber_pdf:
            page_count = len(pdf_doc)
            for page_idx in range(page_count):
                page_num = page_idx + 1
                fitz_page = pdf_doc[page_idx]
                plumber_page = plumber_pdf.pages[page_idx]

                table_bboxes: list[tuple[float, float, float, float]] = []
                table_items: list[tuple[float, ParsedBlock]] = []

                for table in plumber_page.find_tables():
                    rows = table.extract()
                    if not rows or len(rows) < 2:
                        continue
                    md_table = _rows_to_markdown_table(rows)
                    if not md_table:
                        continue
                    bbox = (
                        float(table.bbox[0]),
                        float(table.bbox[1]),
                        float(table.bbox[2]),
                        float(table.bbox[3]),
                    )
                    table_bboxes.append(bbox)
                    table_items.append(
                        (
                            bbox[1],
                            ParsedBlock(
                                block_type="table",
                                text=md_table,
                                page_number=page_num,
                                section_path=list(running_section),
                            ),
                        )
                    )

                text_dict: dict[str, Any] = fitz_page.get_text("dict")
                raw_blocks = text_dict.get("blocks", [])
                font_sizes: list[float] = []
                for raw in raw_blocks:
                    if raw.get("type") != 0:
                        continue
                    for line in raw.get("lines", []):
                        for span in line.get("spans", []):
                            if str(span.get("text", "")).strip():
                                font_sizes.append(float(span.get("size", 11.0)))

                median_size = statistics.median(font_sizes) if font_sizes else 11.0
                positioned: list[tuple[float, ParsedBlock]] = []

                for raw in raw_blocks:
                    if raw.get("type") != 0:
                        continue
                    bbox = raw.get("bbox", (0.0, 0.0, 0.0, 0.0))
                    cx = (float(bbox[0]) + float(bbox[2])) / 2.0
                    cy = (float(bbox[1]) + float(bbox[3])) / 2.0
                    if any(_point_in_bbox(cx, cy, tb) for tb in table_bboxes):
                        continue

                    line_texts: list[str] = []
                    span_sizes: list[float] = []
                    mono_chars = 0
                    total_chars = 0

                    for line in raw.get("lines", []):
                        parts: list[str] = []
                        for span in line.get("spans", []):
                            span_text = str(span.get("text", ""))
                            if not span_text:
                                continue
                            parts.append(span_text)
                            stripped_len = len(span_text.strip())
                            if stripped_len:
                                span_sizes.append(float(span.get("size", median_size)))
                                total_chars += stripped_len
                                flags = int(span.get("flags", 0))
                                if flags & 8:
                                    mono_chars += stripped_len
                        joined_line = "".join(parts).rstrip()
                        if joined_line.strip():
                            line_texts.append(joined_line)

                    block_text = "\n".join(line_texts).strip()
                    if not block_text:
                        continue

                    max_size = max(span_sizes) if span_sizes else median_size
                    is_mono = total_chars > 0 and (mono_chars / total_chars) >= 0.7
                    is_heading = (
                        not is_mono
                        and len(block_text) <= 140
                        and "\n" not in block_text
                        and max_size >= median_size * 1.18
                    )

                    if is_heading:
                        running_section = [block_text]
                        positioned.append(
                            (
                                float(bbox[1]),
                                ParsedBlock(
                                    block_type="heading",
                                    text=block_text,
                                    page_number=page_num,
                                    section_path=list(running_section),
                                    clause_id=_extract_clause_id(block_text),
                                ),
                            )
                        )
                    elif is_mono:
                        positioned.append(
                            (
                                float(bbox[1]),
                                ParsedBlock(
                                    block_type="code",
                                    text=block_text,
                                    page_number=page_num,
                                    section_path=list(running_section),
                                ),
                            )
                        )
                    else:
                        positioned.append(
                            (
                                float(bbox[1]),
                                ParsedBlock(
                                    block_type="paragraph",
                                    text=block_text,
                                    page_number=page_num,
                                    section_path=list(running_section),
                                    clause_id=_extract_clause_id(block_text),
                                ),
                            )
                        )

                for table_y, table_block in table_items:
                    table_block.section_path = list(running_section)
                    positioned.append((table_y, table_block))

                positioned.sort(key=lambda item: item[0])
                page_blocks = [block for _, block in positioned]

                plain_text = str(fitz_page.get_text("text")).strip()
                image_count = len(fitz_page.get_images(full=True))
                drawing_count = len(fitz_page.get_drawings())
                needs_vision = (image_count > 0 and len(plain_text) < 250) or (
                    drawing_count >= 12 and len(plain_text) < 350 and not table_items
                )
                visual_png: bytes | None = None
                if needs_vision:
                    pixmap: Any = fitz_page.get_pixmap(matrix=_PYMUPDF.Matrix(2, 2))
                    visual_png = bytes(pixmap.tobytes("png"))

                pages_out.append(
                    _ExtractedPdfPage(
                        page_number=page_num,
                        blocks=page_blocks,
                        section_path_at_end=list(running_section),
                        visual_png_bytes=visual_png,
                    )
                )
    finally:
        pdf_doc.close()

    return len(pages_out), pages_out


async def _transcribe_visual(
    *,
    gateway: LLMGateway,
    image_bytes: bytes,
    image_mime_type: str,
    context_hint: str,
    page_number: int | None,
    section_path: list[str],
) -> ParsedBlock:
    response = await gateway.complete(
        CompletionRequest(
            tier=ModelTier.FAST,
            prompt_template=PROMPT_VISUAL_PAGE_EXTRACT,
            user_prompt=context_hint,
            image_bytes=image_bytes,
            image_mime_type=image_mime_type,
            temperature=0.0,
            max_output_tokens=1024,
        )
    )
    digest = hashlib.sha256(image_bytes).hexdigest()[:12]
    return ParsedBlock(
        block_type="visual_page",
        text=response.text.strip(),
        page_number=page_number,
        section_path=list(section_path),
        clause_id=_extract_clause_id(response.text),
        metadata={
            "image_sha256": digest,
            "vision_model": response.model,
            "vision_tier": response.tier.value,
        },
    )


async def _parse_pdf_pymupdf(
    content: bytes,
    *,
    filename: str,
    source_mime: str,
    gateway: LLMGateway | None,
) -> ParsedDocument:
    page_count, pages = await asyncio.to_thread(_extract_pdf_pymupdf_sync, content, filename)
    all_blocks: list[ParsedBlock] = []

    for page in pages:
        all_blocks.extend(page.blocks)
        if page.visual_png_bytes is not None and gateway is not None:
            visual_block = await _transcribe_visual(
                gateway=gateway,
                image_bytes=page.visual_png_bytes,
                image_mime_type="image/png",
                context_hint=(
                    f"Transcribe charts, KPIs, tables, and flowcharts from '{filename}' "
                    f"page {page.page_number}."
                ),
                page_number=page.page_number,
                section_path=page.section_path_at_end,
            )
            all_blocks.append(visual_block)

    if not all_blocks:
        raise UnsupportedDocumentError(
            f"PDF '{filename}' contained no extractable text or visual content."
        )

    return assemble_canonical_document(
        filename=filename,
        source_mime=source_mime,
        parser_provider="pymupdf",
        page_count=page_count,
        blocks=all_blocks,
    )


async def _parse_image(
    content: bytes,
    *,
    filename: str,
    source_mime: str,
    gateway: LLMGateway | None,
    provider: ParserProvider = "pymupdf",
) -> ParsedDocument:
    if gateway is None:
        raise UnsupportedDocumentError(
            f"An LLMGateway is required to transcribe standalone image '{filename}'."
        )
    visual_block = await _transcribe_visual(
        gateway=gateway,
        image_bytes=content,
        image_mime_type=source_mime,
        context_hint=(
            f"Transcribe all visible charts, KPIs, tables, text, and flowcharts "
            f"from standalone image '{filename}'."
        ),
        page_number=1,
        section_path=[],
    )
    return assemble_canonical_document(
        filename=filename,
        source_mime=source_mime,
        parser_provider=provider,
        page_count=1,
        blocks=[visual_block],
    )


def _extract_item_page_number(item: Any) -> int | None:
    prov = getattr(item, "prov", None)
    if prov:
        first = prov[0]
        page_no = getattr(first, "page_no", None)
        if isinstance(page_no, int):
            return page_no
    return None


def _extract_picture_png_bytes(item: Any, doc: Any) -> bytes | None:
    get_image = getattr(item, "get_image", None)
    if not callable(get_image):
        return None
    image_obj = get_image(doc)
    if image_obj is None:
        return None
    if isinstance(image_obj, (bytes, bytearray)):
        return bytes(image_obj)
    save_fn = getattr(image_obj, "save", None)
    if callable(save_fn):
        buffer = io.BytesIO()
        save_fn(buffer, format="PNG")
        return buffer.getvalue()
    return None


def _export_table_markdown(item: Any, doc: Any) -> str:
    exporter = getattr(item, "export_to_markdown", None)
    if not callable(exporter):
        return ""
    try:
        return str(exporter(doc)).strip()
    except TypeError:
        return str(exporter()).strip()


class DoclingParser:
    """Optional IBM Docling backend with bounded VRAM concurrency and cropped-figure vision."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        converter: Any | None = None,
        semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._converter = converter
        self._semaphore = semaphore

    def _get_converter(self) -> Any:
        if self._converter is not None:
            return self._converter
        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption
        except ImportError as exc:
            raise ParserDependencyError(
                "PARSER_PROVIDER=docling requires the optional Docling extra. "
                "Install it with: uv sync --project apps/api --extra docling"
            ) from exc

        pipeline_options = PdfPipelineOptions(
            do_ocr=True,
            do_table_structure=True,
            generate_picture_images=True,
            images_scale=2.0,
        )
        self._converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
            }
        )
        return self._converter

    def _convert_bytes_sync(self, content: bytes, suffix: str) -> Any:
        converter = self._get_converter()
        with tempfile.NamedTemporaryFile(suffix=suffix or ".bin", delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)
        try:
            result = converter.convert(tmp_path)
            return getattr(result, "document", result)
        finally:
            tmp_path.unlink(missing_ok=True)

    async def map_docling_document(
        self,
        doc: Any,
        *,
        filename: str,
        source_mime: str,
        gateway: LLMGateway | None = None,
    ) -> ParsedDocument:
        blocks: list[ParsedBlock] = []
        heading_stack: list[tuple[int, str]] = []
        max_page = 1
        picture_index = 0

        for item, level in doc.iterate_items():
            page_num = _extract_item_page_number(item)
            if page_num is not None:
                max_page = max(max_page, page_num)

            raw_label = str(getattr(item, "label", "")).lower()
            type_name = type(item).__name__.lower()
            kind = f"{raw_label} {type_name}"

            if "picture" in kind or (
                callable(getattr(item, "get_image", None))
                and not callable(getattr(item, "export_to_markdown", None))
            ):
                png_bytes = _extract_picture_png_bytes(item, doc)
                if png_bytes and gateway is not None:
                    picture_index += 1
                    visual_block = await _transcribe_visual(
                        gateway=gateway,
                        image_bytes=png_bytes,
                        image_mime_type="image/png",
                        context_hint=(
                            f"Transcribe cropped figure #{picture_index} from '{filename}' "
                            f"(page {page_num or 1})."
                        ),
                        page_number=page_num or 1,
                        section_path=[title for _, title in heading_stack],
                    )
                    visual_block.metadata["figure_index"] = picture_index
                    blocks.append(visual_block)
                continue

            if "table" in kind or callable(getattr(item, "export_to_markdown", None)):
                md_table = _export_table_markdown(item, doc)
                if md_table:
                    blocks.append(
                        ParsedBlock(
                            block_type="table",
                            text=md_table,
                            page_number=page_num or 1,
                            section_path=[title for _, title in heading_stack],
                        )
                    )
                continue

            text_value = str(getattr(item, "text", "") or "").strip()
            if not text_value:
                continue

            if "header" in kind or "title" in kind:
                depth = int(level) if isinstance(level, int) and level >= 1 else 1
                heading_stack = [(lvl, title) for lvl, title in heading_stack if lvl < depth]
                heading_stack.append((depth, text_value))
                blocks.append(
                    ParsedBlock(
                        block_type="heading",
                        text=text_value,
                        page_number=page_num or 1,
                        section_path=[title for _, title in heading_stack],
                        clause_id=_extract_clause_id(text_value),
                    )
                )
            elif "code" in kind:
                blocks.append(
                    ParsedBlock(
                        block_type="code",
                        text=text_value,
                        page_number=page_num or 1,
                        section_path=[title for _, title in heading_stack],
                    )
                )
            else:
                blocks.append(
                    ParsedBlock(
                        block_type="paragraph",
                        text=text_value,
                        page_number=page_num or 1,
                        section_path=[title for _, title in heading_stack],
                        clause_id=_extract_clause_id(text_value),
                    )
                )

        if not blocks:
            raise UnsupportedDocumentError(
                f"Docling produced no extractable content for '{filename}'."
            )

        return assemble_canonical_document(
            filename=filename,
            source_mime=source_mime,
            parser_provider="docling",
            page_count=max_page,
            blocks=blocks,
        )

    async def parse(
        self,
        content: bytes,
        *,
        filename: str,
        source_mime: str,
        gateway: LLMGateway | None = None,
    ) -> ParsedDocument:
        semaphore = self._semaphore or _get_docling_semaphore(
            self._settings.docling_max_concurrency
        )
        suffix = Path(filename).suffix.lower()
        async with semaphore:
            doc = await asyncio.to_thread(self._convert_bytes_sync, content, suffix)
        return await self.map_docling_document(
            doc,
            filename=filename,
            source_mime=source_mime,
            gateway=gateway,
        )


async def parse_document(
    content: bytes,
    *,
    filename: str,
    mime_type: str | None = None,
    gateway: LLMGateway | None = None,
    parser_provider: ParserProvider | None = None,
    settings: Settings | None = None,
    docling_parser: DoclingParser | None = None,
) -> ParsedDocument:
    """Parse an enterprise document into canonical-offset ParsedBlock entries."""
    if not content:
        raise UnsupportedDocumentError(f"Document '{filename}' is empty (0 bytes).")

    active_settings = settings or get_settings()
    active_provider: ParserProvider = parser_provider or active_settings.parser_provider
    kind, resolved_mime = _resolve_format(filename, mime_type)

    if kind == "python":
        return _parse_python(
            content,
            filename=filename,
            source_mime=resolved_mime,
            provider=active_provider,
        )

    if active_provider == "docling":
        parser = docling_parser or DoclingParser(settings=active_settings)
        return await parser.parse(
            content,
            filename=filename,
            source_mime=resolved_mime,
            gateway=gateway,
        )

    if kind == "office":
        raise UnsupportedDocumentError(
            f"Format '{resolved_mime}' ('{filename}') requires PARSER_PROVIDER=docling. "
            "Install the optional extra with: uv sync --project apps/api --extra docling"
        )
    if kind == "pdf":
        return await _parse_pdf_pymupdf(
            content,
            filename=filename,
            source_mime=resolved_mime,
            gateway=gateway,
        )
    if kind == "markdown":
        return _parse_markdown(
            content,
            filename=filename,
            source_mime=resolved_mime,
            provider="pymupdf",
        )
    if kind == "image":
        return await _parse_image(
            content,
            filename=filename,
            source_mime=resolved_mime,
            gateway=gateway,
            provider="pymupdf",
        )
    if kind == "text":
        return _parse_text(content, filename=filename, source_mime=resolved_mime)

    raise UnsupportedDocumentError(f"Unsupported format '{resolved_mime}' for '{filename}'.")
