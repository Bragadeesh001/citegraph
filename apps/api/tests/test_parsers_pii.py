import asyncio
import io
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from citegraph.config import Settings
from citegraph.gateway.fake import FakeGeminiGateway
from citegraph.gateway.types import CompletionRequest, CompletionResponse, ModelTier
from citegraph.ingestion.parsers import DoclingParser, parse_document
from citegraph.ingestion.pii import redact_document, redact_document_async, redact_text
from citegraph.ingestion.types import (
    ParsedDocument,
    ParserDependencyError,
    UnsupportedDocumentError,
)


def _make_sample_png_bytes() -> bytes:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 120, 80), False)
    pix.clear_with(220)
    return bytes(pix.tobytes("png"))


def _build_multipage_policy_pdf() -> bytes:
    doc = pymupdf.open()

    # Page 1: Heading, clause paragraph, and monospace code snippet
    page1 = doc.new_page(width=595, height=842)
    page1.insert_text((50, 70), "Section 4: Coverage Sub-Limits", fontsize=18, fontname="helv")
    page1.insert_text(
        (50, 115),
        "Clause 4.2 specifies a 24-month waiting period for Cataract surgery under active plans.",
        fontsize=11,
        fontname="helv",
    )
    page1.insert_text(
        (50, 160),
        "limit_amount = sum_insured * 0.01",
        fontsize=10,
        fontname="cour",
    )

    # Page 2: Section heading + drawn table grid for pdfplumber
    page2 = doc.new_page(width=595, height=842)
    page2.insert_text((50, 70), "Section 5: Sub-Limit Schedule", fontsize=18, fontname="helv")

    rows = [
        ["Benefit", "Cap", "Waiting Period"],
        ["Room Rent", "1% of Sum Insured", "None"],
        ["Cataract", "INR 40,000 per eye", "24 months"],
    ]
    x_cols = [50.0, 210.0, 390.0, 540.0]
    y_rows = [110.0, 140.0, 170.0, 200.0]

    for y in y_rows:
        page2.draw_line((x_cols[0], y), (x_cols[-1], y), color=(0, 0, 0), width=1.0)
    for x in x_cols:
        page2.draw_line((x, y_rows[0]), (x, y_rows[-1]), color=(0, 0, 0), width=1.0)

    for r_idx, row in enumerate(rows):
        for c_idx, cell in enumerate(row):
            page2.insert_text(
                (x_cols[c_idx] + 6, y_rows[r_idx] + 20),
                cell,
                fontsize=10,
                fontname="helv",
            )

    pdf_bytes = bytes(doc.tobytes())
    doc.close()
    return pdf_bytes


def _build_visual_chart_pdf_with_pii() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text(
        (50, 60),
        "Q4 Claims KPI Chart — Policy POL-2026-884120",
        fontsize=14,
        fontname="helv",
    )
    png_bytes = _make_sample_png_bytes()
    page.insert_image(pymupdf.Rect(50, 100, 420, 340), stream=png_bytes)
    pdf_bytes = bytes(doc.tobytes())
    doc.close()
    return pdf_bytes


def _assert_canonical_offsets(parsed: ParsedDocument) -> None:
    assert parsed.blocks, "Expected at least one parsed block"
    assert parsed.canonical_text
    for block in parsed.blocks:
        assert block.char_end > block.char_start
        assert parsed.canonical_text[block.char_start : block.char_end] == block.text


class _RecordingVisualGateway:
    """Wraps FakeGeminiGateway to record vision calls and inject synthetic PII into chart output."""

    def __init__(self, *, inject_pii: bool = False) -> None:
        self._inner = FakeGeminiGateway()
        self._inject_pii = inject_pii
        self.calls: list[CompletionRequest] = []

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        self.calls.append(request)
        response = await self._inner.complete(request)
        if self._inject_pii and request.image_bytes is not None:
            response = CompletionResponse(
                text=(
                    f"{response.text}\n"
                    "Chart annotation: Owner ravi.sharma@example.com | "
                    "PAN ABCDE1234F | Mobile +91 98765 43210"
                ),
                model=response.model,
                tier=response.tier,
                prompt_name=response.prompt_name,
                prompt_version=response.prompt_version,
                tokens_in=response.tokens_in,
                tokens_out=response.tokens_out,
                cost_usd=response.cost_usd,
                latency_ms=response.latency_ms,
            )
        return response


@dataclass
class _StubProv:
    page_no: int


class _StubHeaderItem:
    label = "section_header"

    def __init__(self, text: str, page_no: int) -> None:
        self.text = text
        self.prov = [_StubProv(page_no)]


class _StubTextItem:
    label = "text"

    def __init__(self, text: str, page_no: int) -> None:
        self.text = text
        self.prov = [_StubProv(page_no)]


class _StubTableItem:
    label = "table"

    def __init__(self, markdown: str, page_no: int) -> None:
        self._markdown = markdown
        self.prov = [_StubProv(page_no)]

    def export_to_markdown(self, _doc: Any = None) -> str:
        return self._markdown


class _StubPilImage:
    def __init__(self, png_bytes: bytes) -> None:
        self._png_bytes = png_bytes

    def save(self, buf: io.BytesIO, format: str = "PNG") -> None:
        assert format == "PNG"
        buf.write(self._png_bytes)


class _StubPictureItem:
    label = "picture"

    def __init__(self, png_bytes: bytes, page_no: int) -> None:
        self._png_bytes = png_bytes
        self.prov = [_StubProv(page_no)]

    def get_image(self, _doc: Any) -> _StubPilImage:
        return _StubPilImage(self._png_bytes)


class _StubDoclingDocument:
    def __init__(self, items: list[tuple[Any, int]]) -> None:
        self._items = items

    def iterate_items(self) -> list[tuple[Any, int]]:
        return list(self._items)


class _StubDoclingResult:
    def __init__(self, document: _StubDoclingDocument) -> None:
        self.document = document


class _StubDoclingConverter:
    def __init__(self, doc: _StubDoclingDocument, *, delay_seconds: float = 0.0) -> None:
        self._doc = doc
        self._delay_seconds = delay_seconds
        self._lock = threading.Lock()
        self.active_now = 0
        self.max_concurrent = 0
        self.converted_paths: list[str] = []

    def convert(self, path: Path) -> _StubDoclingResult:
        with self._lock:
            self.active_now += 1
            self.max_concurrent = max(self.max_concurrent, self.active_now)
            self.converted_paths.append(str(path))
        try:
            if self._delay_seconds > 0:
                time.sleep(self._delay_seconds)
            return _StubDoclingResult(self._doc)
        finally:
            with self._lock:
                self.active_now -= 1


async def test_pymupdf_multipage_pdf_clauses_code_and_markdown_table() -> None:
    pdf_bytes = _build_multipage_policy_pdf()
    parsed = await parse_document(
        pdf_bytes,
        filename="star_health_policy.pdf",
        mime_type="application/pdf",
        parser_provider="pymupdf",
    )

    assert parsed.parser_provider == "pymupdf"
    assert parsed.page_count == 2
    _assert_canonical_offsets(parsed)

    block_types = {block.block_type for block in parsed.blocks}
    assert {"heading", "paragraph", "code", "table"}.issubset(block_types)

    table_blocks = [b for b in parsed.blocks if b.block_type == "table"]
    assert len(table_blocks) == 1
    assert table_blocks[0].page_number == 2
    assert "| Benefit | Cap | Waiting Period |" in table_blocks[0].text
    assert "| Cataract | INR 40,000 per eye | 24 months |" in table_blocks[0].text

    clause_blocks = [b for b in parsed.blocks if b.clause_id == "Clause 4.2"]
    assert len(clause_blocks) == 1
    assert clause_blocks[0].page_number == 1


async def test_pymupdf_visual_chart_pdf_vision_and_zero_pii_leak() -> None:
    pdf_bytes = _build_visual_chart_pdf_with_pii()
    gateway = _RecordingVisualGateway(inject_pii=True)

    parsed = await parse_document(
        pdf_bytes,
        filename="powerbi_dashboard.pdf",
        mime_type="application/pdf",
        gateway=gateway,
        parser_provider="pymupdf",
    )

    assert len(gateway.calls) == 1
    assert gateway.calls[0].tier is ModelTier.FAST
    assert gateway.calls[0].image_bytes is not None
    assert gateway.calls[0].image_mime_type == "image/png"

    visual_blocks = [b for b in parsed.blocks if b.block_type == "visual_page"]
    assert len(visual_blocks) == 1
    assert visual_blocks[0].page_number == 1
    assert "Primary KPI" in visual_blocks[0].text
    _assert_canonical_offsets(parsed)

    redacted = await redact_document_async(parsed)
    _assert_canonical_offsets(redacted)
    assert redacted.redaction_report is not None
    assert redacted.redaction_report.total_redactions >= 4

    for raw_pii in ("POL-2026-884120", "ravi.sharma@example.com", "ABCDE1234F", "+91 98765 43210"):
        assert raw_pii not in redacted.canonical_text

    assert "[REDACTED_POLICY_ID]" in redacted.canonical_text
    assert "[REDACTED_EMAIL]" in redacted.canonical_text
    assert "[REDACTED_PAN]" in redacted.canonical_text
    assert "[REDACTED_PHONE]" in redacted.canonical_text


async def test_docling_adapter_mapping_semaphore_pii_and_missing_extra() -> None:
    stub_doc = _StubDoclingDocument(
        [
            (_StubHeaderItem("Section 1: Member Claims Overview", page_no=1), 1),
            (
                _StubTextItem(
                    "Clause 1.1 covers member Aadhaar 2345 6789 0123 and PAN ABCDE1234F.",
                    page_no=1,
                ),
                1,
            ),
            (
                _StubTableItem(
                    "| Policy ID | Benefit | Limit |\n"
                    "| --- | --- | --- |\n"
                    "| POL-2026-991122 | Room Rent | 1% of Sum Insured |",
                    page_no=2,
                ),
                1,
            ),
            (_StubPictureItem(_make_sample_png_bytes(), page_no=2), 1),
        ]
    )
    converter = _StubDoclingConverter(stub_doc, delay_seconds=0.08)
    gateway = _RecordingVisualGateway(inject_pii=True)
    settings = Settings(parser_provider="docling", docling_max_concurrency=1)
    docling_parser = DoclingParser(settings=settings, converter=converter)

    # Run two parses concurrently to verify asyncio.Semaphore(docling_max_concurrency=1)
    parsed_a, parsed_b = await asyncio.gather(
        parse_document(
            b"%PDF-1.4 synthetic docling payload",
            filename="claims_report.pdf",
            mime_type="application/pdf",
            gateway=gateway,
            parser_provider="docling",
            settings=settings,
            docling_parser=docling_parser,
        ),
        parse_document(
            b"%PDF-1.4 synthetic docling payload 2",
            filename="claims_report_2.pdf",
            mime_type="application/pdf",
            gateway=gateway,
            parser_provider="docling",
            settings=settings,
            docling_parser=docling_parser,
        ),
    )

    assert converter.max_concurrent == 1
    assert parsed_a.parser_provider == "docling"
    assert parsed_a.page_count == 2
    assert parsed_b.parser_provider == "docling"
    _assert_canonical_offsets(parsed_a)

    block_types = [b.block_type for b in parsed_a.blocks]
    assert block_types == ["heading", "paragraph", "table", "visual_page"]
    assert parsed_a.blocks[2].section_path == ["Section 1: Member Claims Overview"]
    assert parsed_a.blocks[3].metadata["figure_index"] == 1
    assert all(call.tier is ModelTier.FAST for call in gateway.calls)

    # Redact 100% of Docling output (OCR text, TableFormer table, cropped chart Markdown)
    redacted = redact_document(parsed_a)
    _assert_canonical_offsets(redacted)
    assert redacted.redaction_report is not None
    assert redacted.redaction_report.counts_by_type["AADHAAR"] == 1
    assert redacted.redaction_report.counts_by_type["POLICY_ID"] == 1
    assert redacted.redaction_report.counts_by_type["PAN"] == 2
    assert redacted.redaction_report.counts_by_type["EMAIL"] == 1
    assert redacted.redaction_report.counts_by_type["PHONE"] == 1

    for raw_pii in (
        "2345 6789 0123",
        "ABCDE1234F",
        "POL-2026-991122",
        "ravi.sharma@example.com",
        "+91 98765 43210",
    ):
        assert raw_pii not in redacted.canonical_text

    # Without the optional docling extra installed, requesting docling raises ParserDependencyError
    bare_parser = DoclingParser(settings=settings)
    with pytest.raises(ParserDependencyError) as exc_info:
        await bare_parser.parse(
            b"%PDF-1.4",
            filename="missing_extra.pdf",
            source_mime="application/pdf",
        )
    assert "uv sync --project apps/api --extra docling" in str(exc_info.value)


async def test_markdown_rfc_and_python_ast_parsers() -> None:
    md_content = (
        b"# RFC 007: Grounded Retrieval\n\n"
        b"All answers must cite exact chunks.\n\n"
        b"## 2. Verification Rules\n\n"
        b"Clause 2.1 requires exact substring matches.\n\n"
        b"```python\n"
        b"assert quote in chunk_text\n"
        b"```\n"
    )

    md_doc = await parse_document(
        md_content,
        filename="rfc_007.md",
        mime_type="text/markdown",
        parser_provider="pymupdf",
    )
    _assert_canonical_offsets(md_doc)
    nested_blocks = [
        b
        for b in md_doc.blocks
        if b.section_path == ["RFC 007: Grounded Retrieval", "2. Verification Rules"]
    ]
    assert len(nested_blocks) == 3
    assert any(
        b.block_type == "code" and "assert quote in chunk_text" in b.text for b in nested_blocks
    )

    py_content = (
        b'"""Policy pricing utilities."""\n\n'
        b"class SubLimitRule:\n"
        b"    rate: float = 0.01\n\n"
        b"    def compute(self, sum_insured: float) -> float:\n"
        b"        return sum_insured * self.rate\n\n"
        b"async def evaluate_claim(amount: float) -> bool:\n"
        b"    return amount > 0\n"
    )

    py_doc = await parse_document(
        py_content,
        filename="pricing_rules.py",
        mime_type="text/x-python",
        parser_provider="pymupdf",
    )
    _assert_canonical_offsets(py_doc)
    symbol_paths = [b.section_path for b in py_doc.blocks]
    assert ["pricing_rules"] in symbol_paths
    assert ["pricing_rules", "SubLimitRule"] in symbol_paths
    assert ["pricing_rules", "SubLimitRule", "compute"] in symbol_paths
    assert ["pricing_rules", "evaluate_claim"] in symbol_paths


async def test_pii_redaction_exact_placeholders_and_counts() -> None:
    sample = (
        "Applicant Aadhaar: 2345 6789 0123 and secondary UID 987654321012. "
        "PAN card: ABCDE1234F. "
        "Policy ID: POL-2026-884120. "
        "Contact mobile: +91 98765 43210 or 9123456789. "
        "Email: claim.holder@acme-insure.in."
    )

    redacted, report = redact_text(sample)

    assert report.counts_by_type == {
        "AADHAAR": 2,
        "EMAIL": 1,
        "PAN": 1,
        "PHONE": 2,
        "POLICY_ID": 1,
    }
    assert report.total_redactions == 7

    assert "[REDACTED_AADHAAR]" in redacted
    assert "[REDACTED_PAN]" in redacted
    assert "[REDACTED_POLICY_ID]" in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "[REDACTED_EMAIL]" in redacted

    for raw in (
        "2345 6789 0123",
        "987654321012",
        "ABCDE1234F",
        "POL-2026-884120",
        "+91 98765 43210",
        "9123456789",
        "claim.holder@acme-insure.in",
    ):
        assert raw not in redacted


async def test_standalone_image_and_unsupported_document_errors() -> None:
    gateway = FakeGeminiGateway()
    png_doc = await parse_document(
        _make_sample_png_bytes(),
        filename="claims_flowchart.png",
        mime_type="image/png",
        gateway=gateway,
        parser_provider="pymupdf",
    )
    _assert_canonical_offsets(png_doc)
    assert len(png_doc.blocks) == 1
    assert png_doc.blocks[0].block_type == "visual_page"

    with pytest.raises(UnsupportedDocumentError):
        await parse_document(b"", filename="empty.pdf", mime_type="application/pdf")

    with pytest.raises(UnsupportedDocumentError):
        await parse_document(
            b"PK\x03\x04zipdata",
            filename="archive.zip",
            mime_type="application/zip",
        )

    with pytest.raises(UnsupportedDocumentError):
        await parse_document(
            b"not a real pdf binary",
            filename="corrupt.pdf",
            mime_type="application/pdf",
            parser_provider="pymupdf",
        )

    with pytest.raises(UnsupportedDocumentError) as office_exc:
        await parse_document(
            b"fake docx content",
            filename="handbook.docx",
            parser_provider="pymupdf",
        )
    assert "PARSER_PROVIDER=docling" in str(office_exc.value)
