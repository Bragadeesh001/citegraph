import asyncio
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from functools import lru_cache
from typing import Any, cast

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpArtifacts, NlpEngine
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import (
    OperatorConfig,
)
from presidio_anonymizer.entities import (
    RecognizerResult as AnonymizerRecognizerResult,
)

from citegraph.ingestion.types import (
    ParsedBlock,
    ParsedDocument,
    RedactionReport,
    assemble_canonical_document,
)

ENTITY_PLACEHOLDERS: dict[str, str] = {
    "IN_AADHAAR": "[REDACTED_AADHAAR]",
    "IN_PAN": "[REDACTED_PAN]",
    "INSURANCE_POLICY_ID": "[REDACTED_POLICY_ID]",
    "PHONE_NUMBER": "[REDACTED_PHONE]",
    "EMAIL_ADDRESS": "[REDACTED_EMAIL]",
}

ENTITY_REPORT_KEYS: dict[str, str] = {
    "IN_AADHAAR": "AADHAAR",
    "IN_PAN": "PAN",
    "INSURANCE_POLICY_ID": "POLICY_ID",
    "PHONE_NUMBER": "PHONE",
    "EMAIL_ADDRESS": "EMAIL",
}

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


class _OfflineRegexNlpEngine(NlpEngine):
    """Minimal zero-download NlpEngine so Presidio pattern recognizers run 100% offline."""

    def load(self) -> None:
        return None

    def is_loaded(self) -> bool:
        return True

    def process_text(self, text: str, language: str) -> NlpArtifacts:
        lemmas = _TOKEN_RE.findall(text.lower())
        return NlpArtifacts(
            entities=[],
            tokens=cast(Any, []),
            tokens_indices=[],
            lemmas=lemmas,
            nlp_engine=self,
            language=language,
        )

    def process_batch(
        self,
        texts: Iterable[str],
        language: str,
        batch_size: int = 1,
        n_process: int = 1,
        **kwargs: Any,
    ) -> Iterator[tuple[str, NlpArtifacts]]:
        for item in texts:
            yield (item, self.process_text(item, language))

    def is_stopword(self, word: str, language: str) -> bool:
        return False

    def is_punct(self, word: str, language: str) -> bool:
        return False

    def get_supported_entities(self) -> list[str]:
        return []

    def get_supported_languages(self) -> list[str]:
        return ["en"]


def _build_recognizers() -> list[PatternRecognizer]:
    aadhaar_recognizer = PatternRecognizer(
        supported_entity="IN_AADHAAR",
        name="IndianAadhaarRecognizer",
        patterns=[
            Pattern(
                name="aadhaar_grouped",
                regex=r"(?<!\d)\d{4}[\s-]\d{4}[\s-]\d{4}(?!\d)",
                score=0.95,
            ),
            Pattern(
                name="aadhaar_compact",
                regex=r"(?<!\d)\d{12}(?!\d)",
                score=0.90,
            ),
        ],
        context=["aadhaar", "aadhar", "uid", "uidai"],
    )

    pan_recognizer = PatternRecognizer(
        supported_entity="IN_PAN",
        name="IndianPanRecognizer",
        patterns=[
            Pattern(
                name="pan_format",
                regex=r"\b[A-Z]{5}[0-9]{4}[A-Z]\b",
                score=0.95,
            ),
        ],
        context=["pan", "permanent account", "tax"],
    )

    policy_recognizer = PatternRecognizer(
        supported_entity="INSURANCE_POLICY_ID",
        name="InsurancePolicyIdRecognizer",
        patterns=[
            Pattern(
                name="policy_delimited",
                regex=r"\b(?:POL|POLICY|PLCY|INS|MED|CLM|SH)[-/][A-Z0-9]{2,8}(?:[-/][A-Z0-9]{2,12})+\b",
                score=0.94,
            ),
            Pattern(
                name="policy_compact",
                regex=r"\b(?:POL|POLICY|PLCY|INS|MED)[-_]?[0-9]{6,14}\b",
                score=0.92,
            ),
            Pattern(
                name="policy_year_code",
                regex=r"\b[A-Z]{2,4}[-/]20\d{2}[-/]\d{4,10}\b",
                score=0.88,
            ),
        ],
        context=["policy", "claim", "member", "certificate"],
    )

    email_recognizer = PatternRecognizer(
        supported_entity="EMAIL_ADDRESS",
        name="EmailPatternRecognizer",
        patterns=[
            Pattern(
                name="email_rfc",
                regex=r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
                score=0.95,
            ),
        ],
        context=["email", "mail", "contact"],
    )

    phone_recognizer = PatternRecognizer(
        supported_entity="PHONE_NUMBER",
        name="IndianAndIntlPhoneRecognizer",
        patterns=[
            Pattern(
                name="india_plus91_mobile",
                regex=r"(?<!\w)\+91[\s-]?[6-9]\d{4}[\s-]?\d{5}(?!\d)",
                score=0.93,
            ),
            Pattern(
                name="intl_phone",
                regex=r"(?<!\w)\+\d{1,3}[\s-]?\(?\d{2,4}\)?[\s-]?\d{3,4}[\s-]?\d{4}(?!\d)",
                score=0.86,
            ),
            Pattern(
                name="india_local_mobile",
                regex=r"(?<![\d-])(?:0)?[6-9]\d{4}[\s-]?\d{5}(?![\d-])",
                score=0.82,
            ),
            Pattern(
                name="formatted_10_digit_phone",
                regex=r"(?<!\d)\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)",
                score=0.82,
            ),
        ],
        context=["phone", "mobile", "tel", "contact", "call"],
    )

    return [
        aadhaar_recognizer,
        pan_recognizer,
        policy_recognizer,
        email_recognizer,
        phone_recognizer,
    ]


@lru_cache(maxsize=1)
def _get_engines() -> tuple[AnalyzerEngine, AnonymizerEngine, dict[str, OperatorConfig]]:
    registry = RecognizerRegistry(supported_languages=["en"])
    for recognizer in _build_recognizers():
        registry.add_recognizer(recognizer)
    analyzer = AnalyzerEngine(
        registry=registry,
        nlp_engine=_OfflineRegexNlpEngine(),
        supported_languages=["en"],
    )
    anonymizer_cls: Any = AnonymizerEngine
    anonymizer: AnonymizerEngine = anonymizer_cls()
    operators = {
        entity: OperatorConfig("replace", {"new_value": placeholder})
        for entity, placeholder in ENTITY_PLACEHOLDERS.items()
    }
    return analyzer, anonymizer, operators


def redact_text(text: str) -> tuple[str, RedactionReport]:
    """Redact all configured PII entities from a string and return exact counts."""
    if not text:
        return text, RedactionReport()

    analyzer, anonymizer, operators = _get_engines()
    results = analyzer.analyze(
        text=text,
        entities=list(ENTITY_PLACEHOLDERS),
        language="en",
    )
    if not results:
        return text, RedactionReport()

    anonymizer_results = [
        AnonymizerRecognizerResult(
            entity_type=res.entity_type,
            start=res.start,
            end=res.end,
            score=res.score,
        )
        for res in results
    ]
    anonymized = anonymizer.anonymize(
        text=text,
        analyzer_results=anonymizer_results,
        operators=operators,
    )
    counts: Counter[str] = Counter()
    for item in anonymized.items:
        report_key = ENTITY_REPORT_KEYS.get(item.entity_type, item.entity_type)
        counts[report_key] += 1

    report = RedactionReport(
        total_redactions=sum(counts.values()),
        counts_by_type=dict(sorted(counts.items())),
    )
    return str(anonymized.text), report


def redact_document(document: ParsedDocument) -> ParsedDocument:
    """Redact all blocks and headings in a ParsedDocument and recompute exact offsets."""
    counts: Counter[str] = Counter()
    redacted_blocks: list[ParsedBlock] = []

    for block in document.blocks:
        clean_text, text_report = redact_text(block.text)
        counts.update(text_report.counts_by_type)

        clean_section_path: list[str] = []
        for segment in block.section_path:
            clean_seg, seg_report = redact_text(segment)
            counts.update(seg_report.counts_by_type)
            clean_section_path.append(clean_seg)

        redacted_blocks.append(
            ParsedBlock(
                block_type=block.block_type,
                text=clean_text,
                page_number=block.page_number,
                section_path=clean_section_path,
                clause_id=block.clause_id,
                metadata=dict(block.metadata),
            )
        )

    combined_report = RedactionReport(
        total_redactions=sum(counts.values()),
        counts_by_type=dict(sorted(counts.items())),
    )
    return assemble_canonical_document(
        filename=document.filename,
        source_mime=document.source_mime,
        parser_provider=document.parser_provider,
        page_count=document.page_count,
        blocks=redacted_blocks,
        redaction_report=combined_report,
    )


async def redact_document_async(document: ParsedDocument) -> ParsedDocument:
    """Run PII redaction in a worker thread so async FastAPI routes stay non-blocking."""
    return await asyncio.to_thread(redact_document, document)
