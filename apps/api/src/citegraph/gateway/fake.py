import hashlib
import json
import re
from decimal import Decimal

from citegraph.config import Settings, get_settings
from citegraph.gateway.types import (
    CompletionRequest,
    CompletionResponse,
    LLMGateway,
    calculate_cost_usd,
    enforce_budget,
    resolve_model_for_tier,
)

_EVIDENCE_RE = re.compile(
    r'<evidence\s+[^>]*chunk_id="([^"]+)"[^>]*>(.*?)</evidence>',
    re.DOTALL,
)
_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_VERSION_RE = re.compile(r"\b(v\d+(?:\.\d+)?)\b", re.IGNORECASE)
_CLAUSE_RE = re.compile(r"\b(Clause\s+\d+(?:\.\d+)*)\b", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "what",
        "does",
        "this",
        "that",
        "from",
        "have",
        "will",
        "are",
        "was",
        "were",
        "into",
        "about",
        "how",
        "under",
        "when",
        "which",
        "where",
        "their",
        "there",
    }
)


def _tokenize(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS}


def _fake_route(user_prompt: str) -> str:
    lower = user_prompt.lower()
    year_match = _YEAR_RE.search(user_prompt)
    version_match = _VERSION_RE.search(user_prompt)
    include_historical = any(
        marker in lower for marker in ("historical", "previous version", "superseded", "compare")
    ) or (year_match is not None and int(year_match.group(1)) < 2026)

    if any(k in lower for k in ("clause ", "section ", "sub-limit")):
        strategy = "hybrid"
    elif any(k in lower for k in ("compare", "both ", "versus", " and how ")):
        strategy = "decompose"
    elif any(k in lower for k in ("supersede", "related", "connected", "graph", "addendum")):
        strategy = "graph_rag"
    elif any(k in lower for k in ("explain ", "concept", "overview", "why does")):
        strategy = "hyde"
    elif len(user_prompt.split()) <= 4:
        strategy = "rewrite"
    else:
        strategy = "direct"

    payload = {
        "strategy": strategy,
        "reason": f"Deterministic offline route selected {strategy}",
        "include_historical": include_historical,
        "target_year": int(year_match.group(1)) if year_match else None,
        "target_version": version_match.group(1).lower() if version_match else None,
    }
    return json.dumps(payload)


def _fake_rewrite(user_prompt: str) -> str:
    cleaned = " ".join(user_prompt.strip().split())
    return json.dumps({"rewritten_query": cleaned})


def _fake_decompose(user_prompt: str) -> str:
    cleaned = " ".join(user_prompt.strip().split())
    parts = [p.strip(" ?.") for p in re.split(r"\band\b|\bversus\b|\bvs\.?\b", cleaned, flags=re.I)]
    sub_queries = [f"{part}?" for part in parts if len(part) >= 4]
    if len(sub_queries) < 2:
        sub_queries = [cleaned, f"Supporting policy details for {cleaned}"]
    return json.dumps({"sub_queries": sub_queries[:4]})


def _fake_hyde(user_prompt: str) -> str:
    cleaned = " ".join(user_prompt.strip().split())
    return json.dumps(
        {
            "hypothetical_passage": (
                f"Reference guidance addressing: {cleaned}. Covers eligibility criteria, "
                "waiting periods, limits, and active policy effective dates."
            )
        }
    )


def _fake_extract_entities(user_prompt: str) -> str:
    clauses = list(dict.fromkeys(m.group(1) for m in _CLAUSE_RE.finditer(user_prompt)))
    proper_nouns = list(
        dict.fromkeys(
            re.findall(r"\b[A-Z][a-zA-Z0-9_-]{2,}(?:\s+[A-Z][a-zA-Z0-9_-]{2,})?", user_prompt)
        )
    )
    entities = [{"name": c, "entity_type": "clause"} for c in clauses[:4]]
    for term in proper_nouns[:5]:
        if term not in clauses:
            entities.append({"name": term, "entity_type": "concept"})
    if not entities:
        entities = [{"name": "PolicyProvision", "entity_type": "concept"}]

    relations: list[dict[str, str]] = []
    for idx in range(len(entities) - 1):
        relations.append(
            {
                "source": entities[idx]["name"],
                "target": entities[idx + 1]["name"],
                "relation_type": "REFERENCES",
            }
        )
    return json.dumps({"entities": entities, "relations": relations})


def _fake_visual_extract(request: CompletionRequest) -> str:
    digest = hashlib.sha256(request.image_bytes or b"").hexdigest()[:8]
    size_bytes = len(request.image_bytes or b"")
    hint = " ".join(request.user_prompt.strip().split())[:160]
    return (
        f"## Visual Figure Summary ({digest})\n\n"
        f"Source context: {hint or 'Document visual figure'} ({size_bytes} bytes PNG).\n\n"
        "| Metric | Value | Trend |\n"
        "|---|---|---|\n"
        "| Primary KPI | 94.2% | Upward |\n"
        "| Secondary Limit | 1% of Sum Insured | Stable |\n\n"
        "Flow & Relationships:\n"
        "- Input Submitted -> [Threshold Check] --Yes--> Manual Review -> Approved\n"
        "- Input Submitted -> [Threshold Check] --No--> Auto Approved\n"
    )


def _fake_conversation_rewrite(user_prompt: str) -> str:
    lines = [line.strip() for line in user_prompt.splitlines() if line.strip()]
    latest = lines[-1] if lines else user_prompt.strip()
    for prefix in ("Follow-up:", "Question:", "Latest question:"):
        if latest.lower().startswith(prefix.lower()):
            latest = latest[len(prefix) :].strip()
            break

    context_topic = ""
    for line in lines[:-1]:
        lower = line.lower()
        if lower.startswith(("user:", "q:", "summary:", "rolling summary:")):
            context_topic = line.split(":", 1)[1].strip()

    has_pronoun = bool(re.search(r"\b(it|its|that|this|they|them|those|same)\b", latest.lower()))
    if has_pronoun and context_topic:
        standalone = f"{latest} (regarding: {context_topic[:140]})"
    else:
        standalone = latest
    return json.dumps({"standalone_question": standalone})


def _fake_conversation_summarize(user_prompt: str) -> str:
    condensed = " ".join(user_prompt.strip().split())
    summary = condensed[:1180]
    return json.dumps({"rolling_summary": summary})


def _fake_synthesize_grounded(user_prompt: str) -> str:
    evidence_blocks = [
        (match.group(1).strip(), match.group(2).strip())
        for match in _EVIDENCE_RE.finditer(user_prompt)
        if match.group(2).strip()
    ]
    if not evidence_blocks:
        return json.dumps(
            {
                "status": "abstained",
                "answer": "",
                "abstention_reason": "insufficient_evidence",
                "claims": [],
            }
        )

    question_part = _EVIDENCE_RE.sub("", user_prompt).strip()
    question_tokens = _tokenize(question_part)

    best_chunk_id = ""
    best_text = ""
    best_overlap = -1
    for chunk_id, chunk_text in evidence_blocks:
        overlap = len(question_tokens.intersection(_tokenize(chunk_text)))
        if overlap > best_overlap:
            best_overlap = overlap
            best_chunk_id = chunk_id
            best_text = chunk_text

    if question_tokens and best_overlap == 0:
        return json.dumps(
            {
                "status": "abstained",
                "answer": "",
                "abstention_reason": "insufficient_evidence",
                "claims": [],
            }
        )

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", best_text) if s.strip()]
    quote = sentences[0] if sentences else best_text[:240]
    if quote not in best_text:
        quote = best_text[: min(240, len(best_text))]

    return json.dumps(
        {
            "status": "answered",
            "answer": f"{quote} [1]",
            "abstention_reason": None,
            "claims": [
                {
                    "claim_text": quote,
                    "chunk_id": best_chunk_id,
                    "quoted_text": quote,
                }
            ],
        }
    )


def _fake_discover_open_extract(user_prompt: str) -> str:
    lower = user_prompt.lower()
    entity_types: list[dict[str, str]] = []
    relation_types: list[dict[str, str]] = []
    if any(w in lower for w in ("drug", "aspirin", "metformin", "dose", "clinical", "trial")):
        entity_types.extend(
            [
                {"type": "Drug", "example": "Aspirin"},
                {"type": "Disease", "example": "Headache"},
                {"type": "AdverseEvent", "example": "Gastric Ulcer"},
            ]
        )
        relation_types.extend(
            [
                {"type": "TREATS", "example": "Aspirin -> Headache"},
                {"type": "CAUSES", "example": "Aspirin -> Gastric Ulcer"},
            ]
        )
    elif any(w in lower for w in ("supplier", "shipment", "port", "factory", "plant")):
        entity_types.extend(
            [
                {"type": "Supplier", "example": "Apex Components"},
                {"type": "Facility", "example": "Chennai Plant"},
            ]
        )
        relation_types.extend(
            [
                {"type": "SUPPLIES", "example": "Apex Components -> Chennai Plant"},
                {"type": "SHIPS_TO", "example": "Chennai Plant -> Port of Rotterdam"},
            ]
        )
    else:
        entity_types.extend(
            [
                {"type": "Rule", "example": "Clause 4.2"},
                {"type": "Metric", "example": "24 months"},
            ]
        )
        relation_types.append({"type": "LIMITS", "example": "Clause 4.2 -> 24 months"})
    return json.dumps({"entity_types": entity_types, "relation_types": relation_types})


def _fake_discover_canonicalize(user_prompt: str) -> str:
    lower = user_prompt.lower()
    domain_line = "discovered_domain"
    for line in user_prompt.splitlines():
        if line.startswith("Target Domain Name:"):
            domain_line = line.split(":", 1)[1].strip() or "discovered_domain"
            break
    entity_types: dict[str, str] = {
        "Actor": "Organizations, regulators, teams, or stakeholders.",
        "Rule": "Policies, statutory clauses, mandates, or compliance constraints.",
        "Metric": "Quantitative limits, dosages, caps, percentages, or durations.",
    }
    relation_types: dict[str, str] = {
        "GOVERNS": "Source rule or actor regulates or administers target.",
        "LIMITS": "Source caps or imposes a ceiling on target.",
    }
    if '"drug"' in lower or "aspirin" in lower:
        entity_types["Drug"] = "Pharmaceutical compounds, medications, or therapeutic agents."
        entity_types["Disease"] = "Medical conditions, disorders, or symptoms."
        entity_types["AdverseEvent"] = "Side effects, toxicities, or clinical adverse reactions."
        relation_types["TREATS"] = "Drug or therapy treats, alleviates, or cures target disease."
        relation_types["CAUSES"] = "Drug or condition induces target adverse event or effect."
    if '"supplier"' in lower or "shipment" in lower:
        entity_types["Supplier"] = "External vendors or component manufacturers."
        entity_types["Facility"] = "Factories, plants, ports, or distribution centers."
        relation_types["SUPPLIES"] = "Supplier provides components or goods to target facility."
        relation_types["SHIPS_TO"] = "Source facility dispatches cargo to target destination."
    entity_types["Concept"] = "General domain concepts not classified above."
    relation_types["RELATES_TO"] = "General directed link when no specific relation fits."
    return json.dumps(
        {
            "name": domain_line,
            "description": f"Offline canonicalized ontology for {domain_line}.",
            "entity_types": entity_types,
            "relation_types": relation_types,
        }
    )


def _fake_eval_judge(user_prompt: str) -> str:
    has_evidence = bool(_EVIDENCE_RE.search(user_prompt)) or "evidence" in user_prompt.lower()
    score = 0.95 if has_evidence else 0.85
    return json.dumps(
        {
            "faithfulness": score,
            "context_precision": 0.92,
            "reasoning": "Deterministic offline judge evaluation completed.",
        }
    )


class FakeGeminiGateway:
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def model_for_tier(self, tier_request: CompletionRequest) -> str:
        return resolve_model_for_tier(tier_request.tier, self._settings)

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        estimated_in, _ = enforce_budget(request, self._settings)
        model_name = resolve_model_for_tier(request.tier, self._settings)
        name = request.prompt_template.name

        if name == "visual_page_extract" or request.image_bytes is not None:
            text = _fake_visual_extract(request)
        elif name == "classify_route":
            text = _fake_route(request.user_prompt)
        elif name == "rewrite_query":
            text = _fake_rewrite(request.user_prompt)
        elif name == "decompose_query":
            text = _fake_decompose(request.user_prompt)
        elif name == "hyde_draft":
            text = _fake_hyde(request.user_prompt)
        elif name == "extract_entities":
            text = _fake_extract_entities(request.user_prompt)
        elif name == "discover_open_extract":
            text = _fake_discover_open_extract(request.user_prompt)
        elif name == "discover_canonicalize_schema":
            text = _fake_discover_canonicalize(request.user_prompt)
        elif name == "context_prefix":
            preview = " ".join(request.user_prompt.strip().split())[:120]
            text = f"Contextual summary for section: {preview}"
        elif name == "conversation_rewrite":
            text = _fake_conversation_rewrite(request.user_prompt)
        elif name == "conversation_summarize":
            text = _fake_conversation_summarize(request.user_prompt)
        elif name == "synthesize_grounded":
            text = _fake_synthesize_grounded(request.user_prompt)
        elif name == "eval_judge":
            text = _fake_eval_judge(request.user_prompt)
        else:
            text = json.dumps({"output": request.user_prompt.strip()[:200]})

        tokens_out = max(1, (len(text) + 3) // 4)
        cost_usd: Decimal = calculate_cost_usd(request.tier, estimated_in, tokens_out)
        return CompletionResponse(
            text=text,
            model=model_name,
            tier=request.tier,
            prompt_name=request.prompt_template.name,
            prompt_version=request.prompt_template.version,
            tokens_in=estimated_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
            latency_ms=1,
        )


def get_llm_gateway(settings: Settings | None = None) -> LLMGateway:
    active_settings = settings or get_settings()
    if active_settings.llm_provider == "gemini":
        from citegraph.gateway.gemini import GeminiGateway

        return GeminiGateway(settings=active_settings)
    return FakeGeminiGateway(settings=active_settings)
