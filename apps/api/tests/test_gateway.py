import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from citegraph.config import Settings, get_settings
from citegraph.gateway.fake import FakeGeminiGateway, get_llm_gateway
from citegraph.gateway.gemini import GeminiGateway
from citegraph.gateway.types import (
    PROMPT_CLASSIFY_ROUTE,
    PROMPT_CONTEXT_PREFIX,
    PROMPT_CONVERSATION_REWRITE,
    PROMPT_CONVERSATION_SUMMARIZE,
    PROMPT_DECOMPOSE_QUERY,
    PROMPT_EVAL_JUDGE,
    PROMPT_EXTRACT_ENTITIES,
    PROMPT_HYDE_DRAFT,
    PROMPT_REWRITE_QUERY,
    PROMPT_SYNTHESIZE_GROUNDED,
    PROMPT_VISUAL_PAGE_EXTRACT,
    BudgetExceededError,
    CompletionRequest,
    ModelTier,
)

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "citegraph"


@dataclass
class _StubUsage:
    prompt_token_count: int
    candidates_token_count: int


@dataclass
class _StubResponse:
    text: str
    usage_metadata: _StubUsage


class _RecordingModels:
    def __init__(self, *, fail_once: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self._fail_once = fail_once

    def generate_content(self, *, model: str, contents: Any, config: Any) -> _StubResponse:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._fail_once and len(self.calls) == 1:
            raise TimeoutError("transient timeout")
        return _StubResponse(
            text='{"ok": true}',
            usage_metadata=_StubUsage(prompt_token_count=42, candidates_token_count=12),
        )


class _StubClient:
    def __init__(self, *, fail_once: bool = False) -> None:
        self.models = _RecordingModels(fail_once=fail_once)


async def test_tier_routing_multimodal_part_and_transient_retry() -> None:
    settings = Settings(llm_provider="gemini", gemini_api_key="test-key")
    client = _StubClient()
    gateway = GeminiGateway(settings=settings, client=client, retry_base_delay=0.001)

    expected_models = {
        ModelTier.FAST: "gemini-3.5-flash-lite",
        ModelTier.SYNTHESIS: "gemini-3.8-flash",
        ModelTier.FRONTIER: "gemini-4-neon",
    }

    for tier, expected_model in expected_models.items():
        resp = await gateway.complete(
            CompletionRequest(
                tier=tier,
                prompt_template=PROMPT_REWRITE_QUERY,
                user_prompt="What is the room rent limit?",
                response_json=True,
            )
        )
        assert resp.model == expected_model
        assert resp.tier is tier
        assert resp.tokens_in == 42
        assert resp.tokens_out == 12
        assert resp.cost_usd > 0

    assert [c["model"] for c in client.models.calls] == [
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-4-neon",
    ]

    png_bytes = b"\x89PNG\r\n\x1a\nfake-chart-bytes"
    vision_resp = await gateway.complete(
        CompletionRequest(
            tier=ModelTier.FAST,
            prompt_template=PROMPT_VISUAL_PAGE_EXTRACT,
            user_prompt="Extract KPI chart and flowchart",
            image_bytes=png_bytes,
            image_mime_type="image/png",
        )
    )
    assert vision_resp.model == "gemini-3.5-flash-lite"
    last_contents = client.models.calls[-1]["contents"]
    assert isinstance(last_contents, list)
    assert len(last_contents) == 2
    assert last_contents[0].inline_data.data == png_bytes
    assert last_contents[0].inline_data.mime_type == "image/png"
    assert last_contents[1] == "Extract KPI chart and flowchart"

    retry_client = _StubClient(fail_once=True)
    retry_gateway = GeminiGateway(settings=settings, client=retry_client, retry_base_delay=0.001)
    retry_resp = await retry_gateway.complete(
        CompletionRequest(
            tier=ModelTier.FAST,
            prompt_template=PROMPT_REWRITE_QUERY,
            user_prompt="Retry test",
        )
    )
    assert retry_resp.text == '{"ok": true}'
    assert len(retry_client.models.calls) == 2


async def test_budget_caps_raise_before_issuing_any_model_call() -> None:
    token_settings = Settings(
        llm_provider="gemini",
        gemini_api_key="test-key",
        gemini_max_tokens_per_query=200,
        gemini_max_usd_per_query=0.50,
    )
    token_client = _StubClient()
    token_gateway = GeminiGateway(settings=token_settings, client=token_client)

    with pytest.raises(BudgetExceededError, match="GEMINI_MAX_TOKENS_PER_QUERY"):
        await token_gateway.complete(
            CompletionRequest(
                tier=ModelTier.FAST,
                prompt_template=PROMPT_REWRITE_QUERY,
                user_prompt="Short question",
                max_output_tokens=250,
            )
        )
    assert len(token_client.models.calls) == 0

    cost_settings = Settings(
        llm_provider="gemini",
        gemini_api_key="test-key",
        gemini_max_tokens_per_query=8192,
        gemini_max_usd_per_query=0.0005,
    )
    cost_client = _StubClient()
    cost_gateway = GeminiGateway(settings=cost_settings, client=cost_client)

    with pytest.raises(BudgetExceededError, match="GEMINI_MAX_USD_PER_QUERY"):
        await cost_gateway.complete(
            CompletionRequest(
                tier=ModelTier.FRONTIER,
                prompt_template=PROMPT_SYNTHESIZE_GROUNDED,
                user_prompt="Synthesize multi-clause policy coverage",
                max_output_tokens=1024,
            )
        )
    assert len(cost_client.models.calls) == 0


async def test_fake_gateway_returns_deterministic_schema_valid_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    get_settings.cache_clear()
    try:
        gateway = get_llm_gateway()
        assert isinstance(gateway, FakeGeminiGateway)

        route_resp = await gateway.complete(
            CompletionRequest(
                tier=ModelTier.FAST,
                prompt_template=PROMPT_CLASSIFY_ROUTE,
                user_prompt="Compare 2024 policy v1 and 2026 addendum for cataract waiting period",
                response_json=True,
            )
        )
        route_data = json.loads(route_resp.text)
        assert route_data["strategy"] in {
            "direct",
            "hybrid",
            "rewrite",
            "decompose",
            "hyde",
            "graph_rag",
        }
        assert route_data["include_historical"] is True
        assert route_data["target_year"] == 2024
        assert route_data["target_version"] == "v1"

        rewrite_data = json.loads(
            (
                await gateway.complete(
                    CompletionRequest(
                        tier=ModelTier.FAST,
                        prompt_template=PROMPT_REWRITE_QUERY,
                        user_prompt="room rent cap",
                        response_json=True,
                    )
                )
            ).text
        )
        assert rewrite_data["rewritten_query"] == "room rent cap"

        decompose_data = json.loads(
            (
                await gateway.complete(
                    CompletionRequest(
                        tier=ModelTier.FAST,
                        prompt_template=PROMPT_DECOMPOSE_QUERY,
                        user_prompt="What is the room rent limit and what is the ICU cap?",
                        response_json=True,
                    )
                )
            ).text
        )
        assert len(decompose_data["sub_queries"]) >= 2

        hyde_data = json.loads(
            (
                await gateway.complete(
                    CompletionRequest(
                        tier=ModelTier.FAST,
                        prompt_template=PROMPT_HYDE_DRAFT,
                        user_prompt="Explain proportionate deduction",
                        response_json=True,
                    )
                )
            ).text
        )
        assert len(hyde_data["hypothetical_passage"]) > 20

        entity_data = json.loads(
            (
                await gateway.complete(
                    CompletionRequest(
                        tier=ModelTier.FAST,
                        prompt_template=PROMPT_EXTRACT_ENTITIES,
                        user_prompt=(
                            "Clause 4.2 in Star Health Policy defines Cataract Waiting Period."
                        ),
                        response_json=True,
                    )
                )
            ).text
        )
        assert len(entity_data["entities"]) >= 1
        assert isinstance(entity_data["relations"], list)

        prefix_resp = await gateway.complete(
            CompletionRequest(
                tier=ModelTier.FAST,
                prompt_template=PROMPT_CONTEXT_PREFIX,
                user_prompt="Section 4 Sub-Limits: Room rent capped at 1%.",
            )
        )
        assert len(prefix_resp.text) > 10

        visual_resp = await gateway.complete(
            CompletionRequest(
                tier=ModelTier.FAST,
                prompt_template=PROMPT_VISUAL_PAGE_EXTRACT,
                user_prompt="Page 3 PowerBI claims KPI chart",
                image_bytes=b"\x89PNG\r\n\x1a\nchart-pixels",
                image_mime_type="image/png",
            )
        )
        assert "| Metric | Value | Trend |" in visual_resp.text
        assert "->" in visual_resp.text

        conv_rewrite = json.loads(
            (
                await gateway.complete(
                    CompletionRequest(
                        tier=ModelTier.FAST,
                        prompt_template=PROMPT_CONVERSATION_REWRITE,
                        user_prompt=(
                            "User: What is the waiting period for cataract surgery?\n"
                            "Follow-up: Does it apply to pre-existing conditions too?"
                        ),
                        response_json=True,
                    )
                )
            ).text
        )
        assert "cataract surgery" in conv_rewrite["standalone_question"]

        conv_summary = json.loads(
            (
                await gateway.complete(
                    CompletionRequest(
                        tier=ModelTier.FAST,
                        prompt_template=PROMPT_CONVERSATION_SUMMARIZE,
                        user_prompt="Turn 1: Room rent cap 1%. Turn 2: ICU cap 2%.",
                        response_json=True,
                    )
                )
            ).text
        )
        assert 0 < len(conv_summary["rolling_summary"]) <= 1200

        synth_resp = await gateway.complete(
            CompletionRequest(
                tier=ModelTier.SYNTHESIS,
                prompt_template=PROMPT_SYNTHESIZE_GROUNDED,
                user_prompt=(
                    "Question: What is the room rent cap?\n"
                    '<evidence chunk_id="11111111-1111-1111-1111-111111111111" '
                    'doc_id="22222222-2222-2222-2222-222222222222" effective_date="2026-01-01">'
                    "Room rent is capped at 1% of sum insured per day."
                    "</evidence>"
                ),
                response_json=True,
            )
        )
        synth_data = json.loads(synth_resp.text)
        assert synth_data["status"] == "answered"
        assert synth_data["claims"][0]["chunk_id"] == "11111111-1111-1111-1111-111111111111"
        assert "1% of sum insured" in synth_data["claims"][0]["quoted_text"]

        abstain_data = json.loads(
            (
                await gateway.complete(
                    CompletionRequest(
                        tier=ModelTier.SYNTHESIS,
                        prompt_template=PROMPT_SYNTHESIZE_GROUNDED,
                        user_prompt="Question: What is the Mars colony refund policy?",
                        response_json=True,
                    )
                )
            ).text
        )
        assert abstain_data["status"] == "abstained"

        judge_data = json.loads(
            (
                await gateway.complete(
                    CompletionRequest(
                        tier=ModelTier.SYNTHESIS,
                        prompt_template=PROMPT_EVAL_JUDGE,
                        user_prompt="Evaluate grounded answer against evidence.",
                        response_json=True,
                    )
                )
            ).text
        )
        assert 0.0 <= judge_data["faithfulness"] <= 1.0
        assert 0.0 <= judge_data["context_precision"] <= 1.0
    finally:
        get_settings.cache_clear()


def test_ast_import_boundary_for_google_genai_and_zero_langchain() -> None:
    genai_importers: list[str] = []
    langchain_importers: list[str] = []

    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        rel_path = py_file.relative_to(SRC_ROOT).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name == "google.genai" or name.startswith("google.genai."):
                        genai_importers.append(rel_path)
                    if name == "langchain" or name.startswith(("langchain.", "langchain_")):
                        langchain_importers.append(rel_path)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                imported_names = [alias.name for alias in node.names]
                if (
                    module == "google.genai"
                    or module.startswith("google.genai.")
                    or (module == "google" and "genai" in imported_names)
                ):
                    genai_importers.append(rel_path)
                if module == "langchain" or module.startswith(("langchain.", "langchain_")):
                    langchain_importers.append(rel_path)

    assert sorted(set(genai_importers)) == ["gateway/gemini.py"]
    assert langchain_importers == []
