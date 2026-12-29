import asyncio
import random
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from citegraph.config import Settings, get_settings
from citegraph.gateway.types import (
    CompletionRequest,
    CompletionResponse,
    GatewayUpstreamError,
    ModelTier,
    calculate_cost_usd,
    enforce_budget,
    resolve_model_for_tier,
)

TRANSIENT_STATUS_CODES = frozenset({429, 503})
DEFAULT_TIMEOUT_SECONDS = 20.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_BASE_DELAY = 0.5


class GeminiGateway:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY,
    ) -> None:
        self._settings = settings or get_settings()
        self._client = client
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay

    def model_for_tier(self, tier: ModelTier) -> str:
        return resolve_model_for_tier(tier, self._settings)

    def _get_client(self) -> Any:
        if self._client is None:
            api_key = self._settings.require_gemini()
            self._client = genai.Client(api_key=api_key)
        return self._client

    def _build_contents(self, request: CompletionRequest) -> Any:
        if request.image_bytes is None:
            return request.user_prompt
        image_part = genai_types.Part.from_bytes(
            data=request.image_bytes,
            mime_type=request.image_mime_type or "image/png",
        )
        return [image_part, request.user_prompt]

    def _build_config(self, request: CompletionRequest) -> genai_types.GenerateContentConfig:
        if request.response_json:
            return genai_types.GenerateContentConfig(
                system_instruction=request.prompt_template.system_prompt,
                temperature=request.temperature,
                max_output_tokens=request.max_output_tokens,
                response_mime_type="application/json",
            )
        return genai_types.GenerateContentConfig(
            system_instruction=request.prompt_template.system_prompt,
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
        )

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        estimated_in, _ = enforce_budget(request, self._settings)
        model_name = self.model_for_tier(request.tier)
        client = self._get_client()
        contents = self._build_contents(request)
        config = self._build_config(request)

        start = time.perf_counter()
        last_error: Exception | None = None

        for attempt in range(self._max_retries + 1):
            try:
                raw_response = await asyncio.wait_for(
                    asyncio.to_thread(
                        client.models.generate_content,
                        model=model_name,
                        contents=contents,
                        config=config,
                    ),
                    timeout=self._timeout_seconds,
                )
                latency_ms = int((time.perf_counter() - start) * 1000)
                text = str(getattr(raw_response, "text", "") or "")
                usage = getattr(raw_response, "usage_metadata", None)
                tokens_in = int(getattr(usage, "prompt_token_count", 0) or estimated_in)
                tokens_out = int(
                    getattr(usage, "candidates_token_count", 0) or max(1, (len(text) + 3) // 4)
                )
                cost_usd = calculate_cost_usd(request.tier, tokens_in, tokens_out)
                return CompletionResponse(
                    text=text,
                    model=model_name,
                    tier=request.tier,
                    prompt_name=request.prompt_template.name,
                    prompt_version=request.prompt_template.version,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    cost_usd=cost_usd,
                    latency_ms=latency_ms,
                )
            except genai_errors.APIError as exc:
                status_code = getattr(exc, "code", None)
                last_error = exc
                if status_code not in TRANSIENT_STATUS_CODES or attempt >= self._max_retries:
                    raise GatewayUpstreamError(
                        f"Gemini API request failed (status={status_code}): {exc}",
                        status_code=status_code if isinstance(status_code, int) else None,
                    ) from exc
            except (TimeoutError, OSError) as exc:
                last_error = exc
                if attempt >= self._max_retries:
                    raise GatewayUpstreamError(
                        f"Gemini API request timed out or failed transiently: {exc}",
                        status_code=503,
                    ) from exc

            delay = self._retry_base_delay * (3**attempt) + random.uniform(0.0, 0.1)
            await asyncio.sleep(delay)

        raise GatewayUpstreamError(f"Gemini API request failed: {last_error}", status_code=503)
