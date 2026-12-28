from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[4]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Step 1: Core API runtime
    app_env: Literal["development", "test", "staging", "production"] = "development"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    log_level: str = "INFO"

    # Step 2: PostgreSQL
    database_url: str = ""
    test_database_url: str = ""

    # Step 3: Sessions and cookies
    session_secret: str = ""
    cookie_secure: bool = False

    # Step 4: Gemini gateway
    llm_provider: Literal["fake", "gemini"] = "fake"
    gemini_api_key: str = ""
    gemini_fast_model: str = "gemini-3.5-flash-lite"
    gemini_synthesis_model: str = "gemini-3.8-flash"
    gemini_frontier_model: str = "gemini-4-neon"
    gemini_max_tokens_per_query: int = 8192
    gemini_max_usd_per_query: float = 0.05

    # Step 5: Document parser backend
    parser_provider: Literal["pymupdf", "docling"] = "pymupdf"
    docling_max_concurrency: int = 1

    # Step 6 & 9: Local ONNX embeddings and rerankers
    embedding_provider: Literal["fake", "fastembed"] = "fake"
    dense_embedding_model: str = "BAAI/bge-small-en-v1.5"
    sparse_embedding_model: str = "Qdrant/bm25"
    splade_embedding_model: str = "prithivida/Splade_PP_en_v1"
    colbert_model: str = "colbert-ir/colbertv2.0"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Step 7: Qdrant and Neo4j
    qdrant_url: str = ""
    qdrant_collection: str = "citegraph_chunks"
    neo4j_uri: str = ""
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""

    # Step 8: Redis
    redis_url: str = ""

    # Step 11: CORS allowlist
    cors_origins: str = "http://127.0.0.1:5173,http://localhost:5173"

    # Step 16: Optional OpenTelemetry OTLP HTTP exporter
    otel_exporter_otlp_endpoint: str = ""

    def active_database_url(self) -> str:
        if self.app_env == "test":
            if not self.test_database_url:
                raise ValueError("TEST_DATABASE_URL is required when APP_ENV=test")
            return self.test_database_url
        return self.require_database()

    def require_database(self) -> str:
        if not self.database_url:
            raise ValueError("DATABASE_URL is required from Step 2 onward")
        return self.database_url

    def require_session_secret(self) -> str:
        if not self.session_secret:
            raise ValueError("SESSION_SECRET is required from Step 3 onward")
        return self.session_secret

    def require_gemini(self) -> str:
        if self.llm_provider == "gemini" and not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        return self.gemini_api_key

    def require_vector_graph(self) -> tuple[str, str, str, str]:
        if not self.qdrant_url or not self.neo4j_uri or not self.neo4j_password:
            raise ValueError("QDRANT_URL, NEO4J_URI, and NEO4J_PASSWORD are required from Step 7")
        return self.qdrant_url, self.neo4j_uri, self.neo4j_user, self.neo4j_password

    def require_redis(self) -> str:
        if not self.redis_url:
            raise ValueError("REDIS_URL is required from Step 8 onward")
        return self.redis_url

    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
