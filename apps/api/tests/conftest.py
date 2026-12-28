import asyncio
import os
import sys
from pathlib import Path


def _load_env_defaults(env_path: Path) -> None:
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def pytest_configure() -> None:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    os.environ.setdefault("APP_ENV", "test")
    os.environ.setdefault("LLM_PROVIDER", "fake")
    os.environ.setdefault("EMBEDDING_PROVIDER", "fake")
    os.environ.setdefault("PARSER_PROVIDER", "pymupdf")
    repo_root = Path(__file__).resolve().parents[3]
    _load_env_defaults(repo_root / ".env")
    _load_env_defaults(repo_root / ".env.example")
