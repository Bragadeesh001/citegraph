import pytest
from httpx import ASGITransport, AsyncClient

from citegraph.cli import main
from citegraph.config import get_settings
from citegraph.main import create_app


async def test_health_endpoint_returns_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "test")
    get_settings.cache_clear()
    try:
        app = create_app()
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/health")
        assert response.status_code == 200
        assert response.json() == {
            "status": "ok",
            "service": "citegraph",
            "version": "0.1.0",
            "env": "test",
        }
    finally:
        get_settings.cache_clear()


def test_progressive_config_allows_empty_gemini_key_in_step_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()
    try:
        settings = get_settings()
        assert settings.require_gemini() == ""

        monkeypatch.setenv("LLM_PROVIDER", "gemini")
        get_settings.cache_clear()
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            get_settings().require_gemini()
    finally:
        get_settings.cache_clear()


def test_cli_version_and_unknown_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as ok_exit:
        main(["--version"])
    assert ok_exit.value.code == 0
    assert capsys.readouterr().out.strip() == "citegraph 0.1.0"

    with pytest.raises(SystemExit) as err_exit:
        main(["--unknown-flag"])
    assert err_exit.value.code == 2
