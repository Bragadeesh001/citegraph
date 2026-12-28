from fastapi import FastAPI

from citegraph import __version__
from citegraph.config import get_settings


def create_app() -> FastAPI:
    app = FastAPI(title="CiteGraph API", version=__version__)

    @app.get("/health")
    async def health() -> dict[str, str]:
        settings = get_settings()
        return {
            "status": "ok",
            "service": "citegraph",
            "version": __version__,
            "env": settings.app_env,
        }

    return app


app = create_app()
