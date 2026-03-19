from __future__ import annotations

from fastapi import FastAPI

from api.routes import router as api_router




def create_app() -> FastAPI:
    app = FastAPI(title="Realtime Sentiment API", version="0.1.0")
    app.include_router(api_router)
    return app


app = create_app()

