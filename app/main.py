from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.api.routes import router
from app.api.ui import router as ui_router
from app.core.config import PROJECT_ROOT, Settings
from app.core.errors import ServiceError
from app.services.rag_engine import RagEngine


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        engine = RagEngine(settings or Settings.from_env())
        application.state.rag_engine = engine
        try:
            yield
        finally:
            engine.close()

    application = FastAPI(title="Gemini PDF RAG Assistant", version=__version__, lifespan=lifespan)
    application.include_router(router)
    application.include_router(ui_router)
    application.mount("/static", StaticFiles(directory=PROJECT_ROOT / "app" / "static"), name="static")

    @application.exception_handler(ServiceError)
    async def service_error(request: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=exc.status_code)

    return application


app = create_app()
