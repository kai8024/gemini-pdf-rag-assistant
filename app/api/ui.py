from typing import Annotated

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError

from app.api.routes import Engine
from app.core.config import PROJECT_ROOT
from app.core.errors import ServiceError
from app.core.schemas import ChatRequest

router = APIRouter(include_in_schema=False, default_response_class=HTMLResponse)
templates = Jinja2Templates(directory=PROJECT_ROOT / "app" / "templates")


@router.get("/")
def index(request: Request, engine: Engine) -> HTMLResponse:
    return templates.TemplateResponse(request, "index.html", {"documents": engine.documents()})


@router.get("/ui/documents")
def documents_fragment(request: Request, engine: Engine) -> HTMLResponse:
    return templates.TemplateResponse(
        request, "partials/documents.html", {"documents": engine.documents()}
    )


@router.post("/ui/upload")
def upload_fragment(
    request: Request, engine: Engine, file: Annotated[UploadFile, File()]
) -> HTMLResponse:
    try:
        result = engine.upload(file.file, file.filename or "")
    except ServiceError as exc:
        return templates.TemplateResponse(request, "partials/upload.html", {"error": str(exc)})
    return templates.TemplateResponse(
        request, "partials/upload.html", {"result": result},
        headers={"HX-Trigger-After-Swap": "documentsChanged"},
    )


@router.post("/ui/chat")
def chat_fragment(
    request: Request,
    engine: Engine,
    question: Annotated[str, Form()],
    document_id: Annotated[str, Form()] = "",
) -> HTMLResponse:
    context: dict[str, object] = {"question": question.strip()[:2000]}
    try:
        payload = ChatRequest(question=question, document_id=document_id or None)
        context["result"] = engine.answer(payload)
    except ValidationError:
        context["error"] = "Escribe una pregunta de 1 a 2000 caracteres y selecciona un PDF válido."
    except ServiceError as exc:
        context["error"] = str(exc)
    return templates.TemplateResponse(request, "partials/chat.html", context)
