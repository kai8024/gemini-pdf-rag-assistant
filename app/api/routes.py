from typing import Annotated

from fastapi import APIRouter, Depends, File, Request, Response, UploadFile
from fastapi.responses import FileResponse

from app.core.schemas import ChatRequest, ChatResponse, DocumentID, DocumentSummary, UploadResult
from app.services.rag_engine import RagEngine

router = APIRouter()


def get_engine(request: Request) -> RagEngine:
    return request.app.state.rag_engine


Engine = Annotated[RagEngine, Depends(get_engine)]


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/upload", status_code=201)
def upload(file: Annotated[UploadFile, File()], response: Response, engine: Engine) -> UploadResult:
    result = engine.upload(file.file, file.filename or "")
    if result.already_indexed:
        response.status_code = 200
    return result


@router.get("/documents")
def documents(engine: Engine) -> list[DocumentSummary]:
    return engine.documents()


@router.get("/documents/{document_id}/pdf", response_class=FileResponse)
def document_pdf(document_id: DocumentID, engine: Engine) -> FileResponse:
    document, path = engine.document_file(document_id)
    return FileResponse(
        path, media_type="application/pdf", filename=document.filename, content_disposition_type="inline",
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"},
    )


@router.post("/chat")
def chat(body: ChatRequest, engine: Engine) -> ChatResponse:
    return engine.answer(body)
