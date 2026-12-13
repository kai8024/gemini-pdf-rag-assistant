from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

DocumentID = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class DocumentSummary(BaseModel):
    id: DocumentID
    filename: str
    page_count: int
    chunk_count: int


class UploadResult(BaseModel):
    document: DocumentSummary
    already_indexed: bool


class ChatRequest(BaseModel):
    question: Question
    document_id: DocumentID | None = None


class Citation(BaseModel):
    number: int
    document_id: DocumentID
    filename: str
    page: int


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
