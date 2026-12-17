import json
from io import BytesIO
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai.errors import ClientError
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.core.config import Settings
from app.main import create_app
from app.services.rag_engine import GeminiEmbeddings, GroundedAnswer, UNVERIFIED_EVIDENCE


def make_pdf(*page_texts: str | None, encrypted: bool = False) -> bytes:
    writer = PdfWriter()
    key = NameObject
    for text in page_texts:
        page = writer.add_blank_page(width=230, height=300)
        if text is None:
            continue
        font = DictionaryObject({
            key("/Type"): key("/Font"),
            key("/Subtype"): key("/Type1"),
            key("/BaseFont"): key("/Helvetica"),
        })
        page[key("/Resources")] = DictionaryObject({
            key("/Font"): DictionaryObject({key("/F1"): font}),
        })
        contents = DecodedStreamObject()
        contents.set_data(f"BT /F1 12 Tf 20 250 Td ({text}) Tj ET".encode("ascii"))
        page.replace_contents(contents)
    if encrypted:
        writer.encrypt("prueba")
    stream = BytesIO()
    writer.write(stream)
    return stream.getvalue()


def upload(client: TestClient, data: bytes, name: str = "proyecto.pdf"):
    return client.post("/upload", files={"file": (name, data, "application/pdf")})


@pytest.fixture
def rag(tmp_path):
    settings = Settings(data_dir=tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        engine = app.state.rag_engine
        engine.embeddings = Mock()
        engine.embeddings.embed_documents.side_effect = lambda inputs: [[1.0, 0.0] for _ in inputs]
        engine.embeddings.embed_query.return_value = [1.0, 0.0]
        engine.chat_model = Mock()
        yield client, engine


def test_upload_is_idempotent_and_links_to_the_original_pdf(rag):
    client, engine = rag
    pdf = make_pdf(None, "The project starts in May.")
    first = upload(client, pdf)
    assert first.status_code == 201
    assert first.json()["already_indexed"] is False
    document = first.json()["document"]
    assert document["filename"] == "proyecto.pdf"
    assert document["page_count"] == 2
    assert document["chunk_count"] == 1

    duplicate = upload(client, pdf, "copia.pdf")
    assert duplicate.status_code == 200
    assert duplicate.json() == {"document": document, "already_indexed": True}
    assert client.get("/documents").json() == [document]
    engine.embeddings.embed_documents.assert_called_once()

    download = client.get(f"/documents/{document['id']}/pdf")
    assert download.content == pdf
    assert download.headers["content-type"] == "application/pdf"
    assert download.headers["content-disposition"].startswith("inline;")


def test_index_survives_application_restart(tmp_path):
    settings = Settings(data_dir=tmp_path)
    original = create_app(settings)
    with TestClient(original) as client:
        original.state.rag_engine.embeddings = Mock()
        original.state.rag_engine.embeddings.embed_documents.return_value = [[1.0, 0.0]]
        response = upload(client, make_pdf("A persistent document."))
        assert response.status_code == 201
        document = response.json()["document"]
    with TestClient(create_app(settings)) as client:
        assert client.get("/documents").json() == [document]


def test_scoped_chat_uses_real_page_numbers_after_blank_pages(rag):
    client, engine = rag
    response = upload(client, make_pdf(None, "The project starts in May."))
    document_id = response.json()["document"]["id"]
    assert upload(client, make_pdf("A different project starts in July."), "otro.pdf").status_code == 201

    def respond(messages):
        context = json.loads(messages[1].content)
        assert context["fragmentos"] == [
            {"id": 1, "archivo": "proyecto.pdf", "pagina": 2, "text": "The project starts in May."}
        ]
        return GroundedAnswer(statements=[{
            "text": "El proyecto empieza en mayo.",
            "evidence": [{"source_id": 1, "quote": "starts in May"}],
        }])

    engine.chat_model.invoke.side_effect = respond
    result = client.post("/chat", json={"question": "¿Cuándo empieza?", "document_id": document_id})
    assert result.status_code == 200
    assert result.json() == {
        "answer": "El proyecto empieza en mayo. [1]",
        "citations": [{"number": 1, "document_id": document_id, "filename": "proyecto.pdf", "page": 2}],
    }
    fragment = client.post("/ui/chat", data={"question": "¿Cuándo empieza?", "document_id": document_id})
    assert f'href="/documents/{document_id}/pdf#page=2"' in fragment.text


@pytest.mark.parametrize(("source_id", "quote"), [(999, "starts in May"), (1, "starts in June")])
def test_unverified_citations_trigger_abstention(rag, source_id, quote):
    client, engine = rag
    assert upload(client, make_pdf("The project starts in May.")).status_code == 201
    engine.chat_model.invoke.return_value = GroundedAnswer(statements=[{
        "text": "El proyecto empieza en junio.",
        "evidence": [{"source_id": source_id, "quote": quote}],
    }])
    result = client.post("/chat", json={"question": "¿Cuándo empieza?"})
    assert result.json() == {"answer": UNVERIFIED_EVIDENCE, "citations": []}
    assert engine.chat_model.invoke.call_count == 2


def test_summary_reads_the_whole_scoped_document_when_it_fits(rag):
    client, engine = rag
    pdf = make_pdf(*(f"Section {number} describes the ticket system." for number in range(1, 13)))
    document_id = upload(client, pdf).json()["document"]["id"]
    assert upload(client, make_pdf("Unrelated project"), "otro.pdf").status_code == 201

    def respond(messages):
        context = json.loads(messages[1].content)["fragmentos"]
        assert [fragment["pagina"] for fragment in context] == list(range(1, 13))
        assert all(fragment["archivo"] == "proyecto.pdf" for fragment in context)
        return GroundedAnswer(statements=[{
            "text": "El documento describe un sistema de entradas.",
            "evidence": [{"source_id": 12, "quote": "Section 12 describes the ticket system."}],
        }])

    engine.chat_model.invoke.side_effect = respond
    result = client.post("/chat", json={"question": "podrias darme un resumen?", "document_id": document_id})
    assert result.status_code == 200
    assert result.json()["citations"][0]["page"] == 12
    engine.embeddings.embed_query.assert_not_called()


def test_valid_statements_survive_other_invalid_citations(rag):
    client, engine = rag
    assert upload(client, make_pdf("The project starts in May.")).status_code == 201
    engine.chat_model.invoke.return_value = GroundedAnswer(statements=[
        {"text": "El proyecto comienza en mayo.", "evidence": [{"source_id": 1, "quote": "starts in May"}]},
        {"text": "El proyecto termina en julio.", "evidence": [{"source_id": 1, "quote": "ends in July"}]},
    ])
    result = client.post("/chat", json={"question": "¿Qué fechas indica?"}).json()
    assert result["answer"] == "El proyecto comienza en mayo. [1]"
    assert len(result["citations"]) == 1
    engine.chat_model.invoke.assert_called_once()


def test_retries_a_response_with_unverifiable_quotes(rag):
    client, engine = rag
    assert upload(client, make_pdf("The project starts in May.")).status_code == 201
    engine.chat_model.invoke.side_effect = [
        GroundedAnswer(statements=[{
            "text": "El proyecto comienza en mayo.",
            "evidence": [{"source_id": 1, "quote": "comienza en mayo"}],
        }]),
        GroundedAnswer(statements=[{
            "text": "El proyecto comienza en mayo.",
            "evidence": [{"source_id": 1, "quote": "starts in May"}],
        }]),
    ]
    result = client.post("/chat", json={"question": "¿Cuándo empieza?"}).json()
    assert result["answer"] == "El proyecto comienza en mayo. [1]"
    assert len(result["citations"]) == 1


@pytest.mark.parametrize(
    ("contents", "status"),
    [
        (b"not a PDF", 415),
        (b"%PDF-1.7\nmalformed", 422),
        (make_pdf(None), 422),
        (make_pdf("Encrypted text.", encrypted=True), 422),
    ],
)
def test_invalid_pdfs_leave_no_local_data(rag, contents, status):
    client, engine = rag
    assert upload(client, contents).status_code == status
    assert client.get("/documents").json() == []
    assert list(engine.processor.uploads_dir.iterdir()) == []
    engine.embeddings.embed_documents.assert_not_called()


def test_over_limit_pdf_is_rejected_before_embedding(rag, monkeypatch):
    client, engine = rag
    monkeypatch.setattr("app.services.document_processor.MAX_UPLOAD_BYTES", 8)
    assert upload(client, make_pdf("Over the configured byte limit.")).status_code == 413
    assert list(engine.processor.uploads_dir.iterdir()) == []
    engine.embeddings.embed_documents.assert_not_called()


def test_quota_error_keeps_upload_retryable(rag):
    client, engine = rag
    pdf = make_pdf("Try again later.")
    engine.embeddings.embed_documents.side_effect = ClientError(
        429, {"error": {"code": 429, "message": "quota exhausted"}}
    )
    assert upload(client, pdf).status_code == 429
    assert client.get("/documents").json() == []
    assert list(engine.processor.uploads_dir.iterdir()) == []
    engine.embeddings.embed_documents.side_effect = None
    engine.embeddings.embed_documents.return_value = [[1.0, 0.0]]
    assert upload(client, pdf).status_code == 201


def test_empty_library_and_invalid_question_skip_gemini(rag):
    client, engine = rag
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/").status_code == 200
    assert client.post("/chat", json={"question": "  "}).status_code == 422
    assert client.post("/chat", json={"question": "¿Qué dice?"}).json()["citations"] == []
    engine.embeddings.embed_query.assert_not_called()
    engine.chat_model.invoke.assert_not_called()


def test_embedding_2_requests_use_separate_inputs_without_task_type():
    payloads = []

    def fake_google(request):
        payload = json.loads(request.content)
        payloads.append(payload)
        return httpx.Response(200, json={"embeddings": [
            {"values": [1.0, 0.0]} for _ in payload["requests"]
        ]})

    embeddings = GeminiEmbeddings(
        model="models/gemini-embedding-2",
        api_key="fake-key",
        vertexai=False,
        output_dimensionality=768,
        client_args={"transport": httpx.MockTransport(fake_google)},
    )
    assert len(embeddings.embed_documents(["Primer fragmento", "Segundo fragmento"])) == 2
    assert embeddings.embed_query("¿Cuál es el primero?") == [1.0, 0.0]
    for payload in payloads:
        assert all("taskType" not in request for request in payload["requests"])
        assert all(request["outputDimensionality"] == 768 for request in payload["requests"])
