from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile
from typing import BinaryIO, Iterator

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.core.config import MAX_UPLOAD_BYTES
from app.core.errors import ServiceError

MAX_PAGES = 300
MAX_CHUNKS = 800


@dataclass(frozen=True)
class StagedPDF:
    id: str
    filename: str
    path: Path


@dataclass(frozen=True)
class PageChunk:
    page: int
    text: str


class DocumentProcessor:
    def __init__(self, uploads_dir: Path):
        self.uploads_dir = uploads_dir
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=1100, chunk_overlap=160)

    @contextmanager
    def stage(self, stream: BinaryIO, original_name: str) -> Iterator[StagedPDF]:
        filename = PureWindowsPath(original_name).name.strip()
        if not filename.lower().endswith(".pdf"):
            raise ServiceError("Selecciona un archivo con extensión .pdf.", 415)

        digest = sha256()
        byte_count = 0
        temporary_path = None
        try:
            with NamedTemporaryFile(dir=self.uploads_dir, prefix=".upload-", delete=False) as staging:
                temporary_path = Path(staging.name)
                while block := stream.read(256 * 1024):
                    if byte_count == 0 and not block.startswith(b"%PDF-"):
                        raise ServiceError("El archivo no tiene una cabecera PDF válida.", 415)
                    byte_count += len(block)
                    if byte_count > MAX_UPLOAD_BYTES:
                        raise ServiceError("El PDF supera el límite de 20 MiB.", 413)
                    digest.update(block)
                    staging.write(block)

            if byte_count == 0:
                raise ServiceError("El archivo está vacío.", 415)
            yield StagedPDF(digest.hexdigest(), filename, temporary_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def read_chunks(self, path: Path) -> tuple[int, list[PageChunk]]:
        chunks = []
        try:
            with path.open("rb") as stream:
                reader = PdfReader(stream)
                if reader.is_encrypted:
                    raise ServiceError("Retira la contraseña del PDF antes de subirlo.", 422)
                page_count = len(reader.pages)
                if page_count > MAX_PAGES:
                    raise ServiceError(f"El PDF supera el límite de {MAX_PAGES} páginas.", 413)
                for number, page in enumerate(reader.pages, start=1):
                    text = " ".join((page.extract_text() or "").split())
                    chunks.extend(PageChunk(number, part) for part in self.splitter.split_text(text))
                    if len(chunks) > MAX_CHUNKS:
                        raise ServiceError("El PDF contiene demasiado texto. Divídelo y vuelve a subirlo.", 413)
        except (PyPdfError, ValueError, KeyError) as exc:
            raise ServiceError("No se pudo leer el PDF. Comprueba que el archivo sea válido.", 422) from exc

        if not chunks:
            raise ServiceError("El PDF no contiene texto extraíble. Aplica OCR y vuelve a subirlo.", 422)
        return page_count, chunks
