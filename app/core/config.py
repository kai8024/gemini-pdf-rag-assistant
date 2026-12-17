import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@dataclass(frozen=True)
class Settings:
    data_dir: Path = PROJECT_ROOT
    google_api_key: str = field(default="", repr=False)
    gemini_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "models/gemini-embedding-2"

    @classmethod
    def from_env(
        cls, env_file: Path | None = None, *, default_data_dir: Path = PROJECT_ROOT
    ) -> "Settings":
        load_dotenv(env_file or PROJECT_ROOT / ".env")
        return cls(
            data_dir=Path(os.getenv("RAG_DATA_DIR") or default_data_dir).resolve(),
            google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL") or cls.gemini_model,
            embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL") or cls.embedding_model,
        )
