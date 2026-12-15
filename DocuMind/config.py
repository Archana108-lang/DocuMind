from dotenv import load_dotenv

load_dotenv()
import os
from pathlib import Path
from dataclasses import dataclass

@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(os.getenv("DocuMind_DATA", "data"))
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    embedding_backend: str = os.getenv("EMBEDDING_BACKEND", "sentence_transformers")
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    rerank: bool = os.getenv("RERANK", "true").lower() == "true"
    offline: bool = os.getenv("OFFLINE_MODE", "false").lower() == "true"
    cohere_api_key: str = os.getenv("COHERE_API_KEY", "")
    cohere_model: str = os.getenv("COHERE_MODEL", "command-r-08-2024")
    answer_mode: str = os.getenv("ANSWER_MODE", "synthesis")
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "200"))
    min_similarity: float = float(os.getenv("MIN_SIMILARITY", "0.42"))
    ocr: bool = os.getenv("OCR_ENABLED", "true").lower() == "true"
    ocr_language: str = os.getenv("OCR_LANGUAGE", "eng")
    cohere_timeout: float = 60