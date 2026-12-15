"""One-time online model installation; run from the project root."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from DocuMind.config import Settings
from sentence_transformers import SentenceTransformer, CrossEncoder
s=Settings()
SentenceTransformer(s.embedding_model,device="cpu")
if s.rerank:
    CrossEncoder(s.reranker_model,device="cpu")
print("Models cached. Enable OFFLINE_MODE=true after setup.")
