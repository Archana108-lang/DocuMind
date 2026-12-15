# Validation performed

- Python 3.12 environment; actual FAISS installed.
- Seven pytest tests passed. Two upstream pytest/Starlette deprecation warnings did not affect results.
- Tesseract OCR test passed with an image-only PDF page.
- Streamlit AppTest exercised a real local Uvicorn API, question submission, and navigation through Documents, History, Performance and About.
- Docker Compose and monitoring YAML/JSON parsed successfully; containers were not started.
- Synthetic benchmark used the explicitly configured hashing vectorizer + FAISS + BM25, no reranker and extractive answers. Report is included.
- Ollama strict/synthesis response handling tested using mocked JSON results; live model inference, Hugging Face model download, real CrossEncoder and Windows setup were not executed here.
- Performance is not evidence of accuracy or latency on real legal corpora. No 500,000-page load test was performed.

Reproduce: `python -m pytest -q`, `python benchmark.py --backend hash --mode extractive`.
