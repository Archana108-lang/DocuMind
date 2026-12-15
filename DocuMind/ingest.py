"""Page-aware ingestion. DOCX does not encode stable rendered page numbers."""
import io, re, zipfile
from pathlib import Path
import pymupdf
from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from docx.table import Table

def split_text(text, size=1000, overlap=200):
    text = re.sub(r"\s+", " ", text).strip()
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + size//2, end)
            if boundary > start:
                end = boundary
        yield text[start:end].strip()
        if end == len(text):
            break
        start = max(start+1, end-overlap)

def extract(name, data, settings):
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        warnings, pages = [], []
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                raise ValueError("Password-protected PDF is not supported.")
            for i, page in enumerate(doc, 1):
                content = page.get_text("text", sort=True).strip()
                if len(content) < 30 and settings.ocr:
                    try:
                        tp = page.get_textpage_ocr(language=settings.ocr_language, dpi=180, full=True)
                        content = page.get_text("text", textpage=tp, sort=True).strip() or content
                    except Exception:
                        warnings.append(f"Page {i}: OCR unavailable or failed; install Tesseract and set TESSDATA_PREFIX.")
                if not content:
                    warnings.append(f"Page {i}: no readable text.")
                if content:
                    pages.append((f"Page {i}", i, content))
            return pages, len(doc), warnings
    if suffix == ".docx":
        # Guard against highly expanded office archives.
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if sum(x.file_size for x in z.infolist()) > 500 * 1024**2:
                raise ValueError("Expanded DOCX exceeds 500 MB.")
        doc = Document(io.BytesIO(data))
        sections = []
        for i, item in enumerate(doc.element.body.iterchildren(), 1):
            if item.tag == qn("w:p"):
                content = Paragraph(item, doc).text
            elif item.tag == qn("w:tbl"):
                content = "\n".join(" | ".join(c.text for c in row.cells) for row in Table(item, doc).rows)
            else:
                continue
            if content.strip():
                sections.append((f"Body block {i}", None, content))
        return sections, None, ["DOCX citations use body block locations; export to PDF for exact page numbers."]
    raise ValueError("Only .pdf and .docx files are supported.")
