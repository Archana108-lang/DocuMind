from dataclasses import replace
from io import BytesIO
import pymupdf
from docx import Document
from DocuMind.config import Settings
from DocuMind.engine import Engine
from DocuMind.ingest import split_text

def pdf(*texts):
    d=pymupdf.open()
    for t in texts:
        p=d.new_page()
        p.insert_text((72,72),t)
    b=d.tobytes()
    d.close()
    return b

def make_engine(tmp_path):
    return Engine(replace(Settings(),data_dir=tmp_path,embedding_backend="hash",rerank=False,ocr=False,answer_mode="extractive",min_similarity=.3))

def test_chunking():
    chunks=list(split_text("word "*600))
    assert len(chunks)>1 and max(map(len,chunks))<=1000

def test_pdf_citation_scope_context_history(tmp_path):
    e=make_engine(tmp_path)
    a=e.ingest("contract.pdf",pdf("Contract overview.","Orion contract renewal period is 90 days. Orion contract termination notice is 30 days."))
    b=e.ingest("policy.pdf",pdf("Employees receive travel reimbursement of 500 rupees."))
    assert e.ingest("copy.pdf",pdf("new content"))["chunks"]==1
    data=pdf("Duplicate detection example.")
    assert not e.ingest("first.pdf",data)["duplicate"]
    assert e.ingest("second.pdf",data)["duplicate"]
    r=e.ask("What is the Orion contract renewal period?","s",[a["id"]])
    assert r["status"]=="answered" and "90 days" in r["answer"]
    assert all(s["page"]==2 and s["document"]=="contract.pdf" for s in r["sources"])
    r=e.ask("What is its termination notice?","s",[a["id"]])
    assert r["status"]=="answered" and "30 days" in r["answer"]
    assert e.ask("What is the Orion contract renewal period?","s",[b["id"]])["status"]=="refused"
    assert e.ask("What is the capital of France?","s")["status"]=="refused"
    hist=e.store.history("s")
    assert len(hist)==4
    assert e.store.clear("s",hist[0]["id"])==1
    assert len(e.store.history("s"))==3
    assert e.delete(a["id"])==1
    assert e.ask("What is the Orion contract renewal period?","s")["status"]=="refused"
    assert e.store.clear("s")>=1

def test_docx_and_restart(tmp_path):
    e=make_engine(tmp_path)
    d=Document()
    d.add_paragraph("The annual insurance premium is 8700 rupees.")
    t=d.add_table(rows=1, cols=2)
    t.cell(0,0).text="Warranty"
    t.cell(0,1).text="18 months"
    b=BytesIO(); d.save(b)
    e.ingest("policy.docx",b.getvalue())
    e=make_engine(tmp_path)
    r=e.ask("What is the annual insurance premium?","s")
    assert r["status"]=="answered" and "8700" in r["answer"]
    assert r["sources"][0]["page"] is None
    assert r["sources"][0]["location"].startswith("Body block")

def test_large_pdf(tmp_path):
    e=make_engine(tmp_path)
    data=pdf(*[f"Archive page {i} contains routine records." for i in range(1,104)],"The unique Zephyr settlement amount is 72000 rupees.")
    a=e.ingest("archive.pdf",data)
    assert a["pages"]==104
    r=e.ask("What is the Zephyr settlement amount?","s")
    assert r["status"]=="answered" and "72000" in r["answer"]
    assert any(s["page"]==104 for s in r["sources"])

def test_cohere_modes(tmp_path,monkeypatch):
    e=make_engine(tmp_path)
    e.ingest("source.pdf",pdf("Acme retention policy lasts 14 years."))
    monkeypatch.setattr(e,"_cohere",lambda prompt:{"ids":[1]})
    r=e.ask("What is the Acme retention policy?","s",mode="strict")
    assert r["mode"]=="ollama extractive" and r["sources"]
    monkeypatch.setattr(e,"_cohere",lambda prompt:{"ids":[]})
    assert e.ask("What is the Acme retention policy?","s",mode="strict")["status"]=="refused"
    monkeypatch.setattr(e,"_cohere",lambda prompt:{"claims":[{"text":"Retention is 14 years.","ids":[1]}]})
    r=e.ask("What is the Acme retention policy?","s",mode="synthesis")
    assert r["mode"]=="ollama synthesis" and "[1]" in r["answer"]

def test_api(tmp_path,monkeypatch):
    import api
    from fastapi.testclient import TestClient
    monkeypatch.setattr(api,"engine",make_engine(tmp_path))
    c=TestClient(api.app)
    assert c.get("/health").status_code==200
    res=c.post("/documents",files=[("files",("x.pdf",pdf("The Lunar budget is 5400 dollars."),"application/pdf"))])
    ident=res.json()["results"][0]["id"]
    assert c.get("/documents").json()[0]["id"]==ident
    r=c.post("/ask",json={"question":"What is the Lunar budget?","mode":"extractive"}).json()
    assert "5400" in r["answer"]
    assert c.get("/history").json()
    assert c.delete("/history/"+r["history_id"]).json()["deleted"]==1
    assert "DocuMind_questions_total" in c.get("/metrics").text
    assert c.delete("/documents/"+ident).status_code==200

def test_scanned_pdf_ocr(tmp_path,monkeypatch):
    import os, shutil
    from PIL import Image, ImageDraw, ImageFont
    import pytest
    if not shutil.which("tesseract"):
        pytest.skip("Tesseract unavailable")
    tessdata=os.getenv("TESSDATA_PREFIX","/usr/share/tesseract-ocr/5/tessdata")
    if not os.path.isfile(os.path.join(tessdata,"eng.traineddata")):
        pytest.skip("English OCR data unavailable")
    monkeypatch.setenv("TESSDATA_PREFIX",tessdata)
    image=Image.new("RGB",(1200,300),"white")
    try:
        font=ImageFont.truetype("DejaVuSans.ttf",40)
    except OSError:
        pytest.skip("No suitable test font")
    ImageDraw.Draw(image).text((40,70),"The scanned Nimbus invoice is 1700 dollars.",font=font,fill="black")
    b=BytesIO(); image.save(b,format="PNG")
    d=pymupdf.open(); p=d.new_page(width=600,height=150); p.insert_image(p.rect,stream=b.getvalue())
    e=Engine(replace(make_engine(tmp_path).settings,ocr=True))
    e.ingest("scan.pdf",d.tobytes()); d.close()
    result=e.ask("What is the Nimbus invoice?","s")
    assert result["status"]=="answered" and "1700" in result["answer"]
