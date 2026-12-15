from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from DocuMind.config import Settings
from DocuMind.engine import Engine

settings=Settings()
engine=Engine(settings)
QUESTIONS=Counter("DocuMind_questions_total","Questions by outcome",["status"])
LATENCY=Histogram("DocuMind_answer_seconds","Answer latency",buckets=(.1,.25,.5,1,2,5,10,30,60))
INGEST=Counter("DocuMind_ingestions_total","Document ingestion outcomes",["status"])
DOCUMENTS=Gauge("DocuMind_documents","Stored documents")
CHUNKS=Gauge("DocuMind_chunks","Stored chunks")
app=FastAPI(title="DocuMind AI",version="1.0.0",description="Local single-user document intelligence API.")

class Question(BaseModel):
    question: str=Field(min_length=2,max_length=3000)
    session: str=Field(default="default",min_length=1,max_length=100)
    document_ids: list[str]|None=None
    mode: str|None=None

@app.get("/health")
def health():
    return {"status":"ok","embedding":settings.embedding_backend,"offline":settings.offline,
            "cohere_model":settings.cohere_model,"answer_mode":settings.answer_mode}

@app.get("/documents")
def documents():
    import json
    return [{**d,"warnings":json.loads(d["warnings"])} for d in engine.store.docs()]

@app.post("/documents")
def upload(files:list[UploadFile]=File(...)):
    results=[]
    for f in files:
        try:
            data=f.file.read(settings.max_upload_mb*1024**2+1)
            result=engine.ingest(f.filename or "upload",data)
            result["status"]="ok"
            INGEST.labels("ok").inc()
        except Exception as exc:
            result={"name":f.filename,"status":"error","error":str(exc)}
            INGEST.labels("error").inc()
        finally:
            f.file.close()
        results.append(result)
    return {"results":results}

@app.delete("/documents/{ident}")
def delete_doc(ident:str):
    if not engine.delete(ident):
        raise HTTPException(404,"Document not found")
    return {"deleted":True}

@app.post("/ask")
def ask(q:Question):
    if not q.question.strip():
        raise HTTPException(422,"Question cannot be blank")
    try:
        with LATENCY.time():
            result=engine.ask(q.question,q.session,q.document_ids,q.mode)
        QUESTIONS.labels(result["status"]).inc()
        return result
    except Exception as exc:
        QUESTIONS.labels("error").inc()
        raise HTTPException(400,str(exc)) from exc

@app.get("/history")
def history(session:str="default",limit:int=Query(100,ge=1,le=1000)):
    return engine.store.history(session,limit)

@app.delete("/history")
def clear_history(session:str="default"):
    return {"deleted":engine.store.clear(session)}

@app.delete("/history/{ident}")
def clear_turn(ident:str,session:str="default"):
    return {"deleted":engine.store.clear(session,ident)}

@app.get("/metrics")
def metrics():
    docs=engine.store.docs()
    DOCUMENTS.set(len(docs))
    CHUNKS.set(sum(d["chunks"] for d in docs))
    return Response(generate_latest(),media_type=CONTENT_TYPE_LATEST)
