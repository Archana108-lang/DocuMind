import os, uuid
import httpx
import streamlit as st

st.set_page_config(page_title="DocuMind AI",page_icon="📚",layout="wide")
API=os.getenv("DocuMind_API","http://127.0.0.1:8000").rstrip("/")
st.markdown("""<style>
.block-container{max-width:1250px;padding-top:2.2rem}
[data-testid="stMetric"]{background:white;border:1px solid #d9e4dc;border-radius:12px;padding:16px}
[data-testid="stSidebar"]{border-right:1px solid #d9e4dc}
.hero{padding:24px 28px;background:#193e38;border-radius:16px;color:#fff;margin-bottom:22px}
.hero h1{font-size:2.1rem;letter-spacing:-1px;margin:0;padding:0;color:#fff}
.hero p{color:#d4e6db;margin:8px 0 0}
</style>""",unsafe_allow_html=True)

def request(method,path,**kwargs):
    try:
        with httpx.Client(timeout=300,trust_env=False) as client:
            r=client.request(method,API+path,**kwargs)
            r.raise_for_status()
            return r.json()
    except Exception as exc:
        st.error(f"API request failed: {exc}")
        return None

if "session" not in st.session_state:
    st.session_state.session="default"
with st.sidebar:
    st.title("DocuMind AI")
    st.caption("Local document workspace")
    page=st.radio("Workspace",["Assistant","Documents","History","Performance","About"],label_visibility="collapsed")
    st.divider()
    session=st.text_input("Conversation ID",key="session",max_chars=100)
    if not session.strip():
        st.warning("Enter a conversation ID.")
        st.stop()
    st.caption("Use a different ID for a separate conversation.")
    mode=st.selectbox("Answer mode",["strict","extractive","synthesis"],format_func=lambda x:{"strict":"Cohere • exact evidence","extractive":"Evidence only • no LLM","synthesis":"Cohere • cited synthesis"}[x])
    if mode=="synthesis":
        st.warning("Verify generated claims against citations.")
    health=request("GET","/health")
    if not health:
        st.stop()
    st.success("Local API connected")
    st.caption(f'Embeddings: {health["embedding"]} · Cohere: {health["cohere_model"]}')

docs=request("GET","/documents") or []
history=request("GET","/history",params={"session":session}) or []
st.markdown('<div class="hero"><h1>DocuMind AI</h1><p>Enterprise document intelligence · Retrieve, explore and verify your knowledge.</p></div>',unsafe_allow_html=True)
a,b,c,d=st.columns(4)
a.metric("Documents",len(docs))
b.metric("Indexed passages",sum(x["chunks"] for x in docs))
c.metric("Conversation turns",len(history))
d.metric("Last answer",f'{history[0]["response"]["latency_ms"]/1000:.2f} s' if history else "—")

def render_response(res):
    st.markdown(res["answer"])
    st.caption(f'{res["mode"]} · {res["retrieval"]} · {res["latency_ms"]/1000:.2f} seconds')
    if res.get("warning"):
        st.warning(res["warning"])
    for source in res["sources"]:
        with st.expander(f'[{source["id"]}] {source["document"]} — {source["location"]}'):
            st.write(source["quote"])
            st.caption(f'Cosine similarity: {source["similarity"]:.3f} (not confidence)')

if page=="Assistant":
    st.subheader("Ask your documents")
    if not docs:
        st.info("Add PDF or Word files in Documents before asking a question.")
    scope=st.multiselect("Search scope",options=[x["id"] for x in docs],format_func=lambda ident:next(x["name"] for x in docs if x["id"]==ident),placeholder="All uploaded documents")
    for h in reversed(history):
        with st.chat_message("user"):
            st.write(h["question"])
        with st.chat_message("assistant"):
            render_response(h["response"])
    if query:=st.chat_input("Ask a question about your documents",disabled=not docs):
        with st.chat_message("user"):
            st.write(query)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving and verifying evidence…"):
                res=request("POST","/ask",json={"question":query,"session":session,"document_ids":scope or None,"mode":mode})
            if res:
                render_response(res)
elif page=="Documents":
    st.subheader("Document library")
    uploads=st.file_uploader("Upload PDF or Word documents",type=["pdf","docx"],accept_multiple_files=True)
    if "upload_results" in st.session_state:
        for item in st.session_state.pop("upload_results"):
            if item["status"]=="error":
                st.error(f'{item["name"]}: {item["error"]}')
            else:
                st.success(f'{item["name"]}: '+("Already indexed" if item["duplicate"] else f'{item["chunks"]} passages indexed'))
                for warning in item.get("warnings",[]):
                    st.warning(warning)
    if st.button("Index documents",type="primary",disabled=not uploads):
        with st.spinner("Extracting text and building the index…"):
            res=request("POST","/documents",files=[("files",(f.name,f.getvalue(),f.type)) for f in uploads])
        if res:
            st.session_state.upload_results=res["results"]
            st.rerun()
    if not docs:
        st.info("No documents indexed yet.")
    for x in docs:
        with st.container(border=True):
            col,action=st.columns([4,1])
            col.write(x["name"])
            col.caption(f'{x["chunks"]} passages · {x["pages"] if x["pages"] is not None else "Word"} {"pages" if x["pages"] is not None else "document"} · {x["bytes"]/1024:.1f} KB')
            with action:
                if st.checkbox("Confirm",key="confirm"+x["id"]) and st.button("Delete",key="delete"+x["id"]):
                    if request("DELETE","/documents/"+x["id"]):
                        st.rerun()
            for warning in x["warnings"]:
                st.caption(warning)
elif page=="History":
    st.subheader("Conversation history")
    if st.checkbox("Confirm deletion of this conversation history") and st.button("Delete all history",type="primary"):
        if request("DELETE","/history",params={"session":session}):
            st.rerun()
    filter_text=st.text_input("Search questions")
    for h in history:
        if filter_text.lower() not in h["question"].lower():
            continue
        with st.container(border=True):
            st.write(h["question"])
            st.caption(h["created"])
            render_response(h["response"])
            if st.button("Delete turn",key=h["id"]):
                if request("DELETE","/history/"+h["id"],params={"session":session}):
                    st.rerun()
elif page=="Performance":
    st.subheader("Retrieval performance")
    st.caption("Observed conversation latency, not externally validated accuracy.")
    if history:
        import pandas as pd
        df=pd.DataFrame([{"Turn":i+1,"Latency (s)":h["response"]["latency_ms"]/1000,"Outcome":h["response"]["status"]} for i,h in enumerate(reversed(history))])
        st.line_chart(df,x="Turn",y="Latency (s)")
        st.dataframe(df,width="stretch",hide_index=True)
    else:
        st.info("Ask questions to collect latency measurements.")
    st.markdown("**Benchmark:** run `python benchmark.py` from the terminal. Grafana and Prometheus are optional Docker services.")
else:
    st.subheader("About DocuMind")
    st.write("PDF and DOCX ingestion → 1,000-character overlapping chunks → local embeddings → FAISS and BM25 → optional cross-encoder reranking → cited evidence or Cohere synthesis.")
    st.write("PDFs use exact page numbers. DOCX documents use body block locations because rendered pages depend on Word layout. Convert DOCX to PDF when page citations are required.")
    st.write("This is a single-user local research prototype. Evidence may be incomplete; verify legal or other consequential answers against the original documents.")
