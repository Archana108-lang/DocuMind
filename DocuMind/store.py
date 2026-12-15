import sqlite3, json, uuid
from contextlib import contextmanager
from datetime import datetime, timezone

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

class Store:
    def __init__(self, root):
        root.mkdir(parents=True, exist_ok=True)
        self.path = root/"DocuMind.sqlite3"
        with self.connect() as c:
            c.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY, name TEXT, digest TEXT UNIQUE, pages INTEGER, bytes INTEGER, created TEXT, warnings TEXT, raw BLOB);
            CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, document_id TEXT REFERENCES documents(id) ON DELETE CASCADE, location TEXT, page INTEGER, text TEXT, embedding BLOB, model TEXT);
            CREATE INDEX IF NOT EXISTS chunk_doc ON chunks(document_id);
            CREATE TABLE IF NOT EXISTS history(id TEXT PRIMARY KEY, session TEXT, question TEXT, response TEXT, created TEXT);
            CREATE INDEX IF NOT EXISTS history_session ON history(session,created);
            """)
    @contextmanager
    def connect(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        try:
            with c:
                yield c
        finally:
            c.close()
    def docs(self):
        with self.connect() as c:
            return [dict(r) for r in c.execute("""SELECT d.id,d.name,d.pages,d.bytes,d.created,d.warnings,
                (SELECT count(*) FROM chunks WHERE document_id=d.id) AS chunks FROM documents d ORDER BY created DESC""")]
    def rows(self, model):
        with self.connect() as c:
            if c.execute("SELECT 1 FROM chunks WHERE model!=? LIMIT 1",(model,)).fetchone():
                raise ValueError("Embedding configuration changed. Use a new DocuMind_DATA directory or delete and re-upload documents.")
            return [dict(r) for r in c.execute("SELECT c.*,d.name FROM chunks c JOIN documents d ON d.id=c.document_id ORDER BY c.id")]
    def add(self, doc, chunks):
        with self.connect() as c:
            c.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?)",doc)
            c.executemany("INSERT INTO chunks(document_id,location,page,text,embedding,model) VALUES (?,?,?,?,?,?)",chunks)
    def duplicate(self,digest):
        with self.connect() as c:
            r=c.execute("SELECT id FROM documents WHERE digest=?",(digest,)).fetchone()
            return r[0] if r else None
    def delete_doc(self, doc_id):
        with self.connect() as c:
            n=c.execute("DELETE FROM documents WHERE id=?",(doc_id,)).rowcount
            # Remove turns containing evidence from this document.
            for r in c.execute("SELECT id,response FROM history").fetchall():
                if any(x["document_id"]==doc_id for x in json.loads(r["response"]).get("sources",[])):
                    c.execute("DELETE FROM history WHERE id=?",(r["id"],))
            return n
    def log(self,session,question,response):
        ident=uuid.uuid4().hex
        with self.connect() as c:
            c.execute("INSERT INTO history VALUES(?,?,?,?,?)",(ident,session,question,json.dumps(response),now()))
        return ident
    def history(self, session, limit=100):
        with self.connect() as c:
            rows=c.execute("SELECT * FROM history WHERE session=? ORDER BY rowid DESC LIMIT ?",(session,limit))
            return [{**dict(r),"response":json.loads(r["response"])} for r in rows]
    def clear(self, session, ident=None):
        with self.connect() as c:
            if ident:
                return c.execute("DELETE FROM history WHERE session=? AND id=?",(session,ident)).rowcount
            return c.execute("DELETE FROM history WHERE session=?",(session,)).rowcount
