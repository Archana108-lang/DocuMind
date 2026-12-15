import math, re
from collections import Counter
import numpy as np

STOP = set("a an the and or to of in on for from by is are was were be been being as at it its this that these those with which who what when where why how can could would should do does did have has had please tell me about explain summarize compare give show document documents answer according information content they them their he she his her there here i you we our".split())

def tokens(text):
    return [t for t in re.findall(r"[\w]+", text.lower()) if t not in STOP and len(t)>1]

class Embedder:
    def __init__(self, settings):
        self.settings = settings
        self.model = None
    def encode(self, texts):
        if self.settings.embedding_backend == "hash":
            # Explicit lightweight smoke-test / degraded lexical mode.
            from sklearn.feature_extraction.text import HashingVectorizer
            a = HashingVectorizer(n_features=1024, alternate_sign=False, norm="l2").transform(texts).toarray()
        else:
            if self.model is None:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(self.settings.embedding_model, device="cpu", local_files_only=self.settings.offline)
            a = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return np.ascontiguousarray(a, dtype=np.float32)

class HybridIndex:
    def __init__(self, rows, settings):
        self.rows, self.settings = rows, settings
        self.counts = [Counter(tokens(r["text"])) for r in rows]
        self.lengths = np.array([sum(c.values()) for c in self.counts])
        self.avg = max(1, self.lengths.mean()) if rows else 1
        self.df = Counter(t for c in self.counts for t in c)
        self.matrix = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]) if rows else None
        self.index = None
        if rows:
            try:
                import faiss
                self.index = faiss.IndexFlatIP(self.matrix.shape[1])
                self.index.add(self.matrix)
            except ImportError:
                if settings.embedding_backend != "hash":
                    raise
    def search(self, query, vector, scope=None, k=6):
        if not self.rows:
            return []
        valid = [i for i,r in enumerate(self.rows) if scope is None or r["document_id"] in scope]
        if not valid:
            return []
        # Scope before ranking; FAISS for the global index, exact subset cosine otherwise.
        if self.index is not None and len(valid)==len(self.rows):
            scores, ids = self.index.search(vector.reshape(1,-1), len(valid))
            dense = {int(i):float(s) for i,s in zip(ids[0],scores[0]) if i>=0}
        else:
            dense = dict(zip(valid, (self.matrix[valid] @ vector).tolist()))
        q = set(tokens(query))
        lex = {}
        for i in valid:
            c = self.counts[i]
            lex[i] = sum(math.log(1+(len(self.rows)-self.df[t]+.5)/(self.df[t]+.5)) *
                         (c[t]*2.5)/(c[t]+1.5*(.25+.75*self.lengths[i]/self.avg))
                         for t in q if c[t])
        ranks = Counter()
        for ranking in (sorted(valid,key=dense.get,reverse=True)[:30],
                        [i for i in sorted(valid,key=lex.get,reverse=True)[:30] if lex[i]>0]):
            for rank,i in enumerate(ranking,1):
                ranks[i] += 1/(60+rank)
        result=[]
        for i,_ in ranks.most_common(30):
            if dense[i] >= self.settings.min_similarity or lex[i]>0:
                r = {key:v for key,v in self.rows[i].items() if key!="embedding"}
                r.update(similarity=round(dense[i],4), bm25=round(lex[i],4))
                result.append(r)
        return result[:max(k,20)]
