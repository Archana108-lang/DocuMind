"""Reproducible synthetic benchmark. Real retrieval accuracy requires representative labelled data."""
import argparse, json, statistics, tempfile, time
from dataclasses import replace
from pathlib import Path
import pymupdf
from DocuMind.engine import Engine
from DocuMind.config import Settings

def run(args):
    with tempfile.TemporaryDirectory() as td:
        s=replace(Settings(),data_dir=Path(td),embedding_backend=args.backend,rerank=args.rerank,ocr=False,answer_mode=args.mode)
        e=Engine(s)
        cases=[("Orion","renewal term","90 days"),("Zephyr","settlement amount","72000 rupees"),
               ("Lunar","annual budget","5400 dollars"),("Atlas","warranty duration","18 months"),
               ("Falcon","notice period","45 days"),("Cedar","retention policy","14 years")]
        d=pymupdf.open()
        for name,topic,value in cases:
            d.new_page().insert_text((72,72),f"The {name} {topic} is {value}.")
        t=time.perf_counter()
        e.ingest("synthetic-reference.pdf",d.tobytes())
        ingestion=time.perf_counter()-t
        d.close()
        hits=correct=refused=0; times=[]; details=[]
        for page,(name,topic,value) in enumerate(cases,1):
            q=f"What is the {name} {topic}?"
            retrieved,_=e.retrieve(q)
            hit=any(r["page"]==page for r in retrieved); hits+=hit
            r=e.ask(q,"benchmark",mode=args.mode)
            answer_ok=value in r["answer"] and any(x["page"]==page for x in r["sources"])
            correct+=answer_ok
            times.append(r["latency_ms"])
            details.append({"question":q,"expected_page":page,"retrieval_hit":hit,"answer_contains_expected":answer_ok,"latency_ms":r["latency_ms"]})
        oos=["Who won the 1998 football World Cup?","What is the capital of France?","How do dolphins migrate?"]
        for q in oos:
            r=e.ask(q,"out-of-scope",mode=args.mode)
            refused+=r["status"]=="refused"; times.append(r["latency_ms"])
        return {"dataset":"6 synthetic passages, 6 in-scope and 3 out-of-scope questions",
                "backend":args.backend,"rerank":args.rerank,"mode":args.mode,"ingestion_seconds":round(ingestion,3),
                "retrieval_hit_rate_at_6":hits/len(cases),"answer_match_and_citation_rate":correct/len(cases),
                "out_of_scope_refusal_rate":refused/len(oos),"mean_latency_ms":round(statistics.mean(times),2),
                "max_latency_ms":max(times),"details":details,
                "limitations":"Tiny synthetic benchmark; not production accuracy, not proof of zero hallucinations."}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--backend",choices=["hash","sentence_transformers"],default=Settings().embedding_backend)
    p.add_argument("--mode",choices=["strict","extractive","synthesis"],default="extractive")
    p.add_argument("--rerank",action="store_true")
    p.add_argument("--output",default="benchmark_results.json")
    opts=p.parse_args()
    result=run(opts)
    # Write a report without modifying the actual document index.
    Path(opts.output).write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
