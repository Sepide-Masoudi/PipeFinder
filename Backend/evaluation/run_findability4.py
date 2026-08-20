"""Findability eval on Gemini — 3 retrievers x 3 inputs x 2 stores x 2 asset types.
retrievers: vector (dense only) | hybrid (BM25+vector) | hierarchical (collection-level routing)
  PGCollection=pipefinder_metadata python run_findability4.py --retriever hierarchical --input query --tag hierON_query
"""
import os, sys, argparse, ast, re, pandas as pd
from tqdm import tqdm
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "..")))
from Backend import models
from Backend.RAG.retriever import _init_bm25
from Backend.RAG.evaluation_retriever import multilevelRetriever
from langchain_classic.retrievers import EnsembleRetriever

FILTERS = {"products": {"filter": {"type": {"$eq": "products"}}},
           "transformations": {"filter": {"type": {"$eq": "function"}}}}
GT_COLS = {"products": ["products", "product", "names", "name"],
           "transformations": ["transformations", "function", "functions"]}
IN_COLS = {"query": ["query", "question"], "steps": ["step", "sub_query"], "both": ["query"]}

def parse_gt(v):
    if isinstance(v, list): return v
    s = str(v).strip()
    if s.startswith("["):
        try: return ast.literal_eval(s)
        except Exception: pass
    return [s]

def doc_name(d):
    n = d.metadata.get("name", "")
    if n: return str(n)
    m = re.search(r"function name:\s*([A-Za-z_]+)", d.page_content)
    return m.group(1) if m else ""

def retrieve(query, mode, retriever, k=5):
    if retriever == "hierarchical":
        r = multilevelRetriever(query)
        return [str(n).lower() for n in r.get("names", [])][:k]
    filt = FILTERS[mode]
    vs = models.getVectorStore()
    dense = vs.as_retriever(search_kwargs=filt, k=k)
    if retriever == "vector":
        docs = dense.invoke(query)[:k]
    else:
        bm = _init_bm25(filt, None)
        docs = EnsembleRetriever(k=k, retrievers=[bm, dense], weights=[0.7, 0.3]).invoke(query)
    return [doc_name(d).lower() for d in docs]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", default="hybrid", choices=["vector", "hybrid", "hierarchical"])
    ap.add_argument("--mode", default="products", choices=["products", "transformations"])
    ap.add_argument("--input", default="query", choices=["query", "steps", "both"])
    ap.add_argument("--tag", required=True); ap.add_argument("--file", default=None)
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()

    stem = "products" if a.mode == "products" else "transformation"
    suffix = "query" if a.input in ("query", "both") else "steps"
    f = a.file or f"Test Files/{stem}_retrieval_{suffix}.csv"
    df = pd.read_csv(f)
    gt_col = next((c for c in GT_COLS[a.mode] if c in df.columns), None)
    in_col = next((c for c in IN_COLS[a.input] if c in df.columns), None)
    if not gt_col or not in_col:
        print("COLUMNS:", list(df.columns), "| gt:", gt_col, "| in:", in_col); return
    has_step = "step" in df.columns

    hits, mrrs, ems, got = [], [], [], []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        gt = [str(x).lower() for x in parse_gt(row[gt_col])]
        q = str(row[in_col])
        if a.input == "both" and has_step:
            q = f"{q} specifically the step: {row['step']}"
        try: names = retrieve(q, a.mode, a.retriever, k=a.k)
        except Exception as e: print("ERR:", str(e)[:90]); names = []
        hits.append(1.0 if any(g in names for g in gt) else 0.0)
        mrrs.append(next((1.0/i for i, n in enumerate(names, 1) if n in gt), 0.0))
        ems.append(1.0 if all(g in names for g in gt) else 0.0)
        got.append(names)

    df["hit_rate"], df["mrr"], df["exact_match"], df["retrieved_names"] = hits, mrrs, ems, got
    os.makedirs("runs", exist_ok=True)
    df.to_csv(f"runs/findability_{a.tag}.csv", index=False)
    print(f"\n=== {a.tag} | retriever={a.retriever} store={os.environ.get('PGCollection','?')} mode={a.mode} input={a.input} ===")
    print(f"  n={len(df)}  HitRate={df['hit_rate'].mean():.3f}  MRR={df['mrr'].mean():.3f}  ExactMatch={df['exact_match'].mean():.3f}")

if __name__ == "__main__":
    main()
