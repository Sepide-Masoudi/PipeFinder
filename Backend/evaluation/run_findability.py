"""Findability eval on Gemini — enrichment on/off. Auto-detects column names.
  PGCollection=pipefinder_metadata python run_findability.py --input query --tag enrON_query
  PGCollection=pipefinder_bare     python run_findability.py --input steps --tag enrOFF_steps
"""
import os, sys, argparse, ast, pandas as pd
from tqdm import tqdm
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "..")))
from Backend import models
from Backend.RAG.retriever import _init_bm25
from langchain_classic.retrievers import EnsembleRetriever

PRODUCT_FILTER = {"filter": {"type": {"$eq": "products"}}}
GT_CANDIDATES  = ["products", "product", "names", "name", "correct_products"]
IN_CANDIDATES  = {"query": ["query", "question", "request"],
                  "steps": ["step", "sub_query", "substep", "query"]}

def parse_gt(v):
    if isinstance(v, list): return v
    s = str(v).strip()
    if s.startswith("["):
        try: return ast.literal_eval(s)
        except Exception: pass
    return [s]

def retrieve(query, k=5):
    vs = models.getVectorStore()
    r  = vs.as_retriever(search_kwargs=PRODUCT_FILTER, k=k)
    bm = _init_bm25(PRODUCT_FILTER, None)
    docs = EnsembleRetriever(k=k, retrievers=[bm, r], weights=[0.7, 0.3]).invoke(query)
    return [d.metadata.get("name", "") for d in docs]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="query", choices=["query", "steps"])
    ap.add_argument("--tag", required=True); ap.add_argument("--file", default=None)
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()

    f = a.file or f"Test Files/products_retrieval_{a.input}.csv"
    df = pd.read_csv(f)
    gt_col = next((c for c in GT_CANDIDATES if c in df.columns), None)
    in_col = next((c for c in IN_CANDIDATES[a.input] if c in df.columns), None)
    if not gt_col or not in_col:
        print("COLUMNS FOUND:", list(df.columns)); print("gt_col:", gt_col, "in_col:", in_col); return
    print(f"using input column '{in_col}', ground-truth column '{gt_col}'")

    hits, mrrs, ems, got = [], [], [], []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        gt = [str(x).lower() for x in parse_gt(row[gt_col])]
        try: names = [n.lower() for n in retrieve(str(row[in_col]), k=a.k)]
        except Exception as e: print("ERR:", str(e)[:100]); names = []
        hits.append(1.0 if any(g in names for g in gt) else 0.0)
        mrrs.append(next((1.0/i for i,n in enumerate(names,1) if n in gt), 0.0))
        ems.append(1.0 if all(g in names for g in gt) else 0.0)
        got.append(names)

    df["hit_rate"], df["mrr"], df["exact_match"], df["retrieved_names"] = hits, mrrs, ems, got
    os.makedirs("runs", exist_ok=True)
    df.to_csv(f"runs/findability_{a.tag}.csv", index=False)
    print(f"\n=== {a.tag} | store={os.environ.get('PGCollection','?')} input={a.input} k={a.k} ===")
    print(f"  n={len(df)}  HitRate={df['hit_rate'].mean():.3f}  MRR={df['mrr'].mean():.3f}  ExactMatch={df['exact_match'].mean():.3f}")

if __name__ == "__main__":
    main()
