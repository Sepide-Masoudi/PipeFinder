#!/usr/bin/env python3
"""
apply_toggles.py  — applies the two matrix axes to your repo, Option A.

Run from repo root:  python apply_toggles.py

Option A: enrichment toggles PRODUCTS + TRANSFORMATIONS. Collection-level stays
enriched and constant (avoids the shared-store clobbering issue).

Makes three edits, each guarded so re-running is safe:
  1. Backend/RAG/vector_db.py      -> _add_transformation + _add_product get `enriched`
  2. Backend/RAG/vector_db.py      -> add_transformations/add_products thread `enriched`
  3. Backend/evaluation/prototype_evaluation.py -> --correction flag + critic call

Also writes Backend/RAG/build_bare_store.py.

Verifies everything compiles at the end. NO network calls, NO cost.
"""
import os, re, py_compile, sys

ROOT = os.getcwd()
VDB = os.path.join(ROOT, "Backend/RAG/vector_db.py")
EVAL = os.path.join(ROOT, "Backend/evaluation/prototype_evaluation.py")

def must(cond, msg):
    if not cond:
        print(f"ERROR: {msg}"); sys.exit(1)

# ---------- 1. vector_db.py: _add_transformation ----------
s = open(VDB).read()
orig = s

old_tf = '''def _add_transformation(functionName: str, description: dict):
    vector_store = models.getVectorStore()
    text = f"function name:{functionName}\\n"
    for k, v in description.items():
        text += f"{k}: {v}\\n"
    doc = [Document(page_content=text, metadata={"type": "function", "id": str(uuid.uuid4()),"name":functionName})]
    vector_store.add_documents(doc)'''
new_tf = '''def _add_transformation(functionName: str, description: dict, enriched: bool = True):
    vector_store = models.getVectorStore()
    if enriched:
        text = f"function name:{functionName}\\n"
        for k, v in description.items():
            text += f"{k}: {v}\\n"
    else:
        text = f"function name:{functionName}\\n"
        if "base_api" in description:
            text += f"base_api: {description['base_api']}\\n"
        params = []
        for p in description.get("filter_dict", []):
            if isinstance(p, dict):
                params.extend(p.keys())
        if params:
            text += "parameters: " + ", ".join(params) + "\\n"
    doc = [Document(page_content=text, metadata={"type": "function", "id": str(uuid.uuid4()),"name":functionName})]
    vector_store.add_documents(doc)'''
if "def _add_transformation(functionName: str, description: dict, enriched" not in s:
    must(old_tf in s, "_add_transformation not found verbatim in vector_db.py")
    s = s.replace(old_tf, new_tf)

# ---------- _add_product ----------
old_pr = '''def _add_product(productName: str, description:dict, collection):
    vector_store = models.getVectorStore()
    meta_dict = {"name": productName,
                "type": "products",
                 "collection":collection,
                 "id": str(uuid.uuid4())}
    doc = Document(page_content=description["description"], metadata=meta_dict)
    vector_store.add_documents([doc])'''
new_pr = '''def _add_product(productName: str, description:dict, collection, enriched: bool = True):
    vector_store = models.getVectorStore()
    meta_dict = {"name": productName,
                "type": "products",
                 "collection":collection,
                 "id": str(uuid.uuid4())}
    if enriched:
        page_content = description["description"]
    else:
        cols = []
        for c in description.get("columns", []):
            if isinstance(c, dict):
                cols.extend(c.keys())
            else:
                cols.append(str(c))
        page_content = productName + ": " + ", ".join(cols)
    doc = Document(page_content=page_content, metadata=meta_dict)
    vector_store.add_documents([doc])'''
if "def _add_product(productName: str, description:dict, collection, enriched" not in s:
    must(old_pr in s, "_add_product not found verbatim in vector_db.py")
    s = s.replace(old_pr, new_pr)

# ---------- add_transformations wrapper ----------
s = s.replace("def add_transformations(functionName: str | None):",
              "def add_transformations(functionName: str | None, enriched: bool = True):")
s = s.replace("                _add_transformation(functionName, data[functionName])",
              "                _add_transformation(functionName, data[functionName], enriched)")
s = s.replace("    for k, v in data.items():\n        _add_transformation(k, v)",
              "    for k, v in data.items():\n        _add_transformation(k, v, enriched)")

# ---------- add_products wrapper ----------
s = s.replace("def add_products(collection, productName: str | None):",
              "def add_products(collection, productName: str | None, enriched: bool = True):")
s = s.replace("            _add_product(productName, data[productName], collection)",
              "            _add_product(productName, data[productName], collection, enriched)")
s = s.replace("    for k, v in data.items():\n        _add_product(k, v, collection)",
              "    for k, v in data.items():\n        _add_product(k, v, collection, enriched)")

if s != orig:
    open(VDB, "w").write(s)
    print("vector_db.py: patched (transformation + product enrichment toggles)")
else:
    print("vector_db.py: already patched")

# ---------- 3. prototype_evaluation.py: --correction ----------
e = open(EVAL).read()
eorig = e

# signature
e = e.replace("                  resume: bool = True,\n                  outfile: str | None = None) -> str:",
              "                  resume: bool = True,\n                  outfile: str | None = None,\n                  correction: bool = False) -> str:")

# insert critic call right after the agent.invoke line
invoke_line = '''            response = agent.invoke({"query": row["query"],
                                     "evidence": row["evidence"]})["output"]'''
invoke_with_critic = '''            response = agent.invoke({"query": row["query"],
                                     "evidence": row["evidence"]})["output"]
            if correction:
                from Backend.Agent import critic
                _q = (f"The query i want to solve: {row['query']}, "
                      f"some additional information: {row['evidence']}")
                response = critic.critique_plan(response, _q)'''
if "if correction:" not in e:
    must(invoke_line in e, "agent.invoke block not found verbatim in prototype_evaluation.py")
    e = e.replace(invoke_line, invoke_with_critic)

# CLI flag
if '"--correction"' not in e:
    anchor = '''    g.add_argument("--no-resume", action="store_true",
                   help="ignore existing output and start fresh")'''
    must(anchor in e, "--no-resume flag not found (needed as anchor)")
    e = e.replace(anchor, anchor + '''
    g.add_argument("--correction", action="store_true",
                   help="pass each generated plan through the iterative critic")''')

# thread into call
e = e.replace('''                      resume=not args.no_resume,
                      outfile=args.outfile)''',
              '''                      resume=not args.no_resume,
                      outfile=args.outfile,
                      correction=args.correction)''')

if e != eorig:
    open(EVAL, "w").write(e)
    print("prototype_evaluation.py: patched (--correction flag + critic call)")
else:
    print("prototype_evaluation.py: already patched")

# ---------- build_bare_store.py ----------
bare_path = os.path.join(ROOT, "Backend/RAG/build_bare_store.py")
open(bare_path, "w").write('''"""Build the ENRICHMENT-OFF store (bare products+transformations).
Collection-level is left enriched & constant (Option A).
Run from Backend/RAG:  python build_bare_store.py     (~$0.01 embeddings)
"""
import os, sys
from dotenv import load_dotenv
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

BARE = os.environ.get("BARE_COLLECTION", "pipefinder_bare")
os.environ["PGCollection"] = BARE
from Backend import models
from Backend.RAG import vector_db

def coll_files():
    skip = {"catalog.yml", "transformation_catalog.yml"}
    return sorted(f[:-4] for f in os.listdir("../data/Catalogs")
                  if f.endswith(".yml") and f not in skip)

def main():
    try:
        models.getVectorStore(BARE).delete_collection(); print(f"wiped {BARE}")
    except Exception as ex:
        print(f"(no existing {BARE}: {ex})")
    vector_db.add_transformations(None, enriched=False)
    print("transformations: BARE")
    n = 0
    for c in coll_files():
        vector_db.add_products(c, None, enriched=False); n += 1
    print(f"products: BARE across {n} collections")
    # NOTE (Option A): collection-level store left enriched & constant on purpose.
    vs = models.getVectorStore(BARE)
    hits = vs.similarity_search("superhero", k=3, filter={"type": {"$eq": "products"}})
    print("verify bare ->", [h.page_content[:45] for h in hits])

if __name__ == "__main__":
    main()
''')
print("build_bare_store.py: written")

# ---------- compile check ----------
for f in [VDB, EVAL, bare_path]:
    py_compile.compile(f, doraise=True)
print("ALL COMPILE OK")
