#!/usr/bin/env python3
"""
apply_toggles2.py — robust line-based version (no multi-line string matching).
Run from repo root:  python apply_toggles2.py
Option A: enrichment toggles products + transformations; collection-level constant.
"""
import os, py_compile, sys

ROOT = os.getcwd()
VDB  = os.path.join(ROOT, "Backend/RAG/vector_db.py")
EVAL = os.path.join(ROOT, "Backend/evaluation/prototype_evaluation.py")

def edit_file(path, replacements, label):
    """replacements: list of (old_substr, new_substr). Simple, single-line-safe."""
    s = open(path).read()
    before = s
    for old, new in replacements:
        if new.split("\n")[0] in s and old not in s:
            # already applied (new signature present) -> skip this pair
            continue
        if old in s:
            s = s.replace(old, new, 1)
    if s != before:
        open(path, "w").write(s)
        print(f"{label}: patched")
    else:
        print(f"{label}: no change (already patched or pattern absent)")

# ---- vector_db.py: single-line signature + call-site edits (robust) ----
vdb_edits = [
    # signatures
    ("def _add_transformation(functionName: str, description: dict):",
     "def _add_transformation(functionName: str, description: dict, enriched: bool = True):"),
    ("def add_transformations(functionName: str | None):",
     "def add_transformations(functionName: str | None, enriched: bool = True):"),
    ("def _add_product(productName: str, description:dict, collection):",
     "def _add_product(productName: str, description:dict, collection, enriched: bool = True):"),
    ("def add_products(collection, productName: str | None):",
     "def add_products(collection, productName: str | None, enriched: bool = True):"),
    # transformation call sites
    ("                _add_transformation(functionName, data[functionName])",
     "                _add_transformation(functionName, data[functionName], enriched)"),
    ("        _add_transformation(k, v)",
     "        _add_transformation(k, v, enriched)"),
    # product call sites
    ("            _add_product(productName, data[productName], collection)",
     "            _add_product(productName, data[productName], collection, enriched)"),
    ("        _add_product(k, v, collection)",
     "        _add_product(k, v, collection, enriched)"),
]
edit_file(VDB, vdb_edits, "vector_db.py signatures/calls")

# ---- vector_db.py: replace the BODIES of _add_transformation and _add_product ----
s = open(VDB).read()

# _add_transformation body: swap the enriched-only text builder for a branch
old_tf_body = '''    vector_store = models.getVectorStore()
    text = f"function name:{functionName}\\n"
    for k, v in description.items():
        text += f"{k}: {v}\\n"
    doc = [Document(page_content=text, metadata={"type": "function", "id": str(uuid.uuid4()),"name":functionName})]'''
new_tf_body = '''    vector_store = models.getVectorStore()
    if enriched:
        text = f"function name:{functionName}\\n"
        for k, v in description.items():
            text += f"{k}: {v}\\n"
    else:
        text = f"function name:{functionName}\\n"
        if "base_api" in description:
            text += f"base_api: {description['base_api']}\\n"
        _params = []
        for _p in description.get("filter_dict", []):
            if isinstance(_p, dict):
                _params.extend(_p.keys())
        if _params:
            text += "parameters: " + ", ".join(_params) + "\\n"
    doc = [Document(page_content=text, metadata={"type": "function", "id": str(uuid.uuid4()),"name":functionName})]'''
if 'if enriched:' not in s.split('def _add_transformation')[1].split('def ')[0]:
    if old_tf_body in s:
        s = s.replace(old_tf_body, new_tf_body, 1)
        print("_add_transformation body: patched")
    else:
        print("WARN: _add_transformation body not matched (check manually)")
else:
    print("_add_transformation body: already patched")

# _add_product body: swap the page_content line for a branch
old_pr_body = '''    doc = Document(page_content=description["description"], metadata=meta_dict)
    vector_store.add_documents([doc])'''
new_pr_body = '''    if enriched:
        page_content = description["description"]
    else:
        _cols = []
        for _c in description.get("columns", []):
            if isinstance(_c, dict):
                _cols.extend(_c.keys())
            else:
                _cols.append(str(_c))
        page_content = productName + ": " + ", ".join(_cols)
    doc = Document(page_content=page_content, metadata=meta_dict)
    vector_store.add_documents([doc])'''
# only replace the FIRST occurrence (inside _add_product)
if 'page_content=description["description"]' in s:
    s = s.replace(old_pr_body, new_pr_body, 1)
    print("_add_product body: patched")
else:
    print("_add_product body: already patched")

open(VDB, "w").write(s)

# ---- prototype_evaluation.py ----
e = open(EVAL).read()
eb = e

e = e.replace("                  outfile: str | None = None) -> str:",
              "                  outfile: str | None = None,\n                  correction: bool = False) -> str:")

if "if correction:" not in e:
    inv = '''"evidence": row["evidence"]})["output"]'''
    # find the exact invoke line and append critic block after it
    for line in e.split("\n"):
        if 'agent.invoke(' in line and 'output' in line:
            break
    # robust: insert after the line containing both agent.invoke and ["output"]
    lines = e.split("\n")
    out = []
    inserted = False
    for i, ln in enumerate(lines):
        out.append(ln)
        if (not inserted and 'agent.invoke(' in "".join(lines[max(0,i-1):i+1])
                and '["output"]' in ln):
            indent = ln[:len(ln)-len(ln.lstrip())]
            out += [
                f"{indent}if correction:",
                f"{indent}    from Backend.Agent import critic",
                f"{indent}    _q = (f\"The query i want to solve: {{row['query']}}, \"",
                f"{indent}          f\"some additional information: {{row['evidence']}}\")",
                f"{indent}    response = critic.critique_plan(response, _q)",
            ]
            inserted = True
    e = "\n".join(out)
    print("critic call inserted:" , inserted)

if '"--correction"' not in e:
    anchor = '''help="ignore existing output and start fresh")'''
    e = e.replace(anchor, anchor + '''
    g.add_argument("--correction", action="store_true",
                   help="pass each generated plan through the iterative critic")''', 1)

e = e.replace("                      outfile=args.outfile)",
              "                      outfile=args.outfile,\n                      correction=args.correction)")

if e != eb:
    open(EVAL, "w").write(e)
    print("prototype_evaluation.py: patched")
else:
    print("prototype_evaluation.py: no change")

# ---- build_bare_store.py ----
bare = os.path.join(ROOT, "Backend/RAG/build_bare_store.py")
open(bare, "w").write('''"""Build ENRICHMENT-OFF store (bare products+transformations). Option A.
Run from Backend/RAG:  python build_bare_store.py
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
    vector_db.add_transformations(None, enriched=False); print("transformations: BARE")
    n=0
    for c in coll_files():
        vector_db.add_products(c, None, enriched=False); n+=1
    print(f"products: BARE across {n} collections")
    vs = models.getVectorStore(BARE)
    hits = vs.similarity_search("superhero", k=3, filter={"type": {"$eq": "products"}})
    print("verify bare ->", [h.page_content[:45] for h in hits])
if __name__ == "__main__":
    main()
''')
print("build_bare_store.py: written")

for f in [VDB, EVAL, bare]:
    py_compile.compile(f, doraise=True)
print("ALL COMPILE OK")
