import py_compile
p = "Backend/RAG/vector_db.py"
s = open(p).read()

# --- _add_transformation: signature + branched body ---
s = s.replace(
"def _add_transformation(functionName: str, description: dict):",
"def _add_transformation(functionName: str, description: dict, enriched: bool = True):")

old_tf = '''    vector_store = models.getVectorStore()
    text = f"function name:{functionName}\\n"
    for k, v in description.items():
        text += f"{k}: {v}\\n"
    doc = [Document(page_content=text, metadata={"type": "function", "id": str(uuid.uuid4()),"name":functionName})]'''
new_tf = '''    vector_store = models.getVectorStore()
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
if "if enriched:" not in s.split("def _add_transformation")[1].split("\ndef ")[0]:
    s = s.replace(old_tf, new_tf, 1)

# --- add_transformations: signature + call sites ---
s = s.replace("def add_transformations(functionName: str | None):",
              "def add_transformations(functionName: str | None, enriched: bool = True):")
s = s.replace("                _add_transformation(functionName, data[functionName])",
              "                _add_transformation(functionName, data[functionName], enriched)")
s = s.replace("        _add_transformation(k, v)",
              "        _add_transformation(k, v, enriched)")

# --- _add_product: signature + branched body ---
s = s.replace("def _add_product(productName: str, description:dict, collection):",
              "def _add_product(productName: str, description:dict, collection, enriched: bool = True):")
old_pr = '''    doc = Document(page_content=description["description"], metadata=meta_dict)
    vector_store.add_documents([doc])'''
new_pr = '''    if enriched:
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
if 'page_content=description["description"]' in s:
    s = s.replace(old_pr, new_pr, 1)

# --- add_products: signature + call sites ---
s = s.replace("def add_products(collection, productName: str | None):",
              "def add_products(collection, productName: str | None, enriched: bool = True):")
s = s.replace("            _add_product(productName, data[productName], collection)",
              "            _add_product(productName, data[productName], collection, enriched)")
s = s.replace("        _add_product(k, v, collection)",
              "        _add_product(k, v, collection, enriched)")

open(p, "w").write(s)
py_compile.compile(p, doraise=True)
print("vector_db.py patched + compiles")
print("  _add_transformation enriched param:", "def _add_transformation(functionName: str, description: dict, enriched" in s)
print("  _add_product enriched param       :", "collection, enriched: bool = True)" in s)
print("  transformation branch             :", s.split('def _add_transformation')[1].split('\\ndef ')[0].count('if enriched:')==1)
print("  product branch                    :", 'page_content = productName + ": "' in s)
