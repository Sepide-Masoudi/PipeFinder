"""Build ENRICHMENT-OFF store (bare products+transformations). Option A."""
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
