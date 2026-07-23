"""
rebuild_vector_store.py  (NEW FILE)

Location: Backend/RAG/rebuild_vector_store.py
Run from: Backend/RAG      (paths in vector_db.py are relative to Backend/)

One-shot re-embedding of ALL metadata into the local PostgreSQL + pgvector
store using the CURRENT embedding model (Vertex text-embedding-004, 768-dim).

This is required after switching embedding providers: vectors produced by a
different embedder are mathematically incompatible with the old ones, so the
store must be built fresh.

What it indexes (mirroring vector_db.py's own conventions):
  * transformations -> default collection (PGCollection)   from transformation_catalog.yml
  * data products   -> default collection (PGCollection)   from <collection>.yml
  * collections     -> "collection_level" collection       from catalog.yml

Usage (from Backend/RAG):
    python rebuild_vector_store.py --wipe        # clear both collections first
    python rebuild_vector_store.py               # add without wiping
    python rebuild_vector_store.py --verify      # only count what is stored

Note: --wipe deletes the existing collections, which is what you want when
re-embedding with a new model.
"""

import argparse
import os
import sys

import yaml
from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from Backend import models            # noqa: E402
from Backend.RAG import vector_db     # noqa: E402

CATALOG_DIR = os.path.join("..", "data", "Catalogs")


def wipe():
    """Drop both collections so they can be rebuilt with the new embedder."""
    for coll in (os.environ["PGCollection"], "collection_level"):
        try:
            models.getVectorStore(coll).delete_collection()
            print(f"  wiped collection: {coll}")
        except Exception as e:  # noqa: BLE001
            print(f"  could not wipe {coll} (may not exist yet): {e}")


def list_collection_files():
    """Every <collection>.yml except the two catalog files."""
    skip = {"catalog.yml", "transformation_catalog.yml"}
    return sorted(f[:-4] for f in os.listdir(CATALOG_DIR)
                  if f.endswith(".yml") and f not in skip)


def rebuild():
    print("\n[1/3] transformations ...")
    vector_db.add_transformations(None)
    with open(os.path.join(CATALOG_DIR, "transformation_catalog.yml")) as fh:
        n_tf = len(yaml.safe_load(fh))
    print(f"  indexed {n_tf} transformation services")

    print("\n[2/3] data products ...")
    total = 0
    for coll in list_collection_files():
        with open(os.path.join(CATALOG_DIR, f"{coll}.yml")) as fh:
            n = len(yaml.safe_load(fh))
        vector_db.add_products(coll, None)
        total += n
        print(f"  {coll}: {n} products")
    print(f"  indexed {total} products across {len(list_collection_files())} collections")

    print("\n[3/3] collections (collection_level store) ...")
    vector_db.add_collections(None)
    with open(os.path.join(CATALOG_DIR, "catalog.yml")) as fh:
        n_c = len(yaml.safe_load(fh))
    print(f"  indexed {n_c} collections")


def verify():
    """Smoke-test retrieval from both stores."""
    print("\nverifying ...")
    vs = models.getVectorStore()
    hits = vs.similarity_search("superhero attributes", k=3)
    print(f"  default collection returned {len(hits)} hits")
    for h in hits:
        print(f"    - {h.metadata.get('type','?')}: {h.metadata.get('name','?')}")

    vs_c = models.getVectorStore("collection_level")
    hits_c = vs_c.similarity_search("superheroes", k=2)
    print(f"  collection_level returned {len(hits_c)} hits")
    for h in hits_c:
        print(f"    - {h.metadata.get('name','?')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wipe", action="store_true",
                    help="delete existing collections before rebuilding")
    ap.add_argument("--verify", action="store_true",
                    help="only run retrieval verification")
    args = ap.parse_args()

    if not os.path.isdir(CATALOG_DIR):
        sys.exit(f"ERROR: {CATALOG_DIR} not found - run this from Backend/RAG")

    if args.verify:
        verify()
    else:
        if args.wipe:
            print("wiping existing collections ...")
            wipe()
        rebuild()
        verify()
        print("\nDONE - vector store rebuilt with the current embedding model.")
