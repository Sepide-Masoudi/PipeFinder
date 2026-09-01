"""
build_discovery_99.py
Location: Backend/evaluation/build_discovery_99.py
Run from: Backend/evaluation

Builds a data-product discovery ground-truth file over the SAME 99 requests used
for the composition experiments, so that reuse discovery and reuse coverage are
measured on one request population.

The products a request requires are the tables its gold SQL reads. These are
extracted from the BIRD gold SQL with sqlglot, the same parser used by
analyze_expressibility.py, and are matched to the data products exposed by the
mesh (one product per table).

Usage:
    python build_discovery_99.py \
        --questions ~/Desktop/minidev/MINIDEV/mini_dev_sqlite.json \
        --matrix    "Test Files/matrix_n100.csv" \
        --out       "Test Files/products_retrieval_99.csv"
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd
import sqlglot
from sqlglot import exp


def gold_sql_by_id(questions_path: str) -> dict[int, dict]:
    with open(questions_path, encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for row in data:
        qid = row.get("question_id")
        out[qid] = {
            "sql": row.get("SQL") or row.get("sql") or row.get("query"),
            "db_id": row.get("db_id"),
            "question": row.get("question", ""),
        }
    return out


def tables_of(sql: str) -> list[str]:
    """Base tables the query reads, excluding CTE/derived-table aliases."""
    tree = sqlglot.parse_one(sql, read="sqlite")

    # names bound by WITH clauses are not published data products
    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}

    names = []
    for t in tree.find_all(exp.Table):
        n = t.name
        if not n or n.lower() in cte_names:
            continue
        if n not in names:
            names.append(n)
    return names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True,
                    help="BIRD Mini-Dev json holding the gold SQL")
    ap.add_argument("--matrix", default=os.path.join("Test Files", "matrix_n100.csv"),
                    help="the composition request sample")
    ap.add_argument("--out", default=os.path.join("Test Files",
                                                  "products_retrieval_99.csv"))
    args = ap.parse_args()

    gold = gold_sql_by_id(args.questions)
    matrix = pd.read_csv(args.matrix)

    rows, missing, unparsed = [], [], []
    for _, r in matrix.iterrows():
        qid = int(r["question_id"])
        g = gold.get(qid)
        if g is None or not g["sql"]:
            missing.append(qid)
            continue
        try:
            products = tables_of(g["sql"])
        except Exception as e:  # noqa: BLE001 — recorded, never silently dropped
            unparsed.append((qid, f"{type(e).__name__}: {e}"[:80]))
            continue
        if not products:
            unparsed.append((qid, "no base tables found"))
            continue
        rows.append({
            "question_id": qid,
            "query": r["query"],
            "products": str(products),          # e.g. "['races', 'results']"
            "collection": g["db_id"],
            "expressible": r["expressible"],
            "n_tables": r["n_tables"],
        })

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)

    print(f"wrote {args.out}")
    print(f"  requests in matrix : {len(matrix)}")
    print(f"  requests written   : {len(out)}")
    if missing:
        print(f"  no gold SQL        : {missing}")
    if unparsed:
        print(f"  unparsed           : {unparsed}")

    # sanity: product counts should agree with the n_tables recorded earlier
    out["n_products"] = out["products"].apply(lambda s: len(eval(s)))
    agree = (out["n_products"] == out["n_tables"]).mean()
    print(f"  agreement with recorded n_tables: {agree:.3f}")
    bad = out[out["n_products"] != out["n_tables"]]
    if len(bad):
        print("  disagreements (question_id, extracted, recorded):")
        for _, b in bad.head(10).iterrows():
            print(f"    {b.question_id}: {b.n_products} vs {b.n_tables}  {b['products']}")


if __name__ == "__main__":
    main()
