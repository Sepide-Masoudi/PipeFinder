"""
make_references.py  (NEW FILE)

Location: Backend/evaluation/make_references.py
Run from: Backend/evaluation

Executes the gold SQL of a BIRD (Mini-Dev) split against the original SQLite
databases and writes one reference CSV per question:

    Ground Truth/references/{question_id}.csv

Also writes an experiment index CSV (question_id, query, difficulty,
dataset, evidence) that generate_plan / score_run consume. This replaces
manual ground-truth construction and scales to the full 500-question set.

Usage:
    python make_references.py \
        --questions /path/to/mini_dev_sqlite.json \
        --db-root   /path/to/dev_databases \
        --out-dir   "Ground Truth/references" \
        --index-out "Test Files/prototype_eval_full.csv" \
        --timeout 60

Notes:
  * --questions accepts the BIRD JSON (list of objects with question_id,
    db_id, question, evidence, SQL/sql, difficulty).
  * databases are expected at {db-root}/{db_id}/{db_id}.sqlite
  * failures (bad SQL, timeout, missing db) are written to
    {out-dir}/_errors.csv and skipped, never silently ignored.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time

import pandas as pd


def load_questions(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = []
    for row in data:
        sql = row.get("SQL") or row.get("sql") or row.get("query")
        items.append({
            "question_id": row.get("question_id"),
            "db_id": row.get("db_id"),
            "question": row.get("question", ""),
            "evidence": row.get("evidence", "") or "",
            "difficulty": row.get("difficulty", "unknown"),
            "sql": sql,
        })
    return items


def run_gold_sql(db_path: str, sql: str, timeout_s: int) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        con.text_factory = lambda b: b.decode("utf-8", "replace")
        deadline = time.monotonic() + timeout_s

        def guard():
            return 1 if time.monotonic() > deadline else 0

        con.set_progress_handler(guard, 100_000)
        return pd.read_sql_query(sql, con)
    finally:
        con.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--db-root", required=True)
    ap.add_argument("--out-dir", default=os.path.join("Ground Truth", "references"))
    ap.add_argument("--index-out",
                    default=os.path.join("Test Files", "prototype_eval_full.csv"))
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--ids", default="",
                    help="optional comma-separated question_ids to (re)build")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.index_out) or ".", exist_ok=True)

    only = {int(x) for x in args.ids.split(",") if x.strip()} if args.ids else None

    items = load_questions(args.questions)
    index_rows, error_rows = [], []
    for it in items:
        qid = it["question_id"]
        if only is not None and qid not in only:
            continue
        db_path = os.path.join(args.db_root, it["db_id"], f"{it['db_id']}.sqlite")
        try:
            if not os.path.exists(db_path):
                raise FileNotFoundError(db_path)
            df = run_gold_sql(db_path, it["sql"], args.timeout)
            df.to_csv(os.path.join(args.out_dir, f"{qid}.csv"), index=False)
            index_rows.append({
                "question_id": qid,
                "query": it["question"],
                "difficulty": it["difficulty"],
                "dataset": it["db_id"],
                "evidence": it["evidence"],
                "n_ref_rows": len(df),
            })
            print(f"ok    {qid} ({it['db_id']}, {len(df)} rows)")
        except Exception as e:  # noqa: BLE001 - recorded, not swallowed
            error_rows.append({"question_id": qid, "db_id": it["db_id"],
                               "error": f"{type(e).__name__}: {e}"[:300]})
            print(f"ERROR {qid} ({it['db_id']}): {type(e).__name__}: {e}")

    if index_rows:
        pd.DataFrame(index_rows).to_csv(args.index_out, index=False)
        print(f"\nindex written: {args.index_out} ({len(index_rows)} questions)")
    if error_rows:
        err_path = os.path.join(args.out_dir, "_errors.csv")
        pd.DataFrame(error_rows).to_csv(err_path, index=False)
        print(f"errors written: {err_path} ({len(error_rows)})")


if __name__ == "__main__":
    main()
