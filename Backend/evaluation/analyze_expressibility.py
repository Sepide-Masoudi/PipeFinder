"""
analyze_expressibility.py  (NEW FILE)

Location: Backend/evaluation/analyze_expressibility.py
Run from: Backend/evaluation
Cost: FREE - offline, no API calls, no services needed.

Computes the EXPRESSIBILITY DENOMINATOR for the reuse evaluation.

Why this exists
---------------
On BIRD, latent reuse of DATA PRODUCTS is ~100% by construction (every query
is answerable from the tables). But latent reuse of TRANSFORMATIONS is NOT
guaranteed: the federation only offers 11 services, and some gold SQL queries
require operations none of them implement (e.g. row-wise subtraction,
multiplication, CASE-conditional aggregation).

Without this analysis, a failed query is ambiguous: did the LLM compose
badly, or was the request simply not satisfiable from existing artifacts?
This script separates the two by parsing each gold SQL and checking whether
the operations it requires map onto the available services.

Outputs per question:
  required_ops        - operations the gold SQL needs
  unsupported_ops     - those with no corresponding transformation service
  expressible         - True if the request CAN be served by composition
  max_partial_reuse   - fraction of required ops that ARE available
                        (the ceiling on partial reuse for this query)
  n_tables, n_joins, difficulty - complexity descriptors

Usage:
    python analyze_expressibility.py \
        --questions ~/Desktop/minidev/MINIDEV/mini_dev_sqlite.json \
        --index "Test Files/prototype_eval_full.csv" \
        --out "Test Files/expressibility.csv"

Join the result onto any scored run on question_id to split failures into
COVERAGE GAPS (not expressible) vs COMPOSITION ERRORS (expressible but wrong).
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd

try:
    import sqlglot
    from sqlglot import exp
except ImportError:
    raise SystemExit("pip install sqlglot")

# transformation services actually implemented by the federation
AVAILABLE_SERVICES = {
    "retrieve", "filter", "combine", "sum", "mean",
    "max", "min", "count", "sortby", "divide", "returnResult",
}

# operations expressible as PARAMETERS of an available service rather than
# as services in their own right (group_by -> param of sum/mean/count,
# limit -> param of sortby/max/min, distinct -> param of count)
PARAMETERIZED_OPS = {"group_by", "limit", "distinct"}


def extract_ops(sql: str):
    """Return (metadata, set of required operations) for a gold SQL query."""
    meta = {"parse_error": "", "n_tables": 0, "n_joins": 0, "n_subqueries": 0}
    ops: set[str] = set()
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception as e:  # noqa: BLE001
        meta["parse_error"] = f"{type(e).__name__}: {e}"[:120]
        return meta, ops

    tables = {t.name for t in tree.find_all(exp.Table)}
    joins = list(tree.find_all(exp.Join))
    selects = list(tree.find_all(exp.Select))
    meta["n_tables"] = len(tables)
    meta["n_joins"] = len(joins)
    meta["n_subqueries"] = max(0, len(selects) - 1)

    if tables:
        ops.add("retrieve")
    if tree.find(exp.Where):
        ops.add("filter")
    if joins:
        ops.add("combine")
    if tree.find(exp.Group):
        ops.add("group_by")
    if tree.find(exp.Order):
        ops.add("sortby")
    if tree.find(exp.Limit):
        ops.add("limit")
    if tree.find(exp.Distinct):
        ops.add("distinct")

    for node, name in ((exp.Sum, "sum"), (exp.Avg, "mean"), (exp.Max, "max"),
                       (exp.Min, "min"), (exp.Count, "count")):
        if tree.find(node):
            ops.add(name)

    # arithmetic / conditional logic
    if tree.find(exp.Div):
        ops.add("divide")
    if tree.find(exp.Sub):
        ops.add("subtract")
    if tree.find(exp.Mul):
        ops.add("multiply")
    if tree.find(exp.Add):
        ops.add("add")
    if tree.find(exp.Case):
        ops.add("conditional")
    if meta["n_subqueries"] > 0:
        ops.add("subquery")

    return meta, ops


def analyze(sql: str):
    meta, ops = extract_ops(sql)
    core_ops = ops - PARAMETERIZED_OPS
    unsupported = sorted(core_ops - AVAILABLE_SERVICES)
    supported = sorted(core_ops & AVAILABLE_SERVICES)
    n_core = max(len(core_ops), 1)
    return {
        **meta,
        "required_ops": ",".join(sorted(ops)),
        "supported_ops": ",".join(supported),
        "unsupported_ops": ",".join(unsupported),
        "n_required_ops": len(core_ops),
        "expressible": len(unsupported) == 0 and not meta["parse_error"],
        # ceiling on partial reuse: share of required ops the mesh can serve
        "max_partial_reuse": round(len(supported) / n_core, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True,
                    help="BIRD mini_dev_sqlite.json")
    ap.add_argument("--index", default=os.path.join("Test Files",
                                                    "prototype_eval_full.csv"),
                    help="experiment index (for difficulty/dataset columns)")
    ap.add_argument("--out", default=os.path.join("Test Files",
                                                  "expressibility.csv"))
    args = ap.parse_args()

    with open(args.questions, encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for row in data:
        sql = row.get("SQL") or row.get("sql") or row.get("query") or ""
        rec = {"question_id": row.get("question_id"),
               "db_id": row.get("db_id"),
               "difficulty": row.get("difficulty", "unknown")}
        rec.update(analyze(sql))
        rows.append(rec)

    df = pd.DataFrame(rows)

    # keep only questions actually in the experiment index, if provided
    if os.path.exists(args.index):
        idx = pd.read_csv(args.index)
        df = df[df["question_id"].isin(idx["question_id"])].copy()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)

    # ---- report ----
    n = len(df)
    n_expr = int(df["expressible"].sum())
    print(f"\nanalyzed {n} questions -> {args.out}\n")
    print(f"EXPRESSIBLE (composable from the {len(AVAILABLE_SERVICES)} services): "
          f"{n_expr}/{n} = {n_expr/n:.1%}")
    print(f"COVERAGE GAP (needs an unavailable operation):        "
          f"{n-n_expr}/{n} = {(n-n_expr)/n:.1%}")
    print(f"mean max_partial_reuse over non-expressible queries:  "
          f"{df.loc[~df['expressible'], 'max_partial_reuse'].mean():.1%}")

    print("\nexpressibility by difficulty:")
    for d, g in df.groupby("difficulty"):
        print(f"  {str(d):<12} n={len(g):<4} expressible={g['expressible'].mean():.1%}")

    print("\nmost common blocking operations:")
    blockers: dict[str, int] = {}
    for s in df.loc[~df["expressible"], "unsupported_ops"]:
        for op in str(s).split(","):
            if op:
                blockers[op] = blockers.get(op, 0) + 1
    for op, c in sorted(blockers.items(), key=lambda kv: -kv[1]):
        print(f"  {op:<15} blocks {c} queries")

    pe = df[df["parse_error"] != ""]
    if len(pe):
        print(f"\n{len(pe)} SQL parse failures (excluded from expressibility):")
        for _, r in pe.head(5).iterrows():
            print(f"  q{r['question_id']}: {r['parse_error']}")


if __name__ == "__main__":
    main()
