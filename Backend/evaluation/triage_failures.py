"""
triage_failures.py  (NEW FILE)

Location: Backend/evaluation/triage_failures.py
Run from: Backend/evaluation

Classifies every execution_error in a *_scored.csv as BUG or FINDING, with
evidence, WITHOUT changing anything. Fully offline: it reads the stored plan
from the run's `response` column and checks it against
  - the real transformation endpoints the server exposes, and
  - the real column schemas of the BIRD CSVs in ../data/,
so no live services or LLM are needed and results are reproducible.

Classification rules (exactly the BUG/FINDING split we agreed):

  BUG  = the tool failed to give the LLM what it needed, or the tool
         contradicts itself:
    - hallucinated_endpoint : plan calls a transform not in the real route
      set (LLM never told the closed vocabulary)  -> prompt/tooling bug
    - combine_keyword        : function == "combination" rewritten to a
      /combination URL that 404s (contract inconsistency)
    - step_order             : combine before its second product / only one
      product available (format step mangled order)
    - upstream_dropped_key   : combine join key is ABSENT from the current
      frame but WAS present in the product's real schema -> an earlier step
      dropped it (executor bug, not the LLM's fault)

  FINDING = the LLM had the needed information and still produced an
            invalid composition:
    - join_key_not_in_schema : combine join key is absent from the retrieved
      product's real columns, though those columns were shown to the LLM
      -> LLM picked a key inconsistent with the provided schema
    - filter_type_mismatch   : numeric range filter (min/max) applied to a
      column whose CSV dtype is non-numeric -> LLM ignored dtype
    - empty_result           : plan executed but returned no rows (genuine
      composition/semantic miss, not a crash)

  NEEDS_REVIEW = anything the rules can't decide -> printed for manual look.

Usage:
    python triage_failures.py "Experiment Results/Prototype Evaluation/evidence_description_cirtiqued_scored.csv"
    python triage_failures.py <scored.csv> --data-root ../data
Outputs:
    <scored>_triage.csv   (per-question label + evidence)
    prints BUG vs FINDING counts and a per-category breakdown.
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import re

import pandas as pd

REAL_ENDPOINTS = {
    "sum", "max", "divide", "min", "combine", "mean",
    "filter", "sortby", "retrieve", "count", "returnResult",
}
# bare-word functions the executor accepts in addition to /-routes
REAL_FUNCTION_WORDS = {"combination", "returnResult"}


# --------------------------------------------------------------------------
# schema access: read real CSV headers straight from the data folder
# --------------------------------------------------------------------------
_schema_cache: dict[str, list[str]] = {}
_dtype_cache: dict[str, dict[str, str]] = {}


def _product_to_csv(product_url: str, data_root: str) -> str | None:
    """http://.../products/<collection>/<table> -> <data_root>/<collection>/<table>.csv"""
    m = re.search(r"/products/([^/]+)/([^/\"']+)", product_url)
    if not m:
        return None
    collection, table = m.group(1), m.group(2)
    path = os.path.join(data_root, collection, f"{table}.csv")
    return path if os.path.exists(path) else None


def get_columns(product_url: str, data_root: str) -> list[str] | None:
    if product_url in _schema_cache:
        return _schema_cache[product_url]
    path = _product_to_csv(product_url, data_root)
    if not path:
        _schema_cache[product_url] = None
        return None
    try:
        head = pd.read_csv(path, nrows=200)
        _schema_cache[product_url] = list(head.columns)
        _dtype_cache[product_url] = {c: str(head[c].dtype) for c in head.columns}
    except Exception:
        _schema_cache[product_url] = None
    return _schema_cache[product_url]


def get_dtype(product_url: str, col: str, data_root: str) -> str | None:
    get_columns(product_url, data_root)
    return _dtype_cache.get(product_url, {}).get(col)


# --------------------------------------------------------------------------
# plan parsing
# --------------------------------------------------------------------------
def parse_plan(raw):
    if isinstance(raw, dict):
        return raw
    s = str(raw).strip()
    if not s:
        return None
    for parser in (ast.literal_eval, json.loads):
        try:
            p = parser(s)
            if isinstance(p, dict):
                return p
        except Exception:
            pass
    return None


def endpoint_name(func: str) -> str:
    """Last path segment of a function URL, or the bare word."""
    if not isinstance(func, str):
        return ""
    if func.startswith("http"):
        return func.rstrip("/").split("/")[-1]
    return func


# --------------------------------------------------------------------------
# core classification
# --------------------------------------------------------------------------
def classify(row, data_root: str) -> dict:
    err = str(row.get("error", "") or "")
    reason = str(row.get("reason", "") or "")
    plan = parse_plan(row.get("response", ""))

    out = {"question_id": row.get("question_id"),
           "difficulty": row.get("difficulty", ""),
           "label": "", "category": "", "evidence": ""}

    # empty result = executed fine, semantic miss -> FINDING
    if reason == "generated_empty":
        out.update(label="FINDING", category="empty_result",
                   evidence="plan executed but returned no rows")
        return out

    if reason != "execution_error":
        out.update(label="NOT_ERROR", category=reason, evidence="")
        return out

    if plan is None or "plans" not in plan:
        out.update(label="BUG", category="unparseable_plan",
                   evidence="response could not be parsed into a plan")
        return out

    steps = plan["plans"]

    # 1) hallucinated endpoint (BUG) -------------------------------------
    called = [endpoint_name(s.get("function", "")) for s in steps
              if isinstance(s, dict)]
    bad_eps = [c for c in called
               if c not in REAL_ENDPOINTS and c not in REAL_FUNCTION_WORDS]
    # only blame endpoint if the error is actually a 404 / not-found
    if bad_eps and ("404" in err or "Not Found" in err):
        out.update(label="BUG", category="hallucinated_endpoint",
                   evidence=f"plan calls non-existent endpoint(s): {sorted(set(bad_eps))}")
        return out

    # 2) combination-keyword contradiction (BUG) -------------------------
    if "404" in err and "/combination" in err:
        out.update(label="BUG", category="combine_keyword",
                   evidence="'combination' was rewritten to /combination URL (route is /combine)")
        return out

    # 3) step-order / missing product (BUG) ------------------------------
    if "only 1 available" in err or "two previously retrieved" in err:
        out.update(label="BUG", category="step_order",
                   evidence="combine step placed before its second product was retrieved")
        return out

    # 4) combine KeyError: distinguish upstream-dropped (BUG) vs
    #    not-in-schema (FINDING) --------------------------------------
    km = re.search(r"KeyError:\s*&#39;([^&]+)&#39;|KeyError:\s*'([^']+)'", err)
    if km and ("combine" in err or "/combine" in err):
        key = km.group(1) or km.group(2)
        # find the retrieved products in this plan
        products = [s["filter_dict"]["product"]
                    for s in steps
                    if isinstance(s, dict)
                    and endpoint_name(s.get("function", "")) == "retrieve"
                    and isinstance(s.get("filter_dict"), dict)
                    and "product" in s["filter_dict"]]
        in_some_schema = False
        checked_any = False
        for p in products:
            cols = get_columns(p, data_root)
            if cols is not None:
                checked_any = True
                if key in cols:
                    in_some_schema = True
                    break
        if not checked_any:
            out.update(label="NEEDS_REVIEW", category="combine_key_unknown_schema",
                       evidence=f"join key '{key}' - could not load product schemas to check")
        elif in_some_schema:
            out.update(label="BUG", category="upstream_dropped_key",
                       evidence=f"join key '{key}' exists in a product schema but was gone at combine time (dropped upstream)")
        else:
            out.update(label="FINDING", category="join_key_not_in_schema",
                       evidence=f"LLM chose join key '{key}' absent from every retrieved product's real columns")
        return out

    # 5) filter type mismatch (FINDING) ----------------------------------
    if "not supported between" in err and ("filter" in err or "/filter" in err):
        # find a range filter and the column it targets
        target_col = None
        for s in steps:
            if not isinstance(s, dict):
                continue
            if endpoint_name(s.get("function", "")) == "filter":
                fd = s.get("filter_dict", {})
                cond = fd.get("conditions") or fd.get("condition") or fd
                if isinstance(cond, dict):
                    for c, v in cond.items():
                        if isinstance(v, dict) and ("min" in v or "max" in v):
                            target_col = c
        out.update(label="FINDING", category="filter_type_mismatch",
                   evidence=f"numeric range filter on non-numeric column"
                            + (f" '{target_col}'" if target_col else ""))
        return out

    # anything else: surface for manual review --------------------------
    short = re.sub(r"<[^>]+>", "", err)[:120]
    out.update(label="NEEDS_REVIEW", category="other",
               evidence=short)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scored_csv")
    ap.add_argument("--data-root", default=os.path.join("..", "data"))
    args = ap.parse_args()

    df = pd.read_csv(args.scored_csv)
    rows = [classify(r, args.data_root) for _, r in df.iterrows()]
    tri = pd.DataFrame(rows)

    base, _ = os.path.splitext(args.scored_csv)
    out_path = f"{base}_triage.csv"
    tri.to_csv(out_path, index=False)

    err = tri[tri["label"].isin(["BUG", "FINDING", "NEEDS_REVIEW"])]
    print(f"\ntriaged {len(err)} failing/empty cases -> {out_path}\n")
    print("LABEL counts:")
    print(err["label"].value_counts().to_string())
    print("\nCATEGORY breakdown:")
    print(err.groupby(["label", "category"]).size().to_string())

    nr = tri[tri["label"] == "NEEDS_REVIEW"]
    if len(nr):
        print(f"\n{len(nr)} NEEDS_REVIEW (inspect these):")
        for _, r in nr.iterrows():
            print(f"  q{r['question_id']} [{r['category']}]: {r['evidence']}")


if __name__ == "__main__":
    main()
