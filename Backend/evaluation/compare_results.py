"""
compare_results.py  (NEW FILE)

Location: Backend/evaluation/compare_results.py

Principled, general comparison between a reference result (from gold SQL)
and a generated result (from an executed pipeline plan).

Replaces the per-question hardcoded fixes previously found in
prototype_evaluation.evaluate_results with one rule set:

  1. Everything is normalized to a DataFrame first (scalars, Series with
     group indexes, DataFrames with meaningful indexes, lists, dicts).
  2. Cell values are canonicalized (NaN/None/'' -> NULL sentinel, numbers
     rounded to `ndigits` and de-formatted, numeric-looking strings parsed,
     whitespace stripped) so cosmetic type differences do not count as errors.
  3. Columns are matched by VALUE CONTENT (multiset overlap), with column
     names only used as a tie-breaker bonus. Column names and order never
     decide correctness on their own -> no more per-question rename patches.
  4. Rows are compared as MULTISETS of tuples (order-insensitive,
     duplicate-aware). Duplicates can no longer inflate precision/recall.

Metrics returned per query:
  - execution_accuracy: 1 if the generated result contains exactly the
    reference rows (as a multiset) over all reference columns
    (extra generated columns are tolerated when allow_extra_columns=True).
  - precision / recall over row multisets (projected onto matched columns).
  - diagnostics: column mapping, unmatched/extra columns, reason code.

Only depends on pandas / numpy.
"""

from __future__ import annotations

import math
import numbers
import re
from collections import Counter
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

NULL = "<NULL>"

# strings parsed as numbers only if they look like canonical numbers
# (avoids merging zero-padded codes like "007" with 7)
_NUM_RE = re.compile(r"^[+-]?(0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?$|^[+-]?0?\.\d+$")


# --------------------------------------------------------------------------
# value canonicalization
# --------------------------------------------------------------------------
def _canon_number(f: float, ndigits: int) -> str:
    if math.isnan(f):
        return NULL
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    r = round(f, ndigits)
    if r == int(r) and abs(r) < 1e15:
        return str(int(r))
    s = format(r, f".{ndigits}f").rstrip("0").rstrip(".")
    return s if s not in ("", "-") else "0"


def canon_value(v, ndigits: int = 4) -> str:
    """Canonical string form of a cell value."""
    if v is None:
        return NULL
    if isinstance(v, float) and math.isnan(v):
        return NULL
    try:
        if pd.isna(v):
            return NULL
    except (TypeError, ValueError):
        pass
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    if isinstance(v, numbers.Number):
        return _canon_number(float(v), ndigits)
    if isinstance(v, bytes):
        v = v.decode("utf-8", "replace")
    if isinstance(v, str):
        s = v.strip()
        if s == "" or s.lower() in ("none", "null", "nan", "<null>"):
            return NULL
        if _NUM_RE.match(s):
            try:
                return _canon_number(float(s), ndigits)
            except (ValueError, OverflowError):
                return s
        return s
    return str(v)


# --------------------------------------------------------------------------
# result normalization
# --------------------------------------------------------------------------
def _is_trivial_index(idx) -> bool:
    return isinstance(idx, pd.RangeIndex) and idx.start == 0 and idx.step == 1


def normalize_result(obj) -> pd.DataFrame:
    """Coerce any pipeline/SQL result into a plain DataFrame.

    Series with a meaningful index (e.g. groupby results) keep the index as
    a column; DataFrames with a meaningful index get it reset into a column;
    scalars become a 1x1 frame.
    """
    if obj is None:
        return pd.DataFrame()

    if isinstance(obj, pd.DataFrame):
        df = obj.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = ["_".join(str(x) for x in t if str(x) != "")
                          for t in df.columns]
        if _is_trivial_index(df.index):
            df = df.reset_index(drop=True)
        else:
            df = df.reset_index()
        df.columns = [str(c) for c in df.columns]
        return df

    if isinstance(obj, pd.Series):
        if _is_trivial_index(obj.index):
            df = obj.to_frame()
        else:
            df = obj.reset_index()
        df.columns = [str(c) for c in df.columns]
        return df.reset_index(drop=True)

    if isinstance(obj, dict):
        try:
            return normalize_result(pd.DataFrame(obj))
        except Exception:
            return pd.DataFrame({"value": [str(obj)]})

    if isinstance(obj, (list, tuple, np.ndarray)):
        return pd.DataFrame({"value": list(obj)})

    if np.isscalar(obj) or isinstance(obj, numbers.Number):
        return pd.DataFrame({"value": [obj]})

    return pd.DataFrame({"value": [str(obj)]})


def _canonical_matrix(df: pd.DataFrame, ndigits: int):
    """List of row tuples of canonical strings."""
    return [tuple(canon_value(v, ndigits) for v in row)
            for row in df.itertuples(index=False, name=None)]


# --------------------------------------------------------------------------
# column matching (value-based, injective, greedy)
# --------------------------------------------------------------------------
def match_columns(ref_df, gen_df, ref_m, gen_m):
    """Return (mapping ref_idx->gen_idx, unmatched_ref, extra_gen)."""
    n_ref, n_gen = len(ref_df.columns), len(gen_df.columns)
    ref_cols = [str(c) for c in ref_df.columns]
    gen_cols = [str(c) for c in gen_df.columns]

    ref_cnt = [Counter(row[i] for row in ref_m) for i in range(n_ref)]
    gen_cnt = [Counter(row[j] for row in gen_m) for j in range(n_gen)]
    n_rows = max(len(ref_m), 1)

    scored = []
    for i in range(n_ref):
        for j in range(n_gen):
            overlap = sum((ref_cnt[i] & gen_cnt[j]).values()) / n_rows
            bonus = 0.25 if ref_cols[i].lower() == gen_cols[j].lower() else 0.0
            scored.append((overlap + bonus, overlap, i, j))
    scored.sort(key=lambda t: (-t[0], t[2], t[3]))

    mapping, used_ref, used_gen = {}, set(), set()
    for total, overlap, i, j in scored:
        if i in used_ref or j in used_gen:
            continue
        # require some evidence: value overlap, name match, or empty ref
        if overlap > 0 or total > 0 or len(ref_m) == 0:
            mapping[i] = j
            used_ref.add(i)
            used_gen.add(j)

    # positional fallback for anything still unmatched (deterministic)
    for i in range(n_ref):
        if i in used_ref:
            continue
        for j in range(n_gen):
            if j not in used_gen:
                mapping[i] = j
                used_ref.add(i)
                used_gen.add(j)
                break

    unmatched_ref = [ref_cols[i] for i in range(n_ref) if i not in mapping]
    extra_gen = [gen_cols[j] for j in range(n_gen) if j not in used_gen]
    return mapping, unmatched_ref, extra_gen


# --------------------------------------------------------------------------
# main comparison
# --------------------------------------------------------------------------
@dataclass
class ComparisonResult:
    execution_accuracy: int = 0
    precision: float = 0.0
    recall: float = 0.0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    n_ref_rows: int = 0
    n_gen_rows: int = 0
    n_ref_cols: int = 0
    n_gen_cols: int = 0
    matched_columns: dict = field(default_factory=dict)
    unmatched_ref_columns: list = field(default_factory=list)
    extra_gen_columns: list = field(default_factory=list)
    reason: str = ""

    def as_dict(self):
        return asdict(self)


def compare_results(reference, generated, ndigits: int = 4,
                    allow_extra_columns: bool = True) -> ComparisonResult:
    ref_df = normalize_result(reference)
    gen_df = normalize_result(generated)

    res = ComparisonResult(
        n_ref_rows=len(ref_df), n_gen_rows=len(gen_df),
        n_ref_cols=len(ref_df.columns), n_gen_cols=len(gen_df.columns),
    )

    # empty-frame conventions
    if len(ref_df) == 0 and len(gen_df) == 0:
        res.execution_accuracy, res.precision, res.recall = 1, 1.0, 1.0
        res.reason = "ok_both_empty"
        return res
    if len(gen_df) == 0:
        res.recall, res.precision = 0.0, 1.0
        res.fn = len(ref_df)
        res.reason = "generated_empty"
        return res
    if len(ref_df) == 0:
        res.precision, res.recall = 0.0, 1.0
        res.fp = len(gen_df)
        res.reason = "reference_empty_generated_not"
        return res

    ref_m = _canonical_matrix(ref_df, ndigits)
    gen_m = _canonical_matrix(gen_df, ndigits)

    mapping, unmatched_ref, extra_gen = match_columns(ref_df, gen_df, ref_m, gen_m)
    res.matched_columns = {str(ref_df.columns[i]): str(gen_df.columns[j])
                           for i, j in mapping.items()}
    res.unmatched_ref_columns = unmatched_ref
    res.extra_gen_columns = extra_gen

    matched_idx = sorted(mapping.keys())
    if not matched_idx:
        res.fp, res.fn = len(gen_df), len(ref_df)
        res.reason = "no_columns_matched"
        return res

    gen_order = [mapping[i] for i in matched_idx]
    ref_rows = Counter(tuple(row[i] for i in matched_idx) for row in ref_m)
    gen_rows = Counter(tuple(row[j] for j in gen_order) for row in gen_m)

    tp = sum((ref_rows & gen_rows).values())
    res.tp = tp
    res.fp = len(gen_df) - tp
    res.fn = len(ref_df) - tp
    res.precision = tp / (tp + res.fp) if (tp + res.fp) > 0 else 1.0
    res.recall = tp / (tp + res.fn) if (tp + res.fn) > 0 else 1.0

    full_row_match = (res.fp == 0 and res.fn == 0)
    all_ref_cols_matched = (len(unmatched_ref) == 0)
    extra_ok = allow_extra_columns or len(extra_gen) == 0

    if full_row_match and all_ref_cols_matched and extra_ok:
        res.execution_accuracy = 1
        res.reason = "ok" if not extra_gen else "ok_extra_columns_ignored"
    elif not all_ref_cols_matched:
        res.reason = "missing_reference_columns"
    elif not extra_ok:
        res.reason = "extra_columns_strict"
    else:
        res.reason = "row_mismatch"
    return res


def load_reference_csv(path: str) -> pd.DataFrame:
    """Load a gold-SQL reference CSV (empty cells become NULL sentinel later)."""
    return pd.read_csv(path)
