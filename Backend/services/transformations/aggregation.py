import ast
import json
import re

import pandas as pd


def safe_parse(s):
    """Parse a transformation argument dict robustly.

    Accepts a dict, a JSON string, a Python-literal string, or a lightly
    malformed string with unquoted scalar values (e.g. {'gender': Male}),
    which the previous ast.literal_eval-only parsing rejected with
    'malformed node or string: <ast.Name ...>'.
    """
    if isinstance(s, dict):
        return s
    s = str(s)
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(s)
        except Exception:
            pass
    fixed = re.sub(r':\s*([A-Za-z_][A-Za-z0-9_ ]*?)\s*([,}])',
                   lambda m: ': "' + m.group(1).strip() + '"' + m.group(2), s)
    for parser in (ast.literal_eval, json.loads):
        try:
            return parser(fixed)
        except Exception:
            pass
    raise ValueError(f"could not parse transformation args: {s[:200]}")


def _norm_group_by(filter_dict):
    """Return a usable group_by value or None.

    The LLM emits group_by as None, the string "None", "", or a real column
    name. Previously only the string "None" was filtered out, so a literal
    None reached df.groupby(by=None) -> "You have to supply one of 'by' and
    'level'".
    """
    gb = filter_dict.get("group_by")
    if gb is None:
        return None
    if isinstance(gb, str) and gb.strip().lower() in ("", "none", "null"):
        return None
    if isinstance(gb, (list, tuple)) and len(gb) == 0:
        return None
    return gb


def _col_key(filter_dict, df=None):
    """Return the column(s) the operation targets.

    Accepts 'columns' or 'column' (LLM uses both), a list or a scalar. Raises
    a clear error instead of UnboundLocalError when neither key is present.
    """
    for k in ("columns", "column"):
        if k in filter_dict and filter_dict[k] is not None:
            return filter_dict[k]
    raise ValueError(
        f"no target column given (expected 'columns' or 'column'), "
        f"got keys {sorted(filter_dict.keys())}")


def _as_int(value, default=1):
    """Coerce a row count to int (the LLM emits 1.0 rather than 1)."""
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def divide(df, filter_dict):
    filter_dict = safe_parse(filter_dict)
    col = _col_key(filter_dict, df)
    if "number" not in filter_dict:
        raise ValueError(
            f"divide requires a 'number' parameter; got keys "
            f"{sorted(filter_dict.keys())}")
    divisor = float(filter_dict["number"])
    if divisor == 0:
        raise ValueError("divide by zero")
    df = df.copy()
    df[col] = pd.to_numeric(df[col], errors="coerce") / divisor
    return df


def getSum(df, filter_dict):
    filter_dict = safe_parse(filter_dict)
    col = _col_key(filter_dict, df)
    gb = _norm_group_by(filter_dict)
    if gb is not None:
        return df.groupby(by=gb)[col].sum().reset_index()
    return df[col].sum()


def mean(df, filter_dict):
    filter_dict = safe_parse(filter_dict)
    col = _col_key(filter_dict, df)
    gb = _norm_group_by(filter_dict)
    if gb is not None:
        return df.groupby(by=gb)[col].mean().reset_index()
    return pd.to_numeric(df[col], errors="coerce").mean()


def count(df, filter_dict):
    filter_dict = safe_parse(filter_dict)
    col = _col_key(filter_dict, df)
    # the LLM sometimes names a synthetic column such as "count"; fall back to
    # counting rows rather than raising a KeyError on a nonexistent column
    cols_present = [c for c in (col if isinstance(col, list) else [col])
                    if c in df.columns]
    if not cols_present:
        gb0 = _norm_group_by(filter_dict)
        if gb0 is not None and gb0 in df.columns:
            return df.groupby(by=gb0).size().reset_index(name="count")
        return len(df)
    col = cols_present if isinstance(col, list) else cols_present[0]

    if "unique" in filter_dict:
        if (filter_dict["unique"] == "True") or filter_dict["unique"] is True:
            df = df.drop_duplicates(subset=col)

    gb = _norm_group_by(filter_dict)
    if gb is not None:
        grouped = df.groupby(by=gb)[col].agg("count")
        if isinstance(grouped, pd.DataFrame):
            return grouped.reset_index()
        return grouped.rename("count").to_frame().reset_index()
    return df[col].count()


def combineProducts(first, second, first_name, second_name, filter_dict):
    """Join or filter two products.

    Join-orientation is resolved by CONTENT, not by retrieval order: whichever
    frame actually contains `columns_left` is treated as the left operand and
    the frame containing `columns_right` as the right operand. This removes the
    previous dependency on the order products happened to be retrieved (which
    caused KeyError when the plan listed the dimension table before the fact
    table). A plan whose join key exists in NEITHER frame still fails - that is
    a genuine planning error, not masked here.

    The join key columns are always preserved (the earlier version dropped every
    '_y'-suffixed column, deleting the right-hand key on shared-name joins).
    """
    filter_dict = ast.literal_eval(filter_dict)

    both_frames = isinstance(first, pd.DataFrame) and isinstance(second, pd.DataFrame)

    if both_frames and ("columns_left" in filter_dict) and ("columns_right" in filter_dict):
        lkey = filter_dict["columns_left"]
        rkey = filter_dict["columns_right"]

        # --- content-based orientation ---
        left_df, right_df = first, second
        left_nm, right_nm = first_name, second_name
        first_has_l = lkey in first.columns
        second_has_l = lkey in second.columns
        first_has_r = rkey in first.columns
        second_has_r = rkey in second.columns

        # ideal: left frame has lkey and right frame has rkey
        if first_has_l and second_has_r:
            pass  # already correct
        elif second_has_l and first_has_r:
            left_df, right_df = second, first          # swap
            left_nm, right_nm = second_name, first_name
        # same-named key on both sides (lkey==rkey): fine as-is if present
        elif lkey == rkey and first_has_l and second_has_l:
            pass
        else:
            # key genuinely missing from the expected side -> real planning error
            missing = []
            if not (first_has_l or second_has_l):
                missing.append(f"columns_left '{lkey}' in neither product")
            if not (first_has_r or second_has_r):
                missing.append(f"columns_right '{rkey}' in neither product")
            if missing:
                raise KeyError("; ".join(missing))
            # keys exist but crossed in an unexpected way: try the swap that works
            if second_has_l and first_has_r:
                left_df, right_df = second, first
                left_nm, right_nm = second_name, first_name

        lsuf = "" if left_nm == "combination" else f"_{left_nm}"
        rsuf = "_y" if right_nm == "combination" else f"_{right_nm}"
        if lsuf == rsuf:
            lsuf, rsuf = "_left", "_right"

        merged = left_df.merge(right_df, left_on=lkey, right_on=rkey,
                               how="inner", suffixes=(lsuf, rsuf))
        if lkey == rkey:
            dup = f"{rkey}{rsuf}"
            if dup in merged.columns:
                merged = merged.drop(columns=[dup])
        return merged

    if both_frames:
        if "column" in filter_dict and filter_dict["column"] in first.columns \
                and filter_dict["column"] in second.columns:
            return first.merge(second, on=filter_dict["column"], how="inner")
        common = [c for c in first.columns if c in second.columns]
        if common:
            return first.merge(second, on=common, how="inner")
        raise ValueError(f"combine: no join key and no common columns between "
                         f"{first_name} and {second_name}")

    # FILTER path (one side Series/scalar): semijoin / antijoin
    if "columns_right" in filter_dict:
        vals = (second.dropna().unique().tolist() if isinstance(second, pd.Series)
                else second[filter_dict["columns_right"]].dropna().unique().tolist())
        lcol = filter_dict["columns_left"]
    elif "column" in filter_dict:
        vals = (second.dropna().unique().tolist() if isinstance(second, pd.Series)
                else second[filter_dict["column"]].dropna().unique().tolist())
        lcol = filter_dict["column"]
    else:
        raise ValueError(f"combine filter path: no key column in {filter_dict}")

    if lcol in first.columns and len(vals) > 0 and first[lcol].dtype == object:
        if not isinstance(vals[0], str):
            vals = [str(v) for v in vals]
            first = first.copy(); first[lcol] = first[lcol].astype(str)

    keep = filter_dict.get("type", "equals") == "equals"
    mask = first[lcol].isin(vals)
    return first[mask] if keep else first[~mask]
