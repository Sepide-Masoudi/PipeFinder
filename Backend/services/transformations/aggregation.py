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

def divide(df,filter_dict):
    filter_dict = safe_parse(filter_dict)
    if 'columns' in filter_dict:
        key = 'columns'
    elif 'column' in filter_dict:
        key = 'column'

    df[filter_dict[key]] = df[filter_dict[key]] /filter_dict['number']

    return df


def getSum(df, filter_dict):
    filter_dict = safe_parse(filter_dict)
    if "group_by" in filter_dict:
        df = df.groupby(by=filter_dict['group_by'])

    if 'columns' in filter_dict:
        key = 'columns'
    elif 'column' in filter_dict:
        key = 'column'
    return df[filter_dict[key]].sum()


def mean(df, filter_dict):
    filter_dict = safe_parse(filter_dict)
    if "group_by" in filter_dict and filter_dict['group_by'] != "None":
        df = df.groupby(by=filter_dict['group_by'])
        return df[filter_dict['columns']].mean().reset_index()
    else:
        return df[filter_dict['columns']].mean()


def count(df, filter_dict):
    filter_dict = safe_parse(filter_dict)
    if 'columns' in filter_dict:
        key = 'columns'
    elif 'column' in filter_dict:
        key = 'column'

    if "unique" in filter_dict :
        if (filter_dict["unique"] ==  "True") or filter_dict["unique"]:
            df = df.drop_duplicates(subset=filter_dict[key])

    if "group_by" in filter_dict:
        df_group = df.groupby(by=filter_dict['group_by'])
        try:
            df_group = df_group[filter_dict[key]].agg('count').rename(columns={filter_dict[key][0]: 'count'}).reset_index()
        except TypeError:
            df_group = df_group[filter_dict[key]].agg('count').rename("count").to_frame().reset_index()
        return df_group
    else:
        return df[filter_dict[key]].count()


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
