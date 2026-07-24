import ast

import numpy as np
import pandas as pd

from Backend.services.transformations.aggregation import safe_parse, _as_int


def _coerce_bound(series, value):
    """Make a filter bound comparable with the column's dtype.

    The LLM emits bounds as floats (e.g. 201301.0) or strings; columns may be
    int, float or text. Previously a mismatch raised TypeError and the bare
    int() fallback failed on values like '201301.0'.
    """
    if value is None:
        return None
    if pd.api.types.is_numeric_dtype(series):
        try:
            return float(value)
        except (TypeError, ValueError):
            return value
    # text column: compare as text, dropping a trailing .0 from float-ish input
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _rangeFilter(df, column, range_dict):
    """Apply a comparison/range/substring condition to one column.

    Supported keys: min, max, gt, gte, lt, lte, eq, ne, contains, startswith,
    endswith, in, not_null. Unknown keys leave the frame unchanged and are
    reported, instead of silently matching everything.
    """
    if column not in df.columns:
        raise KeyError(f"filter column '{column}' not in data "
                       f"(available: {list(df.columns)[:12]})")

    col = df[column]
    mask = pd.Series([True] * len(df), index=df.index)
    applied = False

    def bound(v):
        return _coerce_bound(col, v)

    if "min" in range_dict:
        mask &= col.ge(bound(range_dict["min"])); applied = True
    if "max" in range_dict:
        mask &= col.le(bound(range_dict["max"])); applied = True
    for key, op in (("gte", "ge"), ("gt", "gt"), ("lte", "le"), ("lt", "lt")):
        if key in range_dict:
            mask &= getattr(col, op)(bound(range_dict[key])); applied = True
    if "eq" in range_dict:
        mask &= col.astype(str).str.lower() == str(bound(range_dict["eq"])).lower()
        applied = True
    if "ne" in range_dict:
        mask &= col.astype(str).str.lower() != str(bound(range_dict["ne"])).lower()
        applied = True
    if "contains" in range_dict:
        mask &= col.astype(str).str.contains(str(range_dict["contains"]),
                                             case=False, na=False)
        applied = True
    if "startswith" in range_dict:
        mask &= col.astype(str).str.lower().str.startswith(
            str(range_dict["startswith"]).lower()); applied = True
    if "endswith" in range_dict:
        mask &= col.astype(str).str.lower().str.endswith(
            str(range_dict["endswith"]).lower()); applied = True
    if "in" in range_dict:
        vals = range_dict["in"]
        vals = vals if isinstance(vals, (list, tuple, set)) else [vals]
        mask &= col.astype(str).str.lower().isin([str(v).lower() for v in vals])
        applied = True
    if "not_null" in range_dict:
        want = range_dict["not_null"]
        want = want if isinstance(want, bool) else str(want).lower() == "true"
        mask &= col.notna() if want else col.isna()
        applied = True

    if not applied:
        raise ValueError(
            f"unsupported filter operator(s) {sorted(range_dict.keys())} "
            f"on column '{column}'")
    return df[mask]


def _range_or(df, column, or_list):
    idx = []
    for elem in or_list:
        if 'min' in elem:
            mask = df[column].ge(elem['min'])
            idx += np.where(np.asarray(mask))[0].tolist()

        if 'max' in elem:
            mask = df[column].le(elem['max'])
            idx += np.where(np.asarray(mask))[0].tolist()

    return df.iloc[idx]

def applyFilter(df, filter_dict):
    filter_dict = safe_parse(filter_dict)
    if 'conditions' in filter_dict:
        filter_dict = filter_dict['conditions']
    elif 'condition' in filter_dict:
        filter_dict = filter_dict['condition']
    elif "criteria" in filter_dict:
        filter_dict = filter_dict['criteria']
    elif 'columns' in filter_dict:
        filter_dict = filter_dict['columns']

    # A bare column list is a PROJECTION ("keep these columns"), not a
    # filter condition. The previous code reassigned filter_dict to the list
    # and then crashed on .items(). Handle projection explicitly.
    if isinstance(filter_dict, list):
        if filter_dict and isinstance(filter_dict[0], dict):
            filter_dict = filter_dict[0]
        else:
            cols = [c for c in filter_dict if c in df.columns]
            return df[cols] if cols else df

    for key, val in filter_dict.items():
        if key == "columns" :
            return df
        elif isinstance(val, dict):
            if list(val.keys())[0] == 'not_null':
                if  list(val.values())[0] == 'True':
                    df = df.dropna(subset=[key])
                    return df
                else:
                    mask = df[key].isna()
                    return df[mask]
            df = _rangeFilter(df, key, val)
        elif isinstance(val, list):
            if isinstance(val[0],dict):
                df = _range_or(df, key, val)
            else:
                df =  _matchValues(df, key, val)
        else:
            try:
                if isinstance(val, str):
                    if val == 'max':
                        return getMax(df,{'columns':key})
                    elif val =="empty":
                        df = df[df[key].isna()]
                    elif val =="not empty":
                        df = df.dropna(subset=[key])
                    else:
                        val = val.lower()
                        df = df[df[key].astype(str).str.lower() == val]
                else:
                    df = df[df[key] == val]
            except KeyError:
                return df
    return df


def _matchValues(df, column, values):
    idx = []

    for val in values:
        mask = df[column] == val
        tmp = np.where(np.asarray(mask))[0].tolist()
        idx += tmp

    return df.iloc[idx]

def getMax(df, filter_dict):
    filter_dict = safe_parse(filter_dict)

    if 'column' in filter_dict:
        key = 'column'
    else:
        key = 'columns'
    if isinstance(df, pd.DataFrame):
        try:
            if "rows" in filter_dict:
                return df.nlargest(n=_as_int(filter_dict["rows"]), columns=filter_dict[key])
        except TypeError:
            print(df[filter_dict[key]].astype("float"))
            df[filter_dict[key]] = pd.to_numeric(df[filter_dict[key]])
            return df.nlargest(n=_as_int(filter_dict["rows"]), columns=filter_dict[key])
    else:
        if isinstance(df, pd.Series):
            df = df.to_frame()
            return {"value":str(df.max()[0]),filter_dict[key]:df.idxmax()[0]}
        try:
            return df[df[filter_dict[key]].idxmax()]
        except KeyError:
            return df

def getMin(df, filter_dict):
    filter_dict = safe_parse(filter_dict)

    if 'column' in filter_dict:
        key = 'column'
    else:
        key = 'columns'

    if "rows" in filter_dict:
        if isinstance(df, pd.Series):
            df = df.to_frame()
        return df.nsmallest(n=_as_int(filter_dict["rows"]), columns=filter_dict[key], keep='first')
    else:
        if isinstance(df, pd.Series):
            df = df.to_frame()
            return {"value":str(df.max()[0]),filter_dict[key]:df.idxmin()[0]}
        try:
            return df[df[filter_dict[key]].idxmin()]
        except KeyError:
            return df


def getRows(df, filter_dict):
    filter_dict = safe_parse(filter_dict)
    if filter_dict['columns'] in df:
        if (filter_dict['values'] is not None) and (filter_dict['values'] != "None"):

            idx, msg = _matchValues(df, filter_dict['columns'], filter_dict['values'])
            return df[idx]
        else:
            try:
                return df[filter_dict['columns']]
            except KeyError:
                return df
    else:
        return df


def combineProducts(df, filter_dict):
    filter_dict = safe_parse(filter_dict)
    for column, values in filter_dict.items():
        if not isinstance(values):
            values = [values]
        df = df[df[column].isin(values)]

    return df
