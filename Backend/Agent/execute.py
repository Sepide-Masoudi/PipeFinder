import ast
import io
import json

import pandas as pd
import requests


def _parse_service_response(response, context):
    """Turn a service HTTP response into a DataFrame/Series with clear errors."""
    if response.status_code != 200:
        raise RuntimeError(
            f"{context}: service returned HTTP {response.status_code}: "
            f"{response.text[:200]}")
    try:
        content = json.loads(response.text)
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"{context}: service returned non-JSON: "
            f"{response.text[:200]}") from e
    if "data" not in content:
        raise RuntimeError(
            f"{context}: service response has no 'data' field: "
            f"{str(content)[:200]}")
    try:
        return pd.read_json(io.StringIO(content["data"]))
    except ValueError:
        return pd.Series(ast.literal_eval(content["data"]))


def getData(func_dict, warnings=None):
    url = func_dict["product"]
    columns = func_dict.get("column")

    response = requests.get(url)
    df = _parse_service_response(response, f"retrieve {url}")

    if columns is not None:
        try:
            df = df[columns]
        except KeyError as e:
            # behavior preserved (fall back to full product) but now visible
            if warnings is not None:
                warnings.append(
                    f"retrieve {url}: requested columns {columns} not all "
                    f"present ({e}); returning full product")
            return df
    return df


def _putDataProduct(df, function):
    if df is None:
        raise ValueError(
            f"transformation step {function.get('function')} called before "
            f"any data product was retrieved")

    args = None
    for key in ("values", "filter_dict", "columns"):
        if key in function:
            args = json.dumps(function[key])
    if args is None:
        raise ValueError(
            f"transformation step {function.get('function')} has no parameter "
            f"dict (expected one of 'values', 'filter_dict', 'columns'); "
            f"got keys {sorted(function.keys())}")

    response = requests.put(function["function"],
                            json={"data": df.to_json(), "args": args})
    return _parse_service_response(response, f"transform {function['function']}")


def _putDataProductCombination(first, second, function):
    response = requests.put(
        'http://127.0.0.1:5200/combine',
        json={"data_1": first["df"].to_json(), "data_1_name": first["name"],
              "data_2": second["df"].to_json(), "data_2_name": second["name"],
              "args": json.dumps(function)})
    return _parse_service_response(response, "combine")


def execute(agent_result, warnings=None):
    """Execute a generated plan dict ({'plans': [...]}) against the running
    data_mesh (:5000) and transformation_server (:5200).

    warnings: optional list; non-fatal irregularities are appended to it.
    Raises with a clear message on structural problems instead of failing
    silently.

    NOTE: combination steps join the two most recent frames (positional).
    Plans joining 3+ products in a non-linear order are not supported yet;
    this is revisited together with the plan validator.
    """
    if not isinstance(agent_result, dict) or "plans" not in agent_result:
        raise ValueError(
            f"execute() expects a dict with a 'plans' key, got "
            f"{type(agent_result).__name__}")
    plans = agent_result["plans"]
    if not plans:
        raise ValueError("plan is empty")

    frames = {}
    df = None
    i = -1
    name = ""
    for elem in plans:
        if not isinstance(elem, dict) or "function" not in elem:
            raise ValueError(f"malformed plan step: {str(elem)[:200]}")

        if elem["function"] == "http://127.0.0.1:5200/retrieve":
            df = getData(elem["filter_dict"], warnings=warnings)
            i += 1
            name = elem["filter_dict"]["product"].split("/")[-1]
            frames["df_" + str(i)] = {"df": df, "name": name}

        elif elem["function"] in ("http://127.0.0.1:5200/returnResult",
                                  "returnResult"):
            pass

        elif elem["function"] == "combination":
            if i < 1:
                raise ValueError(
                    "combination step needs two previously retrieved "
                    f"products, only {i + 1} available")
            previous = frames["df_" + str(i - 1)]
            new = frames["df_" + str(i)]
            df = _putDataProductCombination(previous, new, elem["filter_dict"])
            i += 1
            frames["df_" + str(i)] = {"df": df, "name": "combination"}

        else:
            df = _putDataProduct(df, elem)
            frames["df_" + str(i)] = {"df": df, "name": name}

    if i < 0:
        raise ValueError("plan contained no retrieve step; nothing to return")
    return frames["df_" + str(i)]["df"]


if __name__ == "__main__":
    """
    Use this code when testing functionality locally without having to
    generate airflow code:

    execute(plan)
    """
    pass
