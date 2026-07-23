"""
score_run.py  (NEW FILE)

Location: Backend/evaluation/score_run.py
Run from: Backend/evaluation
Requires: data_mesh (:5000) and transformation_server (:5200) running,
          because generated plans are executed against them.

Replaces prototype_evaluation.evaluate_results. For every row of a run CSV
(question_id + response columns, as produced by generate_plan):

  1. parse the generated plan (JSON or Python-literal),
  2. execute it via Backend.Agent.execute,
  3. compare the produced table with Ground Truth/references/{qid}.csv
     using compare_results (value-based, order/name/duplicate-safe),
  4. record execution_accuracy, precision, recall, reason, warnings and
     the full error message when something breaks (no bare excepts).

Writes <run>_scored.csv and <run>_summary.json, prints overall and
per-difficulty aggregates.

Usage:
    python score_run.py "runs/my_run.csv" --refs "Ground Truth/references"
    python score_run.py run.csv --strict-columns      # extras count as wrong
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys

import pandas as pd

# make `Backend.*` importable when run from Backend/evaluation
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from Backend.Agent import execute  # noqa: E402
from compare_results import compare_results  # noqa: E402


def parse_plan(raw):
    """Parse the 'response' cell into a plan dict. Raises ValueError on junk."""
    if isinstance(raw, dict):
        plan = raw
    else:
        s = str(raw).strip()
        if not s:
            raise ValueError("empty response")
        try:
            plan = ast.literal_eval(s)
        except (ValueError, SyntaxError):
            try:
                plan = json.loads(s)
            except json.JSONDecodeError as e:
                raise ValueError(f"unparseable plan: {e}") from e
    # the agent occasionally emits [{"plans": [...]}] instead of {"plans": [...]}
    if isinstance(plan, list) and len(plan) == 1 and isinstance(plan[0], dict):
        plan = plan[0]
    if not isinstance(plan, dict) or "plans" not in plan:
        raise ValueError(f"plan has no 'plans' key (type={type(plan).__name__})")
    return plan


def score_file(run_csv: str,
               refs_dir: str = os.path.join("Ground Truth", "references"),
               allow_extra_columns: bool = True,
               ndigits: int = 4) -> pd.DataFrame:
    df = pd.read_csv(run_csv)
    if "question_id" not in df.columns or "response" not in df.columns:
        raise SystemExit("run CSV needs 'question_id' and 'response' columns")

    records = []
    for _, row in df.iterrows():
        qid = int(row["question_id"])
        rec = {"question_id": qid,
               "execution_accuracy": 0, "precision": 0.0, "recall": 0.0,
               "tp": 0, "fp": 0, "fn": 0,
               "reason": "", "error": "", "exec_warnings": ""}
        ref_path = os.path.join(refs_dir, f"{qid}.csv")
        if not os.path.exists(ref_path):
            rec["reason"] = "missing_reference"
            rec["error"] = f"no reference file {ref_path}"
            records.append(rec)
            continue
        try:
            reference = pd.read_csv(ref_path)
        except pd.errors.EmptyDataError:
            reference = pd.DataFrame()

        warnings: list[str] = []
        try:
            plan = parse_plan(row["response"])
            result = execute.execute(plan, warnings=warnings)
            cmp_res = compare_results(reference, result, ndigits=ndigits,
                                      allow_extra_columns=allow_extra_columns)
            rec.update({
                "execution_accuracy": cmp_res.execution_accuracy,
                "precision": round(cmp_res.precision, 6),
                "recall": round(cmp_res.recall, 6),
                "tp": cmp_res.tp, "fp": cmp_res.fp, "fn": cmp_res.fn,
                "reason": cmp_res.reason,
            })
        except Exception as e:  # noqa: BLE001 - recorded per query
            rec["reason"] = "execution_error"
            rec["error"] = f"{type(e).__name__}: {e}"[:400]
        rec["exec_warnings"] = " | ".join(warnings)[:400]
        records.append(rec)

    scored = pd.DataFrame(records)
    out = df.merge(scored, on="question_id", how="left",
                   suffixes=("", "_new"))

    base, _ = os.path.splitext(run_csv)
    out_path = f"{base}_scored.csv"
    out.to_csv(out_path, index=False)

    summary = _summarize(out)
    with open(f"{base}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _print_summary(summary, out_path)
    return out


def _summarize(out: pd.DataFrame) -> dict:
    def agg(sub):
        n = len(sub)
        return {
            "n": int(n),
            "execution_accuracy": round(float(sub["execution_accuracy"].mean()), 4) if n else 0.0,
            "precision_mean": round(float(sub["precision"].mean()), 4) if n else 0.0,
            "recall_mean": round(float(sub["recall"].mean()), 4) if n else 0.0,
            "execution_error_rate": round(float((sub["reason"] == "execution_error").mean()), 4) if n else 0.0,
        }

    summary = {"overall": agg(out)}
    if "difficulty" in out.columns:
        summary["by_difficulty"] = {
            str(d): agg(g) for d, g in out.groupby("difficulty")
        }
    reason_counts = out["reason"].value_counts().to_dict()
    summary["reasons"] = {str(k): int(v) for k, v in reason_counts.items()}
    return summary


def _print_summary(summary: dict, out_path: str):
    o = summary["overall"]
    print(f"\nscored -> {out_path}")
    print(f"overall: n={o['n']}  exec_acc={o['execution_accuracy']}"
          f"  P={o['precision_mean']}  R={o['recall_mean']}"
          f"  exec_error_rate={o['execution_error_rate']}")
    for d, a in summary.get("by_difficulty", {}).items():
        print(f"  {d:<12} n={a['n']:<4} exec_acc={a['execution_accuracy']}"
              f"  P={a['precision_mean']}  R={a['recall_mean']}")
    print("reasons:", summary["reasons"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_csv")
    ap.add_argument("--refs", default=os.path.join("Ground Truth", "references"))
    ap.add_argument("--strict-columns", action="store_true",
                    help="extra generated columns count as wrong")
    ap.add_argument("--ndigits", type=int, default=4)
    args = ap.parse_args()
    score_file(args.run_csv, refs_dir=args.refs,
               allow_extra_columns=not args.strict_columns,
               ndigits=args.ndigits)
