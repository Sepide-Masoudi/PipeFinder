"""
prototype_evaluation.py  (FULL REPLACEMENT)

Location: Backend/evaluation/prototype_evaluation.py
Run from: Backend/evaluation

What changed vs. the old version:
  * generate_plan: no bare excepts - every failure is recorded with its
    message in an 'agent_error_msg' column; evidence NaN -> "" instead of
    dropping rows; works with any experiment index CSV (55 or 500 queries).
  * evaluate_plans: fixed the broken converters key, exceptions logged.
  * evaluate_results: the ~20 per-question hardcoded patches and the
    first-column-only comparison are GONE - scoring is delegated to
    score_run.score_file, which uses the value-based comparator
    (compare_results.py).
  * __main__ actually runs (the old one called functions that don't exist).

Usage:
    python prototype_evaluation.py generate --testfile "Test Files/prototype_eval.csv"
    python prototype_evaluation.py plans    --runfile  my_run.csv
    python prototype_evaluation.py score    --runfile  my_run.csv \
        --refs "Ground Truth/references"
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

# make `Backend.*` importable when run from Backend/evaluation
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

load_dotenv()
pd.set_option("display.max_columns", None)


# --------------------------------------------------------------------------
# plan generation
# --------------------------------------------------------------------------
def generate_plan(testfile: str = os.path.join("Test Files", "prototype_eval.csv"),
                  tag: str = "run",
                  dual_prompt: bool = True,
                  resume: bool = True,
                  outfile: str | None = None,
                  correction: bool = False) -> str:
    """Run the agent over every query in the experiment index CSV.

    RESUMABLE: results are appended to the output CSV after EVERY query, and
    on startup any question_id already present in that file is skipped. This
    means the run can be interrupted (Ctrl-C, crash, laptop moved) and
    restarted with the same command; it will continue where it stopped.

    Resuming does not affect results: each query is an independent
    agent.invoke() with no state carried between queries. Keep the code,
    prompts, model and vector store unchanged between sessions.

    Args:
        outfile: explicit output path. If None, a stable name <tag>_run.csv is
                 used so that re-running the same tag resumes the same file.
        resume:  set False to force a fresh run (existing file is overwritten).
    """
    from Backend.Agent.Agent import init_agent  # imported here: needs LLM env

    df = pd.read_csv(testfile)
    if "query" not in df.columns:
        raise SystemExit(f"{testfile} has no 'query' column")
    df = df.dropna(subset=["query"]).reset_index(drop=True)
    if "evidence" not in df.columns:
        df["evidence"] = ""
    df["evidence"] = df["evidence"].fillna("")

    out_path = outfile or f"{tag}_run.csv"

    # ---- figure out what is already done ----
    done_ids: set = set()
    if resume and os.path.exists(out_path):
        try:
            prev = pd.read_csv(out_path)
            if "question_id" in prev.columns:
                done_ids = set(prev["question_id"].astype(int).tolist())
        except Exception as e:  # noqa: BLE001
            print(f"[resume] could not read {out_path} ({e}); starting fresh")
    elif not resume and os.path.exists(out_path):
        os.remove(out_path)

    todo = df[~df["question_id"].astype(int).isin(done_ids)] \
        if "question_id" in df.columns else df
    print(f"{len(df)} queries in {testfile}; "
          f"{len(done_ids)} already done; {len(todo)} to generate -> {out_path}")
    if len(todo) == 0:
        print("nothing to do - run already complete")
        return out_path

    agent = init_agent(dual_prompt=dual_prompt)
    write_header = not os.path.exists(out_path) or len(done_ids) == 0

    n_err = 0
    for _, row in tqdm(todo.iterrows(), total=len(todo)):
        start = time.time()
        response, err, err_msg = "", 0, ""
        try:
            response = agent.invoke({"query": row["query"],
                                     "evidence": row["evidence"]})["output"]
            # Option C: detect explicit abstention BEFORE critic/execution
            _is_abstention = False
            if os.getenv("ABSTENTION", "0") == "1":
                _rstr = str(response).lower()
                if '"infeasible"' in _rstr and "true" in _rstr:
                    _is_abstention = True
            if correction and not _is_abstention:
                from Backend.Agent import critic
                _q = (f"The query i want to solve: {row['query']}, "
                      f"some additional information: {row['evidence']}")
                response = critic.critique_plan(response, _q)
        except KeyboardInterrupt:
            print("\n[interrupted] progress saved; rerun the same command to resume")
            raise
        except Exception as e:  # noqa: BLE001 - recorded per query
            err, err_msg = 1, f"{type(e).__name__}: {e}"[:400]
            n_err += 1

        rec = row.to_dict()
        rec.update({
            "response": response,
            "agent_error": err,
            "agent_error_msg": err_msg,
            "agent_time": time.time() - start,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        })
        # append immediately so an interruption never loses completed work
        pd.DataFrame([rec]).to_csv(out_path, mode="a", index=False,
                                   header=write_header)
        write_header = False

    print(f"\nwrote {out_path}  ({len(todo)} generated this session, "
          f"{n_err} agent errors)")
    return out_path


# --------------------------------------------------------------------------
# plan-structure comparison against expert plans (the 55 hand-made ones)
# --------------------------------------------------------------------------
def evaluate_plans(runfile: str,
                   truthfile: str = "plans_ground_truth.csv"):
    """Compare generated plans structurally with the expert ground-truth
    plans (planPrecision / planRecall / jaccard from metrics.py)."""
    from Backend.evaluation import metrics  # local import: pulls LLM deps

    df = pd.read_csv(runfile)
    truth = pd.read_csv(truthfile)

    rec, jac, prec, errs = [], [], [], []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        match = truth[truth["question_id"] == row["question_id"]]
        if match.empty:
            rec.append(np.nan); jac.append(np.nan); prec.append(np.nan)
            errs.append("no ground-truth plan")
            continue
        plan = match["plan"].values[0]
        try:
            rec.append(metrics.planRecall(row["response"], str(plan)))
            jac.append(metrics.jaccard(row["response"], str(plan)))
            prec.append(metrics.planPrecision(row["response"], str(plan)))
            errs.append("")
        except Exception as e:  # noqa: BLE001 - recorded per query
            rec.append(np.nan); jac.append(np.nan); prec.append(np.nan)
            errs.append(f"{type(e).__name__}: {e}"[:200])

    df["planRecall"] = rec
    df["jaccard"] = jac
    df["planPrecision"] = prec
    df["plan_eval_error"] = errs
    df.to_csv(runfile, index=False)
    print(df[["planRecall", "jaccard", "planPrecision"]].describe())


# --------------------------------------------------------------------------
# execution scoring (delegated to the new harness)
# --------------------------------------------------------------------------
def evaluate_results(runfile: str,
                     refs_dir: str = os.path.join("Ground Truth", "references"),
                     allow_extra_columns: bool = True):
    """Execute every generated plan and score it against the gold-SQL
    reference results. Requires data_mesh (:5000) and
    transformation_server (:5200) to be running."""
    from score_run import score_file
    return score_file(runfile, refs_dir=refs_dir,
                      allow_extra_columns=allow_extra_columns)


# --------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="run the agent over an index CSV")
    g.add_argument("--testfile", default=os.path.join("Test Files",
                                                      "prototype_eval.csv"))
    g.add_argument("--tag", default="run")
    g.add_argument("--single-prompt", action="store_true",
                   help="do not pass evidence to the agent")
    g.add_argument("--outfile", default=None,
                   help="explicit output CSV (default: <tag>_run.csv)")
    g.add_argument("--no-resume", action="store_true",
                   help="ignore existing output and start fresh")
    g.add_argument("--correction", action="store_true",
                   help="pass each generated plan through the iterative critic")

    p = sub.add_parser("plans", help="structural comparison vs expert plans")
    p.add_argument("--runfile", required=True)
    p.add_argument("--truthfile", default="plans_ground_truth.csv")

    s = sub.add_parser("score", help="execute plans + score vs gold SQL")
    s.add_argument("--runfile", required=True)
    s.add_argument("--refs", default=os.path.join("Ground Truth", "references"))
    s.add_argument("--strict-columns", action="store_true")

    args = ap.parse_args()
    if args.cmd == "generate":
        generate_plan(args.testfile, tag=args.tag,
                      dual_prompt=not args.single_prompt,
                      resume=not args.no_resume,
                      outfile=args.outfile,
                      correction=args.correction)
    elif args.cmd == "plans":
        evaluate_plans(args.runfile, truthfile=args.truthfile)
    elif args.cmd == "score":
        evaluate_results(args.runfile, refs_dir=args.refs,
                         allow_extra_columns=not args.strict_columns)