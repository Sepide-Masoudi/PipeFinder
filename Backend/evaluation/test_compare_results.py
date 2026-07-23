"""
test_compare_results.py  (NEW FILE, optional but recommended)

Location: Backend/evaluation/test_compare_results.py
Run from Backend/evaluation:   python test_compare_results.py

Validates compare_results against (a) every real ground-truth CSV in
Ground Truth/references (identity + perturbations must behave correctly)
and (b) synthetic regressions for each bug found in the old evaluation code.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

from compare_results import compare_results, normalize_result

PASS, FAIL = 0, 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print(f"  FAIL: {name} {detail}")


def main():
    refs = sorted(glob.glob(os.path.join("Ground Truth", "references", "*.csv")))
    if not refs:
        print("No reference CSVs found - run from Backend/evaluation "
              "after unzipping sql_ground_truth.zip into Ground Truth/references")
        sys.exit(1)

    # ---- 1. identity: every real reference must match itself perfectly ----
    for p in refs:
        df = pd.read_csv(p)
        r = compare_results(df, df.copy())
        check(f"identity {os.path.basename(p)}",
              r.execution_accuracy == 1 and r.precision == 1 and r.recall == 1,
              r.reason)

    # ---- 2. shuffled rows + renamed/reordered columns must still match ----
    for p in refs:
        df = pd.read_csv(p)
        if len(df) < 2 or len(df.columns) < 1:
            continue
        gen = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
        gen = gen[list(reversed(gen.columns))]
        gen.columns = [f"col_{k}" for k in range(len(gen.columns))]
        r = compare_results(df, gen)
        check(f"shuffle+rename {os.path.basename(p)}",
              r.execution_accuracy == 1, r.reason)

    # ---- 3. duplicate rows must NOT inflate precision (old _eval_rows bug) --
    base = pd.read_csv(refs[0])
    dup = pd.concat([base, base], ignore_index=True)
    r = compare_results(base, dup)
    check("duplicates counted as fp",
          r.execution_accuracy == 0 and abs(r.precision - 0.5) < 1e-9
          and r.recall == 1.0, f"p={r.precision} r={r.recall}")

    # ---- 4. first-column-only bug: col1 identical, col2 wrong ---------------
    ref = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    gen = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "WRONG"]})
    r = compare_results(ref, gen)
    check("second column error detected",
          r.execution_accuracy == 0 and r.tp == 2, f"tp={r.tp} {r.reason}")

    # ---- 5. grouped-aggregate Series with meaningful index ------------------
    ref = pd.DataFrame({"name": ["A", "B"], "total": [10, 20]})
    gen = pd.Series([10, 20], index=pd.Index(["A", "B"], name="name"),
                    name="total")
    r = compare_results(ref, gen)
    check("groupby series normalized", r.execution_accuracy == 1, r.reason)

    # ---- 6. scalar aggregate vs 1x1 reference -------------------------------
    ref = pd.DataFrame({"cnt": [42]})
    r = compare_results(ref, np.int64(42))
    check("scalar matches 1x1", r.execution_accuracy == 1, r.reason)
    r = compare_results(ref, pd.Series([42]))
    check("1-elem series matches 1x1", r.execution_accuracy == 1, r.reason)

    # ---- 7. numeric strings vs numbers, float rounding ----------------------
    ref = pd.DataFrame({"id": [1, 2], "v": [3040.0, 0.12345]})
    gen = pd.DataFrame({"id": ["1", "2"], "v": ["3040.00004", "0.12345"]})
    r = compare_results(ref, gen)
    check("numeric strings + rounding", r.execution_accuracy == 1, r.reason)

    # ---- 8. extra generated columns tolerated (and flagged) -----------------
    ref = pd.DataFrame({"a": [1, 2]})
    gen = pd.DataFrame({"a": [2, 1], "junk": ["p", "q"]})
    r = compare_results(ref, gen)
    check("extra columns tolerated",
          r.execution_accuracy == 1 and r.extra_gen_columns == ["junk"],
          r.reason)
    r = compare_results(ref, gen, allow_extra_columns=False)
    check("strict mode rejects extras", r.execution_accuracy == 0, r.reason)

    # ---- 9. NaN / None / empty-string equivalence ---------------------------
    ref = pd.DataFrame({"a": [1, None]})
    gen = pd.DataFrame({"a": ["1", "None"]})
    r = compare_results(ref, gen)
    check("null forms equivalent", r.execution_accuracy == 1, r.reason)

    # ---- 10. wrong result must fail ----------------------------------------
    ref = pd.read_csv(refs[0])
    r = compare_results(ref, pd.DataFrame({"z": ["nonsense"]}))
    check("garbage rejected", r.execution_accuracy == 0, r.reason)

    # ---- 11. empty conventions ---------------------------------------------
    r = compare_results(pd.DataFrame(), pd.DataFrame())
    check("both empty ok", r.execution_accuracy == 1, r.reason)
    r = compare_results(pd.DataFrame({"a": [1]}), pd.DataFrame())
    check("generated empty fails", r.execution_accuracy == 0
          and r.reason == "generated_empty", r.reason)

    print(f"\n{PASS} passed, {FAIL} failed "
          f"({len(refs)} real reference files exercised)")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
