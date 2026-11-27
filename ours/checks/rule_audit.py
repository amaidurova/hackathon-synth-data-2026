"""Rule audit: checks a synthetic table against rules that hold in real_train.

Usage: python ours/checks/rule_audit.py SYN.parquet [SYN2.parquet ...]
Each rule is reported as the share of rows that break it, for real_train and for each synthetic file.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SUFFIX = ["first", "last", "lowest", "highest", "median"]
ICU = ["CCU", "CSRU", "SICU"]
PRESSURE_PAIRS = [("DiasABP", "SysABP"), ("NIDiasABP", "NISysABP")]
SKIP = {"recordid"}


def blocks(df):
    """Variables that have all five summaries."""
    return sorted(c[:-6] for c in df.columns if c.endswith("_first")
                  and all(f"{c[:-6]}_{s}" in df.columns for s in SUFFIX))


def num(df, c):
    return pd.to_numeric(df[c], errors="coerce").astype(float)


def row_rules(df):
    """Dict rule -> boolean Series (True = row breaks the rule)."""
    out = {}
    out["more than one ICU flag"] = df[ICU].astype(float).fillna(0).sum(axis=1) > 1
    order = pd.Series(False, index=df.index)
    for v in blocks(df):
        lo, hi = num(df, f"{v}_lowest"), num(df, f"{v}_highest")
        for s in ["first", "last", "median"]:
            x = num(df, f"{v}_{s}")
            order |= (x < lo - 1e-9) | (x > hi + 1e-9)
        order |= lo > hi + 1e-9
    out["order rule (lowest <= first/last/median <= highest)"] = order
    press = pd.Series(False, index=df.index)
    for dia, sy in PRESSURE_PAIRS:
        for s in SUFFIX:
            if f"{dia}_{s}" in df and f"{sy}_{s}" in df:
                press |= num(df, f"{dia}_{s}") > num(df, f"{sy}_{s}")
    out["diastolic > systolic"] = press
    gcs = pd.Series(False, index=df.index)
    for s in SUFFIX:
        x = num(df, f"GCS_{s}")
        gcs |= (x < 3) | (x > 15)
    out["GCS outside 3..15"] = gcs
    part = pd.Series(False, index=df.index)
    for v in blocks(df):
        n = df[[f"{v}_{s}" for s in SUFFIX]].notna().sum(axis=1)
        part |= (n > 0) & (n < 5)
    out["summary block partly missing"] = part
    if {"MechVentStartTime", "MechVentDuration"} <= set(df.columns):
        a, b = df["MechVentStartTime"].notna(), df["MechVentDuration"].notna()
        out["MechVent start/duration missing mismatch"] = a != b
        out["MechVent start + duration > 2880 min"] = (num(df, "MechVentStartTime") + num(df, "MechVentDuration")) > 2880
        if "MechVentLast8Hour" in df:
            end, flag = num(df, "MechVentStartTime") + num(df, "MechVentDuration"), df["MechVentLast8Hour"].astype(float)
            out["MechVent last-8-hours flag disagrees with end time"] = (
                (end.notna() != flag.notna()) | (end.notna() & flag.notna() & ((end > 2400) != (flag == 1))))
    for c in ["SAPS-I", "SOFA"]:
        out[f"{c} == -1"] = num(df, c) == -1
        out[f"{c} < -1"] = num(df, c) < -1
    return out


def column_rules(real, syn):
    """Per-column checks that need the real table as reference."""
    rows = []
    cols = [c for c in real.columns if c not in SKIP]
    int_cols = [c for c in cols if (lambda x: len(x) > 0 and np.all(x == np.round(x)))(num(real, c).dropna())]
    non_int = pd.Series(False, index=syn.index)
    bad_int_cols = []
    for c in int_cols:
        x = num(syn, c)
        b = x.notna() & (x != np.round(x))
        if b.any():
            bad_int_cols.append((c, int(b.sum())))
        non_int |= b
    out_rng = pd.Series(False, index=syn.index)
    bad_rng_cols = []
    for c in cols:
        x, r = num(syn, c), num(real, c)
        b = (x < r.min() - 1e-9) | (x > r.max() + 1e-9)
        if b.any():
            bad_rng_cols.append((c, int(b.sum())))
        out_rng |= b
    reused = np.mean([num(syn, c).dropna().isin(num(real, c).dropna().unique()).mean()
                      for c in cols if num(syn, c).notna().any()])
    never_missing = [c for c in cols if real[c].notna().all() and syn[c].isna().any()]
    dtype_diff = [(c, str(real[c].dtype), str(syn[c].dtype)) for c in real.columns if real[c].dtype != syn[c].dtype]
    return {
        "non-integer value in an integer column": non_int,
        "value outside real min/max": out_rng,
    }, dict(int_cols=len(int_cols), bad_int_cols=bad_int_cols, bad_rng_cols=bad_rng_cols,
            reused_value_share=reused, missing_in_never_missing_cols=never_missing, dtype_diff=dtype_diff)


def main(files):
    real = pd.read_parquet(ROOT / "data/real_train.parquet")
    table = {"real_train": {k: v.mean() for k, v in row_rules(real).items()}}
    for f in files:
        syn = pd.read_parquet(f)
        rules = row_rules(syn)
        crules, info = column_rules(real, syn)
        rules.update(crules)
        hard = [k for k in rules if "== -1" not in k]
        any_bad = pd.concat([rules[k] for k in hard], axis=1).any(axis=1)
        name = Path(f).stem
        table[name] = {k: v.mean() for k, v in rules.items()}
        table[name]["ANY rule broken (excl. -1 rows)"] = any_bad.mean()
        print(f"\n== {name}: {len(syn)} rows")
        print(f"integer columns in real: {info['int_cols']}; synthetic columns with non-integers: {info['bad_int_cols'][:10]}")
        print(f"columns with values outside real range: {info['bad_rng_cols'][:10]}")
        print(f"share of synthetic values that are exact real values (mean over columns): {info['reused_value_share']:.3f}")
        print(f"columns never missing in real but missing in synthetic: {info['missing_in_never_missing_cols']}")
        print(f"dtype differences: {info['dtype_diff']}")
    t = pd.DataFrame(table)
    print("\nShare of rows breaking each rule (%):")
    print((100 * t).round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
