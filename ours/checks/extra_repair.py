"""Extra repair: rules that hold in every real_train row but are not covered by ours/repair.py.

Usage: python ours/checks/extra_repair.py IN.parquet OUT.parquet [--seed 0]
Uses real_train only (ranges, integer columns, ventilation donors, ICU-type model).

  1. Range: clip every column to the real min/max.
  2. Whole numbers: columns that are always whole in real data are rounded
     (lowest rounds down, highest rounds up, so the order rule stays intact).
  3. Ventilation: start, duration and last-8-hours flag are missing together; a pair that runs past
     2,880 minutes is replaced by a real pair with a similar duration; the flag is set to
     (start + duration > 2400), as in real data.
  4. ICU type: at most one of CCU, CSRU, SICU. The surplus flag moves to a patient with no flag who
     looks most like that ICU type, so the share of each ICU type does not change.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[2]
ID, TARGET = "recordid", "mortality"
ICU = ["CCU", "CSRU", "SICU"]
START, DUR, LAST8 = "MechVentStartTime", "MechVentDuration", "MechVentLast8Hour"
WINDOW, LAST8_FROM = 2880, 2400


def num(df, c):
    return pd.to_numeric(df[c], errors="coerce").astype(float)


def fix_range_and_integers(d, real):
    for c in d.columns:
        if c in (ID, TARGET) or str(real[c].dtype) == "boolean":
            continue
        r = num(real, c).dropna()
        x = num(d, c).clip(r.min(), r.max())
        if len(r) and np.all(r == np.round(r)):
            x = np.floor(x) if c.endswith("_lowest") else np.ceil(x) if c.endswith("_highest") else np.round(x)
        d[c] = x.astype("int64") if str(real[c].dtype) == "int64" and x.notna().all() else x
    return d


def fix_ventilation(d, real, rng):
    both = d[START].notna() & d[DUR].notna()
    d.loc[~both, [START, DUR]] = np.nan
    pairs = real.loc[real[START].notna(), [START, DUR]].astype(float).sort_values(DUR).to_numpy()
    bad = np.flatnonzero((both & (d[START] + d[DUR] > WINDOW)).to_numpy())
    for i in bad:  # real pair with one of the 10 nearest durations
        near = np.argsort(np.abs(pairs[:, 1] - d[DUR].iat[i]))[:10]
        s, du = pairs[rng.choice(near)]
        d.iat[i, d.columns.get_loc(START)], d.iat[i, d.columns.get_loc(DUR)] = s, du
    d[LAST8] = ((d[START] + d[DUR]) > LAST8_FROM).astype("boolean").where(both)
    return d, len(bad)


def fix_icu(d, real, seed):
    feats = [c for c in real.columns if c not in ICU + [ID, TARGET]]
    X = lambda df: df[feats].apply(pd.to_numeric, errors="coerce").astype(float)
    flags = real[ICU].astype(float).fillna(0).to_numpy()
    y = np.where(flags.sum(1) == 0, 0, flags.argmax(1) + 1)  # 0 = no flag, 1..3 = CCU, CSRU, SICU
    model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=seed).fit(X(real), y)
    p = model.predict_proba(X(d))
    f = d[ICU].astype(float).fillna(0).to_numpy()
    multi = np.flatnonzero(f.sum(1) > 1)
    surplus = []
    for i in multi:
        on = np.flatnonzero(f[i])
        keep = on[np.argmax(p[i, on + 1])]
        surplus += [j for j in on if j != keep]
        f[i] = 0
        f[i, keep] = 1
    free = set(np.flatnonzero(f.sum(1) == 0))
    for j in surplus:  # give the flag to the unflagged patient who looks most like that ICU type
        cand = np.fromiter(free, int)
        i = cand[np.argmax(p[cand, j + 1])]
        f[i, j] = 1
        free.discard(i)
    for k, c in enumerate(ICU):
        d[c] = pd.array(f[:, k].astype(bool), dtype="boolean")
    return d, len(multi)


def extra_repair(syn, real, seed=0):
    rng = np.random.default_rng(seed)
    d = fix_range_and_integers(syn.copy(), real)
    d, n_vent = fix_ventilation(d, real, rng)
    d, n_icu = fix_icu(d, real, seed)
    return d[real.columns], dict(ventilation_pairs_replaced=n_vent, icu_rows_fixed=n_icu)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    real = pd.read_parquet(ROOT / "data/real_train.parquet")
    out, info = extra_repair(pd.read_parquet(a.inp), real, a.seed)
    out.to_parquet(a.out, index=False)
    print(f"wrote {a.out} {info}")
