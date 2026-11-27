"""Open-source baselines: SDV GaussianCopula, TVAE and CTGAN, fitted on real_train only, default settings.

Usage: python ours/checks/sdv_baselines.py --model gc|tvae|ctgan --seeds 0 1 2
Writes results/checks/sdv_<model>_seed<seed>.parquet (same columns and dtypes as real_train).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sdv.metadata import Metadata
from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer, TVAESynthesizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/checks"
ID, TARGET = "recordid", "mortality"
MODELS = {"gc": GaussianCopulaSynthesizer, "tvae": TVAESynthesizer, "ctgan": CTGANSynthesizer}


def prepare(real):
    """Drop the id, turn flags into plain categories SDV understands."""
    d = real.drop(columns=[ID]).copy()
    cats = [c for c in d.columns if str(d[c].dtype) == "boolean"] + [TARGET]
    for c in cats:
        d[c] = d[c].astype("float").map({0.0: "0", 1.0: "1"})  # missing stays NaN
    meta = Metadata.load_from_dict({"tables": {"table": {"columns": {
        c: {"sdtype": "categorical" if c in cats else "numerical"} for c in d.columns}}}})
    return d, meta, cats


def restore(syn, real, cats):
    """Back to the real table's columns and dtypes."""
    syn = syn.copy()
    for c in cats:
        syn[c] = pd.to_numeric(syn[c], errors="coerce")
    syn.insert(0, ID, np.arange(1, len(syn) + 1))
    for c in real.columns:
        t = real[c].dtype
        if str(t) == "boolean":
            syn[c] = syn[c].astype("boolean")
        elif str(t) == "int64":
            syn[c] = syn[c].round().astype("int64") if syn[c].notna().all() else syn[c].astype("float64")
        else:
            syn[c] = syn[c].astype(t)
    return syn[real.columns]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    real = pd.read_parquet(ROOT / "data/real_train.parquet")
    d, meta, cats = prepare(real)
    for seed in args.seeds:
        t0 = time.time()
        np.random.seed(seed)
        torch.manual_seed(seed)
        m = MODELS[args.model](meta)
        m.fit({"table": d})
        np.random.seed(seed)
        torch.manual_seed(seed)
        for _ in range(seed + 1):  # SDV fixes its own sampling stream; advance it so seeds differ
            syn = m.sample(len(real))["table"]
        out = OUT / f"sdv_{args.model}_seed{seed}.parquet"
        restore(syn, real, cats).to_parquet(out, index=False)
        print(f"wrote {out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
