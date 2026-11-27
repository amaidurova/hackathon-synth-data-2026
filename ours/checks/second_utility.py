"""Second utility test: models other than the scorer's XGBoost.

Train on synthetic vs on real_train, test both on real_test, report AP and AUC.
Usage: python ours/checks/second_utility.py SYN.parquet [SYN2.parquet ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
TARGET, ID = "mortality", "recordid"


def xy(df, cols):
    X = df[cols].apply(pd.to_numeric, errors="coerce").astype(float)
    return X, df[TARGET].astype(int).to_numpy()


def models(seed):
    imp = lambda: SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    return {
        "logistic regression": make_pipeline(imp(), StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
        "random forest": make_pipeline(imp(), RandomForestClassifier(500, min_samples_leaf=5, n_jobs=-1, random_state=seed)),
        "hist gradient boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed),
    }


def evaluate(train, test, cols, seeds=(0, 1, 2)):
    Xtr, ytr = xy(train, cols)
    Xte, yte = xy(test, cols)
    rows = []
    for seed in seeds:
        for name, m in models(seed).items():
            p = m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
            rows.append(dict(model=name, AP=average_precision_score(yte, p), AUC=roc_auc_score(yte, p),
                             Brier=brier_score_loss(yte, p)))
    return pd.DataFrame(rows).groupby("model").mean()


def main(files):
    real = pd.read_parquet(ROOT / "data/real_train.parquet")
    test = pd.read_parquet(ROOT / "data/real_test.parquet")
    cols = [c for c in real.columns if c not in (TARGET, ID)]
    base = evaluate(real, test, cols)
    print("Trained on real_train, tested on real_test:")
    print(base.round(3).to_string())
    per = []
    for f in files:
        r = evaluate(pd.read_parquet(f), test, cols)
        r["file"] = Path(f).stem
        per.append(r.reset_index())
        print(f"\nTrained on {Path(f).stem}:")
        print(r.drop(columns='file').round(3).to_string())
    allr = pd.concat(per)
    mean = allr.groupby("model")[["AP", "AUC", "Brier"]].mean()
    sd = allr.groupby("model")[["AP"]].std()
    out = pd.DataFrame({
        "AP real": base["AP"], "AP synth": mean["AP"], "AP sd": sd["AP"],
        "AP ratio": mean["AP"] / base["AP"],
        "AUC real": base["AUC"], "AUC synth": mean["AUC"],
        "Brier real": base["Brier"], "Brier synth": mean["Brier"],
    })
    print(f"\nSummary, mean over {len(files)} synthetic files:")
    print(out.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
