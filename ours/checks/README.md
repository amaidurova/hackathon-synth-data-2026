# Independent checks on the generator

`rule_audit.py` counts the rows in a synthetic table that break rules every real patient follows.
The official scorer does not check these rules. `extra_repair.py` fixes those rows. Both use `real_train` only. Outputs go to
`results/checks/`, which git ignores.

## Results

Means over seeds 0, 1 and 2, official scorer, all run on one machine (27 Nov 2026).

| Generator | Points | Utility | Fidelity | Privacy | Patients breaking a rule |
| --- | ---: | ---: | ---: | ---: | ---: |
| SDV CTGAN, default settings | 49.6 | 0.24 | 0.43 | 0.82 | 100% |
| SDV GaussianCopula, default settings | 65.3 | 0.51 | 0.63 | 0.82 | 100% |
| SDV TVAE, default settings | 69.0 | 0.72 | 0.53 | 0.82 | 100% |
| v3 (`synth.py`) | 89.46 | 0.907 | 0.973 | 0.804 | 20–22% |
| v3 + `extra_repair.py` | 89.41 | 0.908 | 0.971 | 0.804 | 0% |
| `anysynth.py --competition --holdout 0` | 90.17 | 0.930 | 0.967 | 0.808 | 13.7% |
| `anysynth.py` + `extra_repair.py` | 89.90 | 0.924 | 0.965 | 0.808 | 0.9% |

- v3 rule breaks: 20.1%, 20.7% and 22.6% on seeds 0–2, and 22.3% on seed 10.
- The 0.9% left after repairing `anysynth.py` output is diastolic above systolic pressure.
  `extra_repair.py` does not cover it, because the repair in `synth.py` already does. Real data has 0.5%.

### Rules broken in the submitted file (`submissions/v3_seed10.parquet`, 2,880 patients)

No patient in `real_train` or `real_test` (3,600 in total) breaks any of these.

| Rule | Patients |
| --- | ---: |
| "Ventilated in last 8 hours" flag disagrees with start + duration (cut-off minute 2,400) | 240 |
| Ventilation start + duration is above 2,880 minutes | 183 |
| More than one of CCU, CSRU, SICU is set | 121 |
| A value with decimals in a column that only has whole numbers in real data | 115 |
| Ventilation start without duration, or the reverse | 24 |
| A value outside the real minimum and maximum | 6 |
| At least one of the above | 641 (22.3%) |

The order rule, the GCS range and diastolic ≤ systolic all pass in v3.

The data README says the observation window is not verified, so the two ventilation rules are
patterns in the data and not documented definitions. For them, say "never seen in real patients",
not "medically impossible".

### Utility with other models

Average precision on `real_test`, mean over v3 seeds 0–2 and three model seeds. The official
scorer only uses XGBoost.

| Model | Trained on real | Trained on synthetic | Ratio |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.530 | 0.524 | 0.99 |
| Gradient boosting (scikit-learn) | 0.541 | 0.529 | 0.98 |
| Random forest | 0.541 | 0.507 | 0.94 |

Brier score is slightly worse on synthetic data for logistic regression (0.099 vs 0.090) and
gradient boosting (0.101 vs 0.095), and the same for random forest (0.093).

## Not done yet

- Label check: relabelling temperature 0.3 against 1.0 (points, Brier score, calibration curve).
- Rare-value audit: 99.9% of synthetic values are exact real values, so extreme values can appear unchanged.
- Attribute inference test.
- SDV generators run through the finishing steps of `synth.py`.

## Run

Set up once as in `ours/README.md` (`uv sync --locked`), then run everything from the repo root.
Tested on macOS only; the scripts use nothing specific to it.

One command for everything:

```bash
uv run python ours/checks/run_all.py                 # submitted file: audit, repair, audit again, viewer (under a minute)
uv run python ours/checks/run_all.py --full          # also seeds 0-2: generate, repair, score, second utility test (about 15 minutes)
uv run python ours/checks/run_all.py --full --sdv    # also the SDV baselines (about 40 minutes more)
```

It skips files that already exist in `results/checks/`. On macOS it sets the OpenMP workaround below by itself.

Or step by step.

Check and repair the submitted file. These two need no XGBoost and take a few seconds:

```bash
uv run python ours/checks/rule_audit.py ours/submissions/v3_seed10.parquet
uv run python ours/checks/extra_repair.py ours/submissions/v3_seed10.parquet results/checks/v3fix_seed10.parquet
uv run python ours/checks/rule_audit.py results/checks/v3fix_seed10.parquet
```

The first command should report 22.3% of rows breaking a rule, the last one 0%. The file is in
the repo, so everyone gets the same numbers.

Reproduce the results table (about 3 minutes per generated file):

```bash
uv run python ours/synth.py --seed 0 --out results/checks/v3_seed0.parquet       # repeat for seeds 1 and 2
uv run python ours/checks/extra_repair.py results/checks/v3_seed0.parquet results/checks/v3fix_seed0.parquet --seed 0
uv run python ours/score.py results/checks/v3_seed0.parquet results/checks/v3fix_seed0.parquet
uv run python ours/checks/second_utility.py results/checks/v3_seed0.parquet results/checks/v3_seed1.parquet results/checks/v3_seed2.parquet
uv run python ours/checks/sdv_baselines.py --model gc --seeds 0 1 2              # or tvae (4 min per seed), ctgan (7 min per seed)
```

Files generated on another computer differ slightly (see `ours/README.md`), so expect the same
picture with small differences in the decimals.

Browser page with all patients, after the repair command above:

```bash
uv run python ours/checks/make_viewer.py        # writes results/checks/data_viewer.html
```

| File | What it does |
| --- | --- |
| `run_all.py` | Runs the scripts below in order |
| `rule_audit.py` | Share of rows that break each rule, for `real_train` and each file given |
| `extra_repair.py` | Fixes ICU flags, ventilation columns, whole numbers and range in a finished file |
| `second_utility.py` | Logistic regression, random forest and gradient boosting: synthetic vs real training data |
| `sdv_baselines.py` | SDV GaussianCopula, TVAE and CTGAN with default settings |
| `make_viewer.py` | Browser page with all patients and the rule-breaking values in red |

The viewer page contains `real_train`. Keep it local.

### What `extra_repair.py` changes

1. Range: every column is clipped to the real minimum and maximum.
2. Whole numbers: columns that are whole in real data are rounded. Lowest rounds down and
   highest rounds up, so the order rule still holds.
3. Ventilation: start, duration and the last-8-hours flag are missing together. A pair that ends
   after minute 2,880 is replaced by a real pair with a similar duration. The flag is set from the end time.
4. ICU type: a patient keeps the flag an ICU-type model finds most likely. The surplus flag
   moves to an unflagged patient who looks most like that ICU type, so the share of each type stays the same.

On v3 seed 10 it changes 944 values in 740 patients.

### macOS

XGBoost needs OpenMP. If `brew install libomp` fails, point it at scikit-learn's copy:

```bash
export DYLD_FALLBACK_LIBRARY_PATH=$PWD/.venv/lib/python3.12/site-packages/sklearn/.dylibs
```
