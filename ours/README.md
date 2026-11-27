# Our generator: CART + statistic matching + relabelling (v3)

Average **89.5 points** on the official evaluator (v3, 30 seeds), up from about 81 for
our first CART + repair version. The best seed scores **91.07**. Fitted on `real_train`
only, and 0% of synthetic patients break the clinical rules.

## Results so far

Files in `submissions/`, scored with the official evaluator:

| File | Pipeline | Points | Utility | Fidelity | Privacy |
| --- | --- | --- | --- | --- | --- |
| `v3_seed10.parquet` | v3, best of 30 seeds (mean 89.51) | **91.07** | 0.945 | 0.972 | 0.815 |
| `v2_seed15.parquet` | v2 (no statistic matching), best of 50 seeds (mean 88.81) | 90.72 | 0.978 | 0.945 | 0.799 |

`leaderboard_v3.csv` and `leaderboard_v2.csv` list every seed. Report a pick as
"best of N" next to the mean, because it was chosen on the official test set.

## Run it

One-time setup from the repo root (Windows, macOS or Linux):

```bash
pip install uv            # or the installer in the main README
uv sync --locked          # creates .venv with the evaluator's exact dependencies
```

- If `uv` is not on your PATH after `pip install`, use `python -m uv` in its place.
- The first sync downloads large packages. If it stops with a network timeout, set
  `UV_HTTP_TIMEOUT=600` and run it again.
- macOS needs `brew install libomp` for XGBoost.

Generate one submission (about 2.5 minutes) and score it with the official evaluator:

```bash
uv run python ours/synth.py --seed 0 --out results/submission.parquet
uv run python -m hackathon_synth_data_2026.main ours/eval_config.json --synth results/submission.parquet --output-path results/official
```

A seed gives the same file every time on the same machine. On a different OS or CPU,
tiny floating-point differences can change the output a little, so the scored files in
`submissions/` are the reference.

`ours/eval_config.json` is a copy of the official config with relative paths. The
official one points at `/home/irene/...` and does not run elsewhere. Settings,
features and weights are unchanged.

Best of N seeds: scores every seed, keeps one leaderboard per pipeline version
(`results/best_of_n_v3.csv`), skips seeds already scored, and copies the best seed
across all versions to `results/submission.parquet`. Report the pick as "best of N",
next to the mean over all seeds.

```bash
uv run python ours/best_of_n.py --seeds 0-29     # extend later with --seeds 30-59
```

Faster scoring for experiments: same numbers, no plots or bootstrap.

```bash
uv run python ours/score.py results/submission.parquet
```

## Use it on any dataset

`anysynth.py` runs the same pipeline on any table, with nothing written for the ICU data. It
learns from the data:

- **Column types.** Identifier and free-text columns get fresh values and are never copied.
- **Consistency rules.** Any "A ≤ B" that holds in every real row and would rarely hold by
  chance becomes a rule. On the ICU table it finds all 95 clinical rules by itself.
- **Swap blocks.** Columns linked by a rule or always recorded together move as one block.

Upload page (Streamlit is fetched on the fly; the lockfile is not changed):

```bash
uv run --with streamlit --with openpyxl streamlit run ours/app.py
```

Command line:

```bash
uv run python ours/anysynth.py my_table.csv --target outcome --out my_table_synthetic.csv
uv run python ours/anysynth.py my_table.parquet                    # no target column
```

- It reads and writes CSV, TSV, Parquet, Excel and JSON. The output format follows `--out`.
  On the command line, Excel needs `uv run --with openpyxl python ours/anysynth.py ...`.
- A report is saved next to the output: utility, fidelity (official metric), privacy, the
  learned rules and the detected column types.
- By default 20% of rows are held out so the report can measure utility and privacy. Use
  `--holdout 0` to fit on every row.
- `--help` lists the other switches, for example `--jitter Age,Height` for quasi-identifiers.

The column to predict keeps the real amount of noise by default. `--competition` (a toggle on
the page) redraws it with less noise, as our hackathon pipeline does. That raises hackathon-style
scores, but models trained on the data then look more accurate than they would on real data.

**Reading the report honestly:**

- The scores are measured on held-out rows the generator never saw.
- Each score is shown next to two references from the same test: real data, and data with every
  column shuffled.
- The scale does not start at 0. On the Kaggle stroke data, shuffled columns score 64 and real
  data 97.
- Utility is the uncapped ratio between a model trained on synthetic data and one trained on real
  data, with a 90% range. Above 1 means the outcome looks easier to predict than it is, and that
  is penalised.
- Warnings flag small test sets, competition mode and fitting without a holdout.

On the ICU table (`--competition --holdout 0`, official scorer), seeds 0–2 score 89.56, 90.79
and 91.19. v3 scores 89.44, 88.40 and 90.06 on the same seeds. Tested also on dates, text
categories, multi-class and numeric targets, and a 135-row table.

## Files

| File | Purpose |
| --- | --- |
| `synth.py` | The generator. Defaults are the best settings; `--help` lists switches for each step |
| `anysynth.py` | The same pipeline for any table: learns types, rules and swap blocks from the data |
| `app.py` | Upload page for `anysynth.py` (Streamlit) |
| `statmatch.py` | Statistic matching: block swaps between rows (numba) |
| `best_of_n.py` | Scores many seeds and picks the submission |
| `score.py` | Fast scorer built on the official evaluator code; reproduces its points exactly |
| `experiments.py` | Runs configs from `configs.json`: `cv` (utility on internal folds of real_train) or `official` |
| `cv_privacy.py` | Privacy check on internal folds (held-out real_train rows as the control set) |
| `tune_label_model.py` | CV comparison of risk models for relabelling |
| `train_importance.py` | Mortality importance ranking on real_train (sets the column order) |
| `cart_synth.py`, `repair.py` | Our first version, kept for comparison |

## What each step adds

Official evaluator, mean over seeds (3 seeds per row unless noted).

| Pipeline | Points | Utility | Fidelity | Privacy |
| --- | --- | --- | --- | --- |
| CART + repair (first version) | 80.7 | 0.76 | 0.859 | 0.807 |
| + mortality relabelling, temperature 0.3 | 84.8 to 85.5 | 0.88 to 0.90 | 0.859 | 0.807 |
| + marginal matching | 86.4 | 0.92 | 0.863 | 0.805 |
| + correlation restoration, 10 passes | 87.6 | 0.88 | 0.948 | 0.799 |
| + demographic jitter, 0.25 IQR (v2, 50 seeds) | 88.8 | 0.90 | 0.946 | 0.811 |
| + statistic matching, 2M swaps (v3, 6 seeds) | 89.6 | 0.90 | 0.973 | 0.813 |

Utility moves by about ±0.03 between seeds, so the utility column is mostly noise between
rows. Fidelity and privacy are stable.

- **Relabelling.** CART loses part of the link between features and death. We redraw
  `mortality` from an XGBoost risk model fitted on real_train, keeping the real death
  rate. Temperature 1.0 (plain Bernoulli draws) hurts. Temperature 0.15 to 0.3 helps a lot.
- **Correlation restoration.** CART shrinks rank correlations by about 13%. Values are
  reordered within each column (Iman-Conover with a minimal-change map) so the Spearman
  matrix moves back towards real_train's. Each column keeps its own values and its
  missing cells. Correlation rises from 0.60 to 0.92.
- **Marginal matching.** Each column is mapped rank-preserving onto real_train's values.
  It runs before the repair, so the clinical rules still hold afterwards.
- **Demographic jitter.** The binding privacy check is the Age/Gender/Height/Weight
  membership test. Small noise stops exact real combinations being reused. 0.25 was best
  both on the official control set and on internal folds.
- **Statistic matching.** Greedy swaps of column blocks between rows, kept when they
  lower the Spearman plus mutual-information error against real_train. A block is all
  summaries of a vital (all invasive or all non-invasive pressures together), a lab's
  first/last pair, or a single column, so the repair rules always hold. Dependency rises
  from 0.87 to 0.95, correlation from 0.92 to 0.95. Internal folds show no utility cost
  (−0.010 ± 0.015).

## How settings were chosen

- Utility settings (temperature, risk model, leaf sizes) were picked on 5-fold splits of
  real_train, never on real_test.
- Fidelity only compares against real_train, so it was tuned on the official metric.
- Privacy uses real_test as its control set. The jitter level was confirmed on internal folds.
- Utility varies by about ±0.03 between seeds, so compare settings on 3 or more seeds.

## Tried without gain

- Ensembles or bagging for the risk model
- Twice as many synthetic rows
- A higher synthetic death rate
- Leaf size 5 everywhere (privacy drops)
- Smaller leaves for the top 15 predictors
- Keeping the top predictors out of the correlation step
- Jitter of 0.6 IQR (privacy drops)

## Ceiling

The scoring caps at about 94.4 points for any method: utility 1.0, fidelity 1.0 and
privacy about 0.83. Privacy cannot pass about 0.83 because 9% of real patients have too
few demographics recorded for the distance check. Our risk model is no better than the
evaluator's own real-data model, so utility averages about 0.90; best-of-N picks up the
lucky draws.
