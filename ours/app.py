"""Upload page for the general synthesizer (anysynth.py).

Run from the repo root (Streamlit is fetched on the fly; the project lockfile is untouched):
    uv run --with streamlit --with openpyxl streamlit run ours/app.py
"""
import io
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anysynth as A  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1] / "data/real_train.parquet"

st.set_page_config(page_title="Synthetic data generator", page_icon="🧬", layout="wide")

# Categorical slots 1-2 of the reference palette (light / dark steps).
DARK = getattr(getattr(st.context, "theme", None), "type", "light") == "dark"
REAL_C, SYN_C = ("#338ced", "#e76624") if DARK else ("#257de0", "#f47230")


@st.cache_data(show_spinner=False)
def load(data, name):
    return A.read_table(io.BytesIO(data), name)


def to_bytes(df, kind):
    buf = io.BytesIO()
    if kind == "parquet":
        df.to_parquet(buf, index=False)
    else:
        df.to_csv(buf, index=False)
    return buf.getvalue()


def comparison(real, syn, col, kind):
    """Share of rows per bin (numbers, dates) or per value (categories), real vs synthetic."""
    r, s = real[col].dropna(), syn[col].dropna()
    if kind in ("numeric", "datetime"):
        conv = (lambda x: x.astype("int64").to_numpy(dtype=float)) if kind == "datetime" else \
            (lambda x: pd.to_numeric(x, errors="coerce").dropna().to_numpy(dtype=float))
        rv, sv = conv(pd.to_datetime(r) if kind == "datetime" else r), conv(pd.to_datetime(s) if kind == "datetime" else s)
        edges = np.histogram_bin_edges(np.concatenate([rv, sv]), bins=20)
        mids = (edges[:-1] + edges[1:]) / 2
        label = pd.to_datetime(mids).strftime("%Y-%m-%d") if kind == "datetime" else [f"{m:.4g}" for m in mids]
        rows = [{"bin": i, "value": label[i], "source": src, "share": h[i] / max(h.sum(), 1)}
                for src, h in (("real", np.histogram(rv, edges)[0]), ("synthetic", np.histogram(sv, edges)[0]))
                for i in range(len(mids))]
    else:
        rs, ss = r.astype(str).value_counts(normalize=True), s.astype(str).value_counts(normalize=True)
        cats = rs.add(ss, fill_value=0).sort_values(ascending=False).index[:30]
        rows = [{"bin": i, "value": c, "source": src, "share": float(v.get(c, 0.0))}
                for src, v in (("real", rs), ("synthetic", ss)) for i, c in enumerate(cats)]
    return pd.DataFrame(rows)


def chart(tab, kind):
    color = alt.Color("source:N", scale=alt.Scale(domain=["real", "synthetic"], range=[REAL_C, SYN_C]),
                      legend=alt.Legend(title=None, orient="top"))
    tip = [alt.Tooltip("value:N", title="value"), alt.Tooltip("source:N"),
           alt.Tooltip("share:Q", format=".1%")]
    x_sort = alt.EncodingSortField("bin")
    y = alt.Y("share:Q", axis=alt.Axis(format="%", title="share of rows", grid=True, gridOpacity=0.3))
    if kind in ("numeric", "datetime"):
        base = alt.Chart(tab).encode(x=alt.X("value:N", sort=x_sort, title=None, axis=alt.Axis(labelAngle=-45)),
                                     y=y, color=color, tooltip=tip)
        return base.mark_line(strokeWidth=2) + base.mark_point(size=70, filled=True, opacity=1)
    return alt.Chart(tab).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("value:N", sort=x_sort, title=None, axis=alt.Axis(labelAngle=-45)), xOffset="source:N",
        y=y, color=color, tooltip=tip)


def column_scores(real, syn, kinds):
    """Per-column similarity: 1 - KS for numbers and dates, 1 - total variation for categories."""
    from scipy.stats import ks_2samp
    out = []
    for c, k in kinds.items():
        if k == "id":
            continue
        r, s = real[c].dropna(), syn[c].dropna()
        if not len(r) or not len(s):
            continue
        if k in ("numeric", "datetime"):
            f = (lambda x: pd.to_datetime(x).astype("int64")) if k == "datetime" else (lambda x: pd.to_numeric(x, errors="coerce"))
            sim = 1 - ks_2samp(f(r).dropna(), f(s).dropna()).statistic
        else:
            rs, ss = r.astype(str).value_counts(normalize=True), s.astype(str).value_counts(normalize=True)
            sim = 1 - 0.5 * rs.sub(ss, fill_value=0).abs().sum()
        out.append({"column": c, "type": k, "similarity": sim,
                    "missing real": real[c].isna().mean(), "missing synthetic": syn[c].isna().mean()})
    return pd.DataFrame(out).sort_values("similarity")


# ---------------------------------------------------------------------------

st.title("Synthetic data generator")
st.caption("Upload a table and get back synthetic rows with the same columns, types, statistics and "
           "consistency rules, plus a report on how useful, faithful and private they are. "
           "Nothing leaves this machine.")

with st.sidebar:
    up = st.file_uploader("Table", type=["csv", "tsv", "txt", "parquet", "xlsx", "xls", "json", "jsonl"])
    if up is not None:
        name, data = up.name, up.getvalue()
    elif EXAMPLE.exists() and (st.session_state.get("example") or st.button("Use the ICU example table", key="example_btn")):
        st.session_state["example"] = True
        name, data = EXAMPLE.name, EXAMPLE.read_bytes()
    else:
        st.info("CSV, TSV, Parquet, Excel or JSON. One row per record.")
        st.stop()
    df = load(data, name)
    target = st.selectbox("Column to predict (optional)", ["(none)"] + list(df.columns),
                          help="Used to keep the link between features and this outcome, and to measure utility.")
    target = None if target == "(none)" else target
    with st.expander("Options"):
        seed = st.number_input("Seed", 0, 10_000, 0)
        rows = st.number_input("Synthetic rows (0 = same as the fitted rows)", 0, 10_000_000, 0)
        holdout = st.slider("Held out for the report", 0.0, 0.5, 0.2, 0.05,
                            help="Rows the generator never sees; utility and privacy are measured on them. "
                                 "0 fits on every row (report: fidelity only).")
        ids = st.multiselect("Identifier columns (auto-detected otherwise)", list(df.columns))
        jitter = st.multiselect("Quasi-identifiers to jitter", [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])],
                                help="Small noise (0.25 IQR) on e.g. age or height, so exact real combinations are not reused.")
        fast = st.toggle("Fast mode", help="Fewer passes: about 3x quicker, slightly lower fidelity.")
        competition = st.toggle(
            "Competition mode", disabled=target is None,
            help=f"Redraws the column to predict with less noise than the real data (temperature "
                 f"{A.COMPETITION_TEMPERATURE}), as we did for the hackathon. Models trained on the result "
                 "look more accurate than they would on real data, so leave it off for real use.")
    go = st.button("Generate", type="primary", width="stretch", key="generate")

st.subheader(f"{name}: {len(df):,} rows × {len(df.columns)} columns")
st.dataframe(df.head(50), width="stretch", height=220)

key = (name, len(df), target, seed, rows, holdout, tuple(ids), tuple(jitter), fast, competition)
if go:
    with st.status("Generating ...", expanded=True) as status:
        try:
            syn, rep = A.synthesize(df, target=target, seed=int(seed), rows=int(rows) or None, holdout=holdout,
                                    id_cols=ids, jitter_cols=jitter, corr_iters=3 if fast else 10,
                                    stat_iters=300_000 if fast else None, log=st.write,
                                    temperature=A.COMPETITION_TEMPERATURE if competition and target else 1.0)
        except Exception as exc:  # show the reason, keep the page usable
            status.update(label="Failed", state="error")
            st.exception(exc)
            st.stop()
        status.update(label=f"Done in {rep['seconds']:.0f}s", state="complete", expanded=False)
    st.session_state["result"] = (key, syn, rep)

if "result" not in st.session_state or st.session_state["result"][0] != key:
    st.info("Choose the options in the sidebar, then press **Generate**.")
    st.stop()
_, syn, rep = st.session_state["result"]

# --- scores -----------------------------------------------------------------
# Every score is shown next to what real data and shuffled columns get on the same test.
cols = st.columns(4)
if "overall" in rep:
    cols[0].metric("Overall", f"{rep['overall']:.1f} / 100",
                   help="Mean of the scores to the right. The scale does not start at 0: data with every column "
                        "shuffled (right distributions, no relationships) already scores about 65.")
    cols[0].caption(f"Real data: **{rep['overall_real']:.1f}** · shuffled columns: {rep['overall_floor']:.1f}")
if "utility" in rep:
    lo, hi = rep["utility_interval"]
    cols[1].metric("Utility", f"{rep['utility_ratio']:.2f}× real",
                   help=f"A model trained on the synthetic rows vs the same model trained on the real rows, both "
                        f"tested on held-out real rows ({rep['utility_metric']}: {rep['utility_synthetic']:.3f} vs "
                        f"{rep['utility_real']:.3f}). 1.00× is the goal. Above 1 means the synthetic data makes the "
                        "outcome look more predictable than it is, which counts against it like a shortfall.")
    cols[1].caption(f"Score {rep['utility']:.3f} · 90% range {lo:.2f}–{hi:.2f}× · "
                    f"shuffled columns: {rep['utility_floor_ratio']:.2f}×")
elif target and "privacy" in rep:
    cols[1].caption("Utility not scored: even the real data cannot predict this column.")
elif not target:
    cols[1].caption("Utility needs a column to predict (sidebar).")
basis = rep["fidelity_basis"]
cols[2].metric("Fidelity", f"{rep['fidelity']:.3f}",
               help="The hackathon's fidelity metric (distributions, rank correlations, mutual information, missing "
                    f"rates), measured against {basis}. Rows the generator never saw give the honest number; "
                    "against its own training rows it looks better than it is.")
if basis == "unseen rows":
    cols[2].caption(f"On unseen rows. Real data: **{rep['fidelity_real']:.3f}** · shuffled: "
                    f"{rep['fidelity_floor']:.3f} · on training rows: {rep['fidelity_train']:.3f}")
else:
    cols[2].caption("On the rows it learned from, which flatters it.")
if "privacy" in rep:
    groups = " · ".join(f"{n}: {g['closer']:.0%}" for n, g in rep["privacy_groups"].items())
    cols[3].metric("Privacy", f"{rep['privacy']:.3f}",
                   help="Share of synthetic rows that sit closer to a row the generator saw than to a real row it "
                        "never saw, tested on all columns and on quasi-identifiers such as age and gender; the "
                        "worse test counts. New real patients give 50% (score 1.000); copies give 100% (score 0). "
                        f"Exact copies of training rows: {rep['exact_copies']:.1%}.")
    cols[3].caption(f"Closer to training: {groups} · new real patients: 50%")
else:
    cols[3].caption("Utility and privacy need held-out rows (set *Held out for the report* above 0).")

for w in rep.get("warnings", []):
    st.warning(w, icon="⚠️")
with st.expander("How to read these scores"):
    st.markdown(
        "- **Compare with the real-data numbers, not with 100.** On these tests a fresh sample of real rows "
        "scores the *Real data* value; a synthetic table cannot honestly beat it.\n"
        "- **Shuffled columns** have perfect per-column distributions but no relationships at all. Anything "
        "close to that value is useless for analysis.\n"
        "- **Utility 1.00×** means models trained on the synthetic rows work as well as models trained on the "
        "real rows. Values above 1 are not better: they mean the outcome looks easier to predict than it is.\n"
        "- **Fidelity on unseen rows** is the honest number. Fidelity on the training rows (the hackathon's "
        "definition) rewards copying.\n"
        "- **Privacy** is a nearest-row test. It catches copying and near-copying, not every possible attack.")

c1, c2 = st.columns(2)
c1.download_button("Download CSV", to_bytes(syn, "csv"), f"{Path(name).stem}_synthetic.csv", "text/csv",
                   width="stretch", type="primary")
c2.download_button("Download Parquet", to_bytes(syn, "parquet"), f"{Path(name).stem}_synthetic.parquet",
                   width="stretch")

kinds = {c: i["kind"] for c, i in rep["columns"].items()}
t_data, t_cmp, t_rules, t_types, t_raw = st.tabs(["Synthetic data", "Compare columns", "Rules learned",
                                                   "Column types", "Report"])
with t_data:
    st.dataframe(syn.head(500), width="stretch", height=360)
    st.caption(f"{len(syn):,} synthetic rows; showing the first 500.")

with t_cmp:
    scores = column_scores(df, syn, kinds)
    left, right = st.columns([3, 2])
    with right:
        st.markdown("**Per-column similarity** (worst first)")
        st.dataframe(scores, hide_index=True, width="stretch", height=420, column_config={
            "similarity": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1),
            "missing real": st.column_config.NumberColumn(format="%.1%"),
            "missing synthetic": st.column_config.NumberColumn(format="%.1%")})
    with left:
        col = st.selectbox("Column", scores["column"].tolist() or [c for c in kinds if kinds[c] != "id"])
        tab = comparison(df, syn, col, kinds[col])
        st.altair_chart(chart(tab, kinds[col]).properties(height=360), width="stretch", theme="streamlit")
        with st.expander("As a table"):
            st.dataframe(tab.pivot(index=["bin", "value"], columns="source", values="share").reset_index(level=0, drop=True),
                         width="stretch", column_config={
                             "real": st.column_config.NumberColumn(format="%.1%"),
                             "synthetic": st.column_config.NumberColumn(format="%.1%")})

with t_rules:
    st.markdown(f"**{len(rep['rules'])} rules** hold in every real row and were enforced on the synthetic rows "
                f"({rep['rule_violations_before_repair']:.1%} of rows broke one before repair, "
                f"{rep['rule_violations']:.1%} after). Rules implied by two others are not listed.")
    if rep["rules"]:
        st.dataframe(pd.DataFrame({"rule": rep["rules"]}), hide_index=True, width="stretch", height=360)
    st.caption(f"Columns linked by a rule or recorded together move as one block during statistic "
               f"matching ({rep['swap_blocks']} blocks).")

with t_types:
    st.dataframe(pd.DataFrame([{"column": c, "detected type": i["kind"], "stored as": i["dtype"],
                                "missing": i["missing"], "rare values pooled": i.get("pooled", 0)}
                               for c, i in rep["columns"].items()]),
                 hide_index=True, width="stretch",
                 column_config={"missing": st.column_config.NumberColumn(format="%.1%")})
    st.caption("Identifier columns get fresh values. Text columns with more than 50 distinct values have values "
               f"seen fewer than {A.RARE} times pooled into '{A.OTHER}', so rare values cannot point to a person.")

with t_raw:
    st.download_button("Download report (JSON)", json.dumps(rep, indent=2, default=str),
                       f"{Path(name).stem}_synthetic.report.json", "application/json")
    st.code(A.summary(rep), language=None)
