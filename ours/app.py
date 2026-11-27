"""Upload page for the general synthesizer (anysynth.py).

Run from the repo root (Streamlit is fetched on the fly; the project lockfile is untouched):
    uv run --with streamlit --with openpyxl streamlit run ours/app.py
"""
import hashlib
import importlib
import io
import json
import sys
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synth  # noqa: E402
import statmatch  # noqa: E402
import anysynth as A  # noqa: E402

# Streamlit re-runs this page on every click but keeps imported modules from its start. Reload our
# generator modules when one of their files has changed, so an edited generator is always the one used.
_stamp = tuple(Path(m.__file__).stat().st_mtime for m in (synth, statmatch, A))
if getattr(A, "_loaded_stamp", None) != _stamp:
    for _m in (synth, statmatch, A):  # dependencies first
        importlib.reload(_m)
    A._loaded_stamp = _stamp

EXAMPLE = Path(__file__).resolve().parents[1] / "data/real_train.parquet"
EXAMPLE_CACHE = Path(__file__).resolve().parent / "example_cache"  # pre-computed, shipped with the repo
LOCAL_CACHE = Path(__file__).resolve().parents[1] / "results/app_cache"  # results made on this machine

st.set_page_config(page_title="Synthetic data generator", page_icon="🧬", layout="wide")

# Categorical slots 1-2 of the reference palette (light / dark steps): real = blue, synthetic = orange.
DARK = getattr(getattr(st.context, "theme", None), "type", "light") == "dark"
REAL_C, SYN_C = ("#338ced", "#e76624") if DARK else ("#257de0", "#f47230")
TEXT_C = "#efefef" if DARK else "#191919"
SURFACE_C = "#0e1117" if DARK else "#ffffff"
# Diverging pair for "synthetic minus real": blue = weaker in synthetic, red = stronger, grey = equal.
DIV_RANGE = ["#338ced", "#383838", "#eb6263"] if DARK else ["#1b64be", "#efefef", "#ec4647"]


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


SCALE_KINDS = ["ours", "best achievable"]


def score_scale(rep):
    """One row per score: ours next to the best score a synthetic table can honestly reach on that test,
    on a 0-1 scale (overall / 100). The best is: as useful as real data (utility 1), as close to the real
    rows as a fresh sample of real rows (fidelity), and no sign of copying (privacy 1)."""
    rows = []

    def add(metric, kind, value, shown):
        rows.append(dict(metric=metric, kind=kind, value=float(value), shown=shown))

    if "overall" in rep:
        add("Overall", "ours", rep["overall"] / 100, f"{rep['overall']:.1f}")
        add("Overall", "best achievable", rep["overall_real"] / 100, f"{rep['overall_real']:.1f}")
    if "utility" in rep:
        add("Utility", "ours", rep["utility"], f"{rep['utility']:.3f}")
        add("Utility", "best achievable", 1.0, "1.000 (as useful as real data)")
    if "fidelity_real" in rep:
        add("Fidelity", "ours", rep["fidelity"], f"{rep['fidelity']:.3f}")
        add("Fidelity", "best achievable", rep["fidelity_real"],
            f"{rep['fidelity_real']:.3f} (what a fresh sample of real rows scores)")
    if "privacy" in rep:
        add("Privacy", "ours", rep["privacy"], f"{rep['privacy']:.3f}")
        add("Privacy", "best achievable", 1.0, "1.000 (no sign of copying the training rows)")
    return pd.DataFrame(rows)


def score_scale_chart(d):
    order = [m for m in ("Overall", "Utility", "Fidelity", "Privacy") if m in set(d.metric)]
    y = alt.Y("metric:N", sort=order, title=None, axis=alt.Axis(domain=False, ticks=False, labelFontSize=13,
                                                                labelPadding=10))
    x = alt.X("value:Q", scale=alt.Scale(domain=[0, 1]), title=None,
              axis=alt.Axis(values=[0, 0.25, 0.5, 0.75, 1], format=".2f", grid=False))
    color = alt.Color("kind:N", scale=alt.Scale(domain=SCALE_KINDS, range=[SYN_C, REAL_C]),
                      legend=alt.Legend(title=None, orient="top", symbolType="circle"))
    tip = [alt.Tooltip("metric:N"), alt.Tooltip("kind:N", title="table"), alt.Tooltip("shown:N", title="score")]
    track = alt.Chart(pd.DataFrame({"metric": order, "lo": 0.0, "hi": 1.0})).mark_rule(
        strokeWidth=8, opacity=0.12, color=TEXT_C, tooltip=False,  # background only: no hover box
    ).encode(y=y, x=alt.X("lo:Q", scale=alt.Scale(domain=[0, 1])), x2="hi:Q")
    refs = alt.Chart(d).transform_filter(alt.datum.kind != "ours").mark_tick(thickness=4, size=40).encode(
        y=y, x=x, color=color, tooltip=tip)
    ours = alt.Chart(d).transform_filter(alt.datum.kind == "ours")
    dot = ours.mark_point(filled=True, size=170, opacity=1, stroke=SURFACE_C, strokeWidth=2).encode(
        y=y, x=x, color=color, tooltip=tip)
    label = ours.mark_text(dy=-31, fontWeight="bold", fontSize=13, color=TEXT_C).encode(
        y=y, x=x, text="shown:N", tooltip=tip)
    return (track + refs + dot + label).properties(height=76 * len(order))


def numeric_frame(f, cols, kinds):
    """Numbers, dates (as time stamps) and true/false (as 0/1) for rank correlations."""
    out = {}
    for c in cols:
        if kinds[c] == "datetime":
            v = pd.to_datetime(f[c], errors="coerce", format="mixed")
            if getattr(v.dt, "tz", None) is not None:
                v = v.dt.tz_localize(None)
            out[c] = (v - pd.Timestamp("1970-01-01")).dt.total_seconds()  # missing dates stay missing
        elif kinds[c] == "bool":
            out[c] = f[c].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})
        else:
            out[c] = pd.to_numeric(f[c], errors="coerce")
    return pd.DataFrame(out).astype(float)


def heatmap_chart(cr, cs, show):
    cells = [dict(a=a, b=b, real=cr.loc[a, b], synthetic=cs.loc[a, b], diff=cs.loc[a, b] - cr.loc[a, b])
             for a in show for b in show if a != b]
    d = pd.DataFrame(cells).dropna()
    return alt.Chart(d).mark_rect(stroke=SURFACE_C, strokeWidth=2).encode(
        x=alt.X("a:N", sort=show, title=None, axis=alt.Axis(labelAngle=-45, labelLimit=140)),
        y=alt.Y("b:N", sort=show, title=None, axis=alt.Axis(labelLimit=140)),
        color=alt.Color("diff:Q", title="synthetic − real",
                        scale=alt.Scale(domain=[-0.5, 0, 0.5], range=DIV_RANGE, clamp=True)),
        tooltip=[alt.Tooltip("a:N", title="column"), alt.Tooltip("b:N", title="with"),
                 alt.Tooltip("real:Q", format=".2f", title="real r"),
                 alt.Tooltip("synthetic:Q", format=".2f", title="synthetic r"),
                 alt.Tooltip("diff:Q", format="+.2f", title="difference")],
    ).properties(height=max(300, 22 * len(show)))


def scatter_chart(R, S, x, y, n=1500, seed=0):
    parts = []
    for name, f, colr in (("Real", R, REAL_C), ("Synthetic", S, SYN_C)):
        pts = f[[x, y]].dropna()
        pts = pts.sample(min(n, len(pts)), random_state=seed) if len(pts) else pts
        r = f[[x, y]].corr("spearman").iloc[0, 1]
        parts.append(alt.Chart(pts).mark_circle(size=22, opacity=0.4, color=colr).encode(
            x=alt.X(f"{x}:Q", scale=alt.Scale(zero=False), title=x),
            y=alt.Y(f"{y}:Q", scale=alt.Scale(zero=False), title=y),
            tooltip=[alt.Tooltip(f"{x}:Q"), alt.Tooltip(f"{y}:Q")],
        ).properties(title=f"{name} (rank correlation {r:.2f})", height=340))
    return alt.hconcat(*parts).resolve_scale(x="shared", y="shared")


UNSEEN_C = "#9fc6f2" if not DARK else "#1f5c9e"  # lighter blue: real rows the generator learned from


def map_chart(v):
    pts = pd.DataFrame([dict(x=x, y=y, source="real (unseen rows)") for x, y in v["real"]]
                       + [dict(x=x, y=y, source="synthetic") for x, y in v["synthetic"]])
    return alt.Chart(pts).mark_circle(size=26, opacity=0.45).encode(
        x=alt.X("x:Q", title="direction 1", axis=alt.Axis(labels=False, ticks=False, grid=False)),
        y=alt.Y("y:Q", title="direction 2", axis=alt.Axis(labels=False, ticks=False, grid=False)),
        color=alt.Color("source:N", scale=alt.Scale(domain=["real (unseen rows)", "synthetic"], range=[REAL_C, SYN_C]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("source:N")]).properties(height=360)


def telling_chart(rows):
    d = pd.DataFrame(rows)
    return alt.Chart(d).mark_bar(color=SYN_C).encode(
        x=alt.X("share:Q", title="share of the classifier's evidence", axis=alt.Axis(format=".0%", tickCount=4)),
        y=alt.Y("column:N", sort="-x", title=None),
        tooltip=[alt.Tooltip("column:N"), alt.Tooltip("share:Q", format=".0%")]).properties(height=28 * len(d) + 20)


def distance_chart(v):
    hi = float(np.percentile(v["real"] + v["synthetic"], 99))
    edges = np.linspace(0, hi, 31)
    rows = []
    for name, vals in (("real (unseen rows)", v["real"]), ("synthetic", v["synthetic"])):
        h = np.histogram(np.clip(vals, 0, hi), edges)[0]
        rows += [dict(source=name, x=(a + b) / 2, share=c / max(h.sum(), 1)) for a, b, c in zip(edges[:-1], edges[1:], h)]
    d = pd.DataFrame(rows)
    return alt.Chart(d).mark_area(opacity=0.35, interpolate="step").encode(
        x=alt.X("x:Q", title="distance to the closest training row (0 = identical)"),
        y=alt.Y("share:Q", title="share of rows", axis=alt.Axis(format="%"), stack=None),
        color=alt.Color("source:N", scale=alt.Scale(domain=["real (unseen rows)", "synthetic"], range=[REAL_C, SYN_C]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("source:N"), alt.Tooltip("x:Q", format=".3f", title="distance"),
                 alt.Tooltip("share:Q", format=".1%")]).properties(height=300)


def subgroup_chart(rows, column, outcome):
    names = ["real (fitted rows)", "real (unseen rows)", "synthetic"]
    mine = sorted((r for r in rows if r["column"] == column), key=lambda r: r.get("order", 0))
    d = pd.DataFrame([dict(group=r["group"], source=n, value=r[n], n=r[f"n {n}"]) for r in mine for n in names])
    return alt.Chart(d).mark_bar().encode(
        x=alt.X("group:N", title=column, sort=[r["group"] for r in mine], axis=alt.Axis(labelAngle=0, labelLimit=160)),
        xOffset=alt.XOffset("source:N", sort=names),
        y=alt.Y("value:Q", title=outcome, axis=alt.Axis(format="%" if outcome.startswith("share") else "")),
        color=alt.Color("source:N", sort=names, scale=alt.Scale(domain=names, range=[UNSEEN_C, REAL_C, SYN_C]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("group:N"), alt.Tooltip("source:N"), alt.Tooltip("value:Q", format=".3f"),
                 alt.Tooltip("n:Q", title="rows")]).properties(height=280)


def verdict(level, text):
    icon = {"good": "✅", "mixed": "⚠️", "bad": "❌"}[level]
    return f"{icon} {text}"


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
    data_hash = hashlib.sha256(data).hexdigest()
    choices = ["(none)"] + list(df.columns)
    preset = choices.index("mortality") if name == EXAMPLE.name and "mortality" in choices else 0
    target = st.selectbox("Column to predict (optional)", choices, index=preset,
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
        refresh = st.toggle("Ignore saved results", help="Every finished result is saved. The same file with the "
                            "same settings then loads instantly instead of running again. Turn this on to run "
                            "again anyway.")
    go = st.button("Generate", type="primary", width="stretch", key="generate")

st.subheader(f"{name}: {len(df):,} rows × {len(df.columns)} columns")
st.dataframe(df.head(50), width="stretch", height=220)

key = (data_hash, target, seed, rows, holdout, tuple(ids), tuple(jitter), fast, competition)
if go:
    with st.status("Generating ...", expanded=True) as status:
        bar = st.progress(0.0, text="Starting ...")
        started = time.time()

        def on_progress(frac, label):
            frac = min(max(frac, 0.0), 1.0)
            spent = time.time() - started
            left = f" · about {spent / frac * (1 - frac):.0f}s left" if 0.05 < frac < 1 else ""
            bar.progress(frac, text=f"{label} · {frac:.0%}{left}")

        try:
            syn, rep, saved = A.cached_synthesize(
                df, data_hash, target=target, seed=seed, rows=rows or None, holdout=holdout, id_cols=ids,
                jitter_cols=jitter, corr_iters=3 if fast else 10, stat_iters=300_000 if fast else None,
                temperature=A.COMPETITION_TEMPERATURE if competition and target else 1.0,
                cache_dirs=[EXAMPLE_CACHE, LOCAL_CACHE], write_dir=LOCAL_CACHE, refresh=refresh, log=st.write,
                progress=on_progress)
        except Exception as exc:  # show the reason, keep the page usable
            status.update(label="Failed", state="error")
            st.exception(exc)
            st.stop()
        if saved:
            status.update(label=f"Loaded a saved result (made {rep.get('saved_at', 'earlier')}, it took "
                                f"{rep['seconds']:.0f}s then)", state="complete", expanded=False)
        else:
            status.update(label=f"Done in {rep['seconds']:.0f}s. Saved: the same settings load instantly next time.",
                          state="complete", expanded=False)
    st.session_state["result"] = (key, syn, rep)

if "result" not in st.session_state or st.session_state["result"][0] != key:
    st.info("Choose the options in the sidebar, then press **Generate**.")
    st.stop()
_, syn, rep = st.session_state["result"]

# --- scores -----------------------------------------------------------------
# Every score is shown next to what real data gets on the same test.
cols = st.columns(4)
if "overall" in rep:
    cols[0].metric("Overall", f"{rep['overall']:.1f} / 100",
                   help="Mean of the scores to the right. Compare it with the best achievable value, not with 100: "
                        "a synthetic table that is as useful as real data, as close to the real rows as a fresh "
                        "sample of real rows, and shows no sign of copying.")
    cols[0].caption(f"Best achievable: **{rep['overall_real']:.1f}**")
if "utility" in rep:
    lo, hi = rep["utility_interval"]
    cols[1].metric("Utility", f"{rep['utility']:.3f}",
                   help=f"The same model is trained once on the synthetic rows and once on the real rows, and both "
                        f"are tested on real rows the generator never saw ({rep['utility_metric']}: "
                        f"{rep['utility_synthetic']:.3f} vs {rep['utility_real']:.3f}). 100% of the real-data model "
                        "scores 1.000. Above 100% means the synthetic data makes the outcome look more predictable "
                        "than it is, so it counts against the score like a shortfall.")
    cols[1].caption(f"A model trained on this data performs at **{rep['utility_ratio']:.0%}** of one trained on real "
                    f"data (could be {lo:.0%}–{hi:.0%})")
elif target and "privacy" in rep:
    cols[1].caption("Utility not scored: even the real data cannot predict this column.")
elif not target:
    cols[1].caption("Utility needs a column to predict (sidebar).")
basis = rep["fidelity_basis"]
cols[2].metric("Fidelity", f"{rep['fidelity']:.3f}",
               help="The hackathon's fidelity metric (distributions, rank correlations, mutual information, missing "
                    f"rates), measured against {basis}. Rows the generator never saw give the honest number. Against "
                    f"the rows it learned from it would read {rep['fidelity_train']:.3f}, which flatters it.")
if basis == "unseen rows":
    cols[2].caption(f"On rows the generator never saw · best achievable: **{rep['fidelity_real']:.3f}** "
                    "(a fresh sample of real rows)")
else:
    cols[2].caption("On the rows it learned from, which flatters it.")
if "privacy" in rep:
    groups = " · ".join(f"{n}: {g['closer']:.0%}" for n, g in rep["privacy_groups"].items())
    cols[3].metric("Privacy", f"{rep['privacy']:.3f}",
                   help="Do the synthetic rows copy, or sit unusually close to, the real rows the generator learned "
                        "from? For each synthetic row we check whether it is closer to a training row than to a real "
                        "row the generator never saw, on all columns and on quasi-identifiers such as age and "
                        "gender (the worse test counts). 50% means no sign of copying (score 1.000); the closer to "
                        "100%, the more the synthetic rows resemble the training rows (score towards 0). This test "
                        "catches copying and near-copying; it does not prove the data is anonymous against every "
                        f"attack. Exact copies of training rows: {rep['exact_copies']:.1%}.")
    cols[3].caption(f"Rows closer to the training rows: {groups} (50% = no sign of copying)")
else:
    cols[3].caption("Utility and privacy need held-out rows (set *Held out for the report* above 0).")

scale = score_scale(rep)
if len(scale):
    st.altair_chart(score_scale_chart(scale), width="stretch", theme="streamlit")
    st.caption("**How to read it:** each row is one score from 0 to 1 (overall divided by 100). The orange dot is "
               "the synthetic data; the blue tick is the best score a synthetic table can honestly reach on that "
               "test: as useful as real data, as close to the real rows as a fresh sample of real rows, and no sign "
               "of copying. The closer the dot is to the tick, the better. Hover for the values.")
    with st.expander("As a table"):
        order = [m for m in ("Overall", "Utility", "Fidelity", "Privacy") if m in set(scale.metric)]
        st.dataframe(scale.pivot(index="metric", columns="kind", values="shown")
                     .reindex(index=order, columns=[k for k in SCALE_KINDS if k in set(scale.kind)]), width="stretch")
for w in rep.get("warnings", []):
    st.warning(w, icon="⚠️")
if "fidelity_real" in rep and rep["fidelity_real"] - rep.get("fidelity_floor", 0) < 0.1:
    st.info("Most of the information in this table sits in the individual columns rather than in the links "
            "between them, so fidelity here mainly checks the distribution of each column.", icon="ℹ️")
with st.expander("How to read these scores"):
    st.markdown(
        "- **Compare with the *best achievable* values, not with 100.** They are the most a synthetic table can "
        "honestly score on these tests: as useful as real data, as close to the real rows as a fresh sample of "
        "real rows, and no sign of copying.\n"
        "- **Utility 1.000** means a model trained on the synthetic rows performs exactly as well (100%) as one "
        "trained on the real rows. Performing above 100% is not better: it means the outcome looks easier to "
        "predict than it is, so it lowers the score just like performing below 100%.\n"
        "- **Fidelity on unseen rows** is the honest number. Fidelity on the training rows (the hackathon's "
        "definition) rewards copying.\n"
        "- **Privacy 1.000 means no sign of copying**, not that the data is anonymous. The nearest-row test checks "
        "whether synthetic rows copy or sit unusually close to the real rows the generator learned from. It does "
        "not cover every possible attack. (Real records themselves offer no privacy at all, which is why the "
        "reference is called *best achievable*, not *real data*.)")

c1, c2 = st.columns(2)
c1.download_button("Download CSV", to_bytes(syn, "csv"), f"{Path(name).stem}_synthetic.csv", "text/csv",
                   width="stretch", type="primary")
c2.download_button("Download Parquet", to_bytes(syn, "parquet"), f"{Path(name).stem}_synthetic.parquet",
                   width="stretch")

kinds = {c: i["kind"] for c, i in rep["columns"].items()}
t_valid, t_data, t_cmp, t_rel, t_rules, t_types, t_raw = st.tabs(
    ["Is it valid?", "Synthetic data", "Compare columns", "Relationships", "Rules learned", "Column types", "Report"])
with t_valid:
    v = rep.get("validity")
    if not v:
        st.info("These checks need held-out rows (set *Held out for the report* above 0) and a fresh run.")
    else:
        st.markdown("Three checks the generator was **never tuned on**, all against real rows it never saw. "
                    "The scores above can be raised by optimising them; these cannot, so they are the evidence "
                    "that the synthetic data is valid, not just well scored.")
        c, d, sg = v["classifier"], v["distances"], v.get("subgroups")
        auc = c["auc"]
        lvl = "good" if auc < 0.6 else "mixed" if auc < 0.75 else "bad"
        ratio = d["median_synthetic"] / max(d["median_real"], 1e-12)
        copy_ok = ratio >= 0.9 and d["share_closer_than_real_p5"] <= 0.1 and rep.get("exact_copies", 0) == 0
        k1, k2, k3 = st.columns(3)
        k1.metric("Can a model tell them apart?", f"AUC {auc:.2f}",
                  help="A classifier is trained to separate synthetic rows from real rows the generator never saw "
                       "(5-fold cross-validation). 0.50 = no better than a coin toss, 1.00 = always right.")
        k1.caption(verdict(lvl, {"good": "Hard to tell apart", "mixed": "Some differences a model can pick up",
                                 "bad": "Easy to tell apart"}[lvl]) + f" · two real samples: {c['auc_reference']:.2f}")
        k2.metric("Copies of real patients?", f"{rep.get('exact_copies', 0):.0%} exact copies",
                  help="Distance from each row to its closest training row, for synthetic rows and for real rows "
                       "the generator never saw. A generator that memorises puts its rows much closer.")
        k2.caption(verdict("good" if copy_ok else "mixed",
                           f"As far from the training rows as unseen real rows (median {d['median_synthetic']:.3f} vs "
                           f"{d['median_real']:.3f})" if copy_ok else
                           f"Closer to the training rows than unseen real rows (median {d['median_synthetic']:.3f} vs "
                           f"{d['median_real']:.3f})"))
        if sg and sg.get("gap_synthetic") is not None:
            ok = sg["gap_synthetic"] <= 1.5 * sg["gap_real"] + 0.005
            k3.metric("Outcome by subgroup", f"±{sg['gap_synthetic']:.3f}",
                      help=f"Average gap between synthetic and unseen real rows in the {sg['outcome']} per subgroup. "
                           "The gap between two sets of real rows (fitted vs unseen) shows how much is just chance.")
            k3.caption(verdict("good" if ok else "mixed",
                               (f"Within sampling noise (two real samples differ by ±{sg['gap_real']:.3f})" if ok else
                                f"Larger than sampling noise (±{sg['gap_real']:.3f} between two real samples)")))
        else:
            k3.caption("Outcome by subgroup needs a yes/no or numeric column to predict.")

        st.divider()
        st.markdown("#### 1 · Can a model tell synthetic rows from real ones?")
        left, right = st.columns([3, 2])
        with left:
            st.altair_chart(map_chart(v["map"]), width="stretch", theme="streamlit")
            st.caption("Each dot is one row, placed by all its columns at once (a 2D summary). Overlapping clouds "
                       "mean the synthetic rows occupy the same space as real ones; a separate orange cluster would "
                       "be rows unlike any real patient.")
        with right:
            st.markdown(f"Classifier AUC **{auc:.2f}** on {c['rows']:,} rows of each (two samples of real rows: "
                        f"**{c['auc_reference']:.2f}**). Columns that give the synthetic rows away most:")
            st.altair_chart(telling_chart(c["telling_columns"]), width="stretch", theme="streamlit")
            st.caption("These are where to look first if the AUC is above 0.5.")
        st.markdown("#### 2 · Did it copy or memorise real patients?")
        st.altair_chart(distance_chart(d), width="stretch", theme="streamlit")
        st.caption(f"Distance from each row to its closest training row, as the mean difference per column. "
                   f"Synthetic rows (orange) sit as far from the training rows as real rows the generator never saw "
                   f"(blue) when the two curves overlap; memorised rows would pile up near 0. "
                   f"{d['share_closer_than_real_p5']:.1%} of synthetic rows are closer than the closest 5% of unseen "
                   f"real rows (about 5% is expected).")
        if sg and sg["rows"]:
            st.markdown(f"#### 3 · Is the link to the outcome kept? ({sg['outcome']} by subgroup)")
            cols_sg = list(dict.fromkeys(r["column"] for r in sg["rows"]))
            pick = st.radio("Subgroups", cols_sg, horizontal=True, label_visibility="collapsed")
            st.altair_chart(subgroup_chart(sg["rows"], pick, sg["outcome"]), width="stretch", theme="streamlit")
            st.caption("The four groupings most linked to the outcome in the real data. Light blue and blue are two "
                       "sets of real rows, so their difference is what chance alone does; orange should fall within "
                       "that range. Hover a bar for the number of rows.")
            if rep.get("temperature") is not None and rep["temperature"] < 1:
                st.warning("Competition mode is on: the outcome is redrawn with less noise than the real data, so "
                           "subgroup gaps are expected to be exaggerated here.", icon="⚠️")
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

with t_rel:
    numc = [c for c in kinds if kinds[c] in ("numeric", "bool", "datetime")]
    if len(numc) < 2:
        st.info("Relationships need at least two number, date or true/false columns.")
    else:
        R, Sy = numeric_frame(df, numc, kinds), numeric_frame(syn, numc, kinds)
        cr, cs = R.corr("spearman"), Sy.corr("spearman")
        off = ~np.eye(len(numc), dtype=bool)
        gap = float(np.nanmean(np.abs((cs - cr).to_numpy())[off]))
        st.markdown("Synthetic data is only useful if columns stay linked the way they are in reality, for example "
                    "older patients having higher blood pressure. This tab checks those links: the heatmap for every "
                    "pair at once, the scatter for one pair in detail.")
        st.markdown(f"#### Heatmap: which links changed\n"
                    f"On average a link differs by **{gap:.3f}** between synthetic and real data, on a scale from "
                    f"−1 to 1 (0 = identical; below 0.05 is very close).")
        with st.expander("What is this heatmap and how do I use it?"):
            st.markdown(
                "- **One square per pair of columns.** The colour compares how strongly the two columns move "
                "together in the synthetic data with the real data.\n"
                "- **Strength is the rank correlation**, from −1 to 1: how consistently one column goes up (1) or "
                "down (−1) when the other goes up. 0 means no link.\n"
                "- **Grey:** the same strength as in the real data. **Blue:** the link is weaker in the synthetic "
                "data. **Red:** stronger. The deeper the colour, the bigger the difference (±0.5 or more is the "
                "deepest).\n"
                "- **How to use it:** pick the columns that matter for your analysis in the box below, look for "
                "deeply coloured squares, and hover one for the exact values. The table under the heatmap lists the "
                "biggest differences; check those pairs in the scatter plot further down.")
        strength = cr.abs().where(off).sum().sort_values(ascending=False)
        show = st.multiselect("Columns in the heatmap (default: the 20 most connected)", numc,
                              default=strength.index[:20].tolist())
        if len(show) >= 2:
            st.altair_chart(heatmap_chart(cr, cs, show), width="stretch", theme="streamlit")
            st.caption("Grey: same strength as in the real data · blue: weaker in the synthetic data · red: "
                       "stronger. Hover a square for the exact values.")
            pairs = pd.DataFrame([dict(column=a, **{"with": b}, real=cr.loc[a, b], synthetic=cs.loc[a, b])
                                  for i, a in enumerate(show) for b in show[i + 1:]])
            pairs["difference"] = pairs.synthetic - pairs.real
            with st.expander("Largest differences as a table"):
                st.dataframe(pairs.reindex(pairs.difference.abs().sort_values(ascending=False).index).head(25),
                             hide_index=True, width="stretch",
                             column_config={k: st.column_config.NumberColumn(format="%.2f")
                                            for k in ("real", "synthetic", "difference")})
        st.divider()
        cont = [c for c in numc if R[c].nunique() > 10]
        if len(cont) >= 2:
            st.markdown("#### Scatter: one pair of columns in detail")
            with st.expander("What is this scatter plot and how do I use it?"):
                st.markdown(
                    "- **Each dot is one row** (a patient). Left: real data. Right: synthetic data. Both use the "
                    "same axes, so the two clouds can be compared directly.\n"
                    "- **Similar clouds** mean the relationship between the two columns survived, including curved "
                    "patterns, clusters and outliers that a single correlation number in the heatmap cannot show.\n"
                    "- **How to use it:** it opens on the most strongly linked pair. Choose any two columns, for "
                    "example a pair the heatmap shows in blue or red. The title of each plot gives its rank "
                    "correlation.")
            sub = cr.loc[cont, cont].abs().where(~np.eye(len(cont), dtype=bool))
            a0, b0 = np.unravel_index(np.nanargmax(sub.to_numpy()), sub.shape)  # strongest real pair first
            c1, c2 = st.columns(2)
            x = c1.selectbox("Horizontal axis", cont, index=int(a0))
            y = c2.selectbox("Vertical axis", cont, index=int(b0))
            if x != y:
                st.altair_chart(scatter_chart(R, Sy, x, y), width="stretch", theme="streamlit")
                st.caption("Up to 1,500 random rows from each table. Matching shapes mean the relationship between "
                           "the two columns survived.")

with t_rules:
    st.markdown("Rules that hold in **every** real row and would rarely hold by chance are learned from the data "
                "and enforced on the synthetic rows. A table with one value per concept (age, BMI, glucose) has "
                "few order rules; category rules are more common there.")
    crules = rep.get("category_rules", [])
    left, right = st.columns(2)
    with left:
        st.markdown(f"**Order rules (A ≤ B): {len(rep['rules'])}**  \n"
                    f"Rows breaking one: {rep['rule_violations_before_repair']:.1%} before repair, "
                    f"{rep['rule_violations']:.1%} after")
        if rep["rules"]:
            st.dataframe(pd.DataFrame({"rule": rep["rules"]}), hide_index=True, width="stretch", height=320)
        st.caption("For example lowest ≤ highest, or admission ≤ discharge. Rules implied by two others are "
                   f"not listed. Linked columns move as one block during statistic matching ({rep['swap_blocks']} "
                   "blocks).")
    with right:
        st.markdown(f"**Category rules: {len(crules)}**  \n"
                    f"Rows breaking one: {rep.get('category_violations_before_repair', 0):.1%} before repair, "
                    f"{rep.get('category_violations', 0):.1%} after")
        if crules:
            st.dataframe(pd.DataFrame({"rule": crules}), hide_index=True, width="stretch", height=320)
        st.caption("For example *if work_type = children then ever_married = No*, or *... then age ≤ 16*. "
                   "A number outside the real range of its group is moved to the edge of that range.")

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
