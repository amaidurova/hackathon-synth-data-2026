"""Build a browser viewer for whole tables, with rule-breaking cells highlighted.

Usage: python ours/checks/make_viewer.py [OUT.html]
The page embeds real_train, so keep it local and do not share it.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import rule_audit as ra  # noqa: E402

ROOT = ra.ROOT
TABLES = [
    ("Real patients (train)", ROOT / "data/real_train.parquet"),
    ("Teammate's synthetic (seed 10)", ROOT / "ours/submissions/v3_seed10.parquet"),
    ("After extra repair (seed 10)", ROOT / "results/checks/v3fix_seed10.parquet"),
]
FRONT = ["recordid", "mortality", "Age", "Gender", "CCU", "CSRU", "SICU", "MechVentStartTime", "MechVentDuration",
         "MechVentLast8Hour", "GCS_lowest", "GCS_median", "GCS_highest", "GCS_first", "GCS_last"]
RULES = ["More than one ICU flag", "Ventilation ends after minute 2,880", "Ventilation start/duration not missing together",
         "Last-8-hours flag disagrees with end time", "Not a whole number in a whole-number column",
         "Outside the real min/max", "Order rule (lowest <= first/last/median <= highest)", "Diastolic above systolic",
         "GCS outside 3..15"]


def g(v):
    """Number as text: whole numbers without decimals, missing as 'missing'."""
    if v is None or pd.isna(v):
        return "missing"
    v = float(v)
    return f"{int(v):,}" if v == int(v) else f"{v:.2f}".rstrip("0").rstrip(".")


def bad_cells(df, real):
    """Returns ([row, column name, rule index], {row: [sentence saying what is wrong, with the values]})."""
    out, detail = [], {}
    num = ra.num

    def add(rule, mask, cols, text=None):
        idx = np.flatnonzero(np.asarray(mask, dtype=bool))
        out.extend([int(i), c, rule] for c in cols for i in idx)
        for i in idx:
            t = text(i) if text else RULES[rule]
            if t not in detail.setdefault(int(i), []):
                detail[int(i)].append(t)

    flags = df[ra.ICU].astype(float).fillna(0)
    on = lambda i: [c for c in ra.ICU if flags[c].iat[i] == 1]
    for c in ra.ICU:
        add(0, (flags.sum(axis=1) > 1) & (flags[c] == 1), [c],
            lambda i: f"In {len(on(i))} ICUs at once: {' and '.join(on(i))}. Every real patient has at most one.")
    s, d, l8 = "MechVentStartTime", "MechVentDuration", "MechVentLast8Hour"
    S, Du = num(df, s), num(df, d)
    end, flag = S + Du, df[l8].astype(float)
    add(1, end > 2880, [s, d], lambda i: f"Ventilator on at minute {g(S.iat[i])}, ran {g(Du.iat[i])} minutes, so it ends at minute "
        f"{g(end.iat[i])} (hour {end.iat[i] / 60:.0f}). No real patient goes past minute 2,880 (hour 48).")
    add(2, df[s].notna() != df[d].notna(), [s, d], lambda i: f"Ventilation start is {g(S.iat[i])} but duration is {g(Du.iat[i])}. "
        "In real patients both are filled in or both are missing.")

    def last8(i):
        if np.isnan(end.iat[i]) or np.isnan(flag.iat[i]):
            return (f"Last-8-hours flag is {'missing' if np.isnan(flag.iat[i]) else bool(flag.iat[i])} but the ventilation end time is "
                    f"{g(end.iat[i])}. In real patients both are filled in or both are missing.")
        yes, late = flag.iat[i] == 1, end.iat[i] > 2400
        return (f"Flag says {'ventilated' if yes else 'not ventilated'} in the last 8 hours (after minute 2,400), but ventilation "
                f"ended at minute {g(end.iat[i])} (hour {end.iat[i] / 60:.0f}), which is {'after' if late else 'before'} minute 2,400.")
    add(3, (end.notna() != flag.notna()) | (end.notna() & flag.notna() & ((end > 2400) != (flag == 1))), [l8], last8)
    for c in real.columns:
        if c in ("recordid", "mortality") or str(real[c].dtype) == "boolean":
            continue
        r, x = num(real, c).dropna(), num(df, c)
        if len(r) and np.all(r == np.round(r)):
            add(4, x.notna() & (x != np.round(x)), [c],
                lambda i, c=c, x=x: f"{c} = {g(x.iat[i])}. In real patients this column only has whole numbers.")
        if df is not real:
            add(5, (x < r.min() - 1e-9) | (x > r.max() + 1e-9), [c],
                lambda i, c=c, x=x, r=r: f"{c} = {g(x.iat[i])}. Real patients range from {g(r.min())} to {g(r.max())}.")
    for v in ra.blocks(df):
        lo, hi = num(df, f"{v}_lowest"), num(df, f"{v}_highest")
        for sfx in ["first", "last", "median"]:
            x = num(df, f"{v}_{sfx}")
            add(6, (x < lo - 1e-9) | (x > hi + 1e-9), [f"{v}_{sfx}"], lambda i, v=v, sfx=sfx, x=x, lo=lo, hi=hi:
                f"{v}_{sfx} = {g(x.iat[i])} is outside the patient's own lowest ({g(lo.iat[i])}) and highest ({g(hi.iat[i])}).")
    for dia, sy in ra.PRESSURE_PAIRS:
        for sfx in ra.SUFFIX:
            a, b = num(df, f"{dia}_{sfx}"), num(df, f"{sy}_{sfx}")
            add(7, a > b, [f"{dia}_{sfx}", f"{sy}_{sfx}"], lambda i, dia=dia, sy=sy, sfx=sfx, a=a, b=b:
                f"Diastolic {dia}_{sfx} = {g(a.iat[i])} is above systolic {sy}_{sfx} = {g(b.iat[i])}. Diastolic is the lower number by definition.")
    for sfx in ra.SUFFIX:
        x = num(df, f"GCS_{sfx}")
        add(8, (x < 3) | (x > 15), [f"GCS_{sfx}"], lambda i, sfx=sfx, x=x: f"GCS_{sfx} = {g(x.iat[i])}. The scale goes from 3 to 15.")
    return out, detail


def values(df, cols):
    rows = []
    for c in cols:
        x = pd.to_numeric(df[c], errors="coerce").astype(float).to_numpy()
        rows.append([None if np.isnan(v) else int(v) if v == int(v) else round(float(v), 3) for v in x])
    return [list(r) for r in zip(*rows)]


PAGE = """<!doctype html><meta charset="utf-8"><title>ICU data viewer</title>
<style>
:root{--bg:#fff;--fg:#111;--mut:#666;--line:#ddd;--head:#f3f3f3;--bad:#ffd6d6;--badfg:#8a0000;--row:#fff6f6;--acc:#0b57d0;--fix:#d7f0dd;--fixfg:#0b5a24}
@media(prefers-color-scheme:dark){:root{--bg:#161616;--fg:#eee;--mut:#aaa;--line:#3a3a3a;--head:#262626;--bad:#6b1f1f;--badfg:#ffd0d0;--row:#241a1a;--acc:#8ab4f8;--fix:#1d4a2a;--fixfg:#c9f2d3}}
body{font:13px -apple-system,sans-serif;margin:0;background:var(--bg);color:var(--fg)}
header{padding:14px 16px 8px}h1{font-size:18px;margin:0 0 8px}
.tabs button{font:inherit;padding:7px 12px;border:1px solid var(--line);background:var(--bg);color:var(--fg);border-radius:6px;cursor:pointer;margin:0 6px 6px 0}
.tabs button.on{background:var(--acc);color:var(--bg);border-color:var(--acc)}
.bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:6px 0}
select,input,.bar button{font:inherit;padding:5px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}
#info{color:var(--mut)}#sum{margin:6px 0;max-width:90ch}
.wrap{overflow:auto;height:calc(100vh - 215px);border-top:1px solid var(--line)}
table{border-collapse:separate;border-spacing:0;font-variant-numeric:tabular-nums}
th,td{border-right:1px solid var(--line);border-bottom:1px solid var(--line);padding:3px 8px;text-align:right;white-space:nowrap}
th{background:var(--head);position:sticky;top:0;z-index:2}
td:first-child,th:first-child{position:sticky;left:0;background:var(--head);z-index:1}th:first-child{z-index:3}
tr.badrow td{background:var(--row)}tr.badrow td:first-child{background:var(--head)}
td.bad{background:var(--bad)!important;color:var(--badfg);font-weight:600}td.fix{background:var(--fix)!important;color:var(--fixfg);font-weight:600}td.na{color:var(--mut)}td.why,th.why{text-align:left;white-space:normal;min-width:420px;max-width:520px;line-height:1.35}td.bad,td.fix{cursor:help}
#tip{position:fixed;display:none;z-index:9;background:var(--fg);color:var(--bg);padding:6px 10px;border-radius:6px;max-width:320px;font-size:13px;pointer-events:none}
</style>
<header><h1>ICU data viewer</h1>
<div class="tabs" id="tabs"></div><div id="sum"></div>
<div class="bar"><label>Show <select id="rule"></select></label>
<label>recordid <input id="q" size="10" placeholder="e.g. 10000007"></label>
<button id="prev">Previous</button><button id="next">Next</button><span id="info"></span></div></header>
<div class="wrap"><table id="t"></table></div><div id="tip"></div>
<script>
const D=__DATA__, PER=100;let t=1,rule="any",page=0,q="";
const $=id=>document.getElementById(id);
D.tables.forEach(T=>{T.fix=new Map();T.fixRows=new Set();(T.fixed||[]).forEach(([r,c,o])=>{T.fix.set(r+"|"+c,o);T.fixRows.add(r);(T.fixBy=T.fixBy||new Map());(T.fixBy.get(r)||T.fixBy.set(r,[]).get(r)).push(c)});T.cell=new Map();T.rowRules=new Map();T.count=D.rules.map(()=>new Set());
 T.bad.forEach(([r,c,k])=>{const key=r+"|"+c;(T.cell.get(key)||T.cell.set(key,[]).get(key)).push(k);
  (T.rowRules.get(r)||T.rowRules.set(r,new Set()).get(r)).add(k);T.count[k].add(r);});});
function tabs(){$("tabs").innerHTML="";D.tables.forEach((T,i)=>{const b=document.createElement("button");b.textContent=T.name;
 if(i===t)b.className="on";b.onclick=()=>{t=i;page=0;rule=T.fixRows.size?"fixed":(rule==="fixed"?"any":rule);draw()};$("tabs").appendChild(b)});}
function opts(){const T=D.tables[t];let h=`<option value="any">only patients that break a rule (${T.rowRules.size})</option><option value="all">all patients (${T.rows.length})</option>`;
 if(T.fixRows.size)h=`<option value="fixed">patients changed by the repair (${T.fixRows.size})</option>`+h;
 D.rules.forEach((r,k)=>{h+=`<option value="${k}">${r} (${T.count[k].size})</option>`});$("rule").innerHTML=h;$("rule").value=rule;}
function fmt(v,c){if(v===null)return"missing";if(D.bools.includes(c))return v?"True":"False";return v;}
function draw(){tabs();opts();const T=D.tables[t];
 let idx=T.rows.map((_,i)=>i);
 if(rule==="fixed")idx=idx.filter(i=>T.fixRows.has(i));else if(rule==="any")idx=idx.filter(i=>T.rowRules.has(i));else if(rule!=="all")idx=idx.filter(i=>T.count[+rule].has(i));
 if(q)idx=idx.filter(i=>String(T.rows[i][0]).includes(q));
 const pages=Math.max(1,Math.ceil(idx.length/PER));page=Math.min(page,pages-1);
 $("sum").textContent=`${T.name}: ${T.rows.length} patients, ${T.rowRules.size} break at least one rule (${(100*T.rowRules.size/T.rows.length).toFixed(1)}%). Red cells are the values that break a rule; the "What is wrong" column gives the values and the reason.`+(T.fixRows.size?` Green cells were changed by the repair in ${T.fixRows.size} patients; the second column lists each change.`:"");
 $("info").textContent=`${idx.length} patients match, page ${page+1} of ${pages}`;
 const why=i=>T.fixRows.size?(T.fixBy.get(i)||[]).map(j=>`${D.cols[j]}: ${fmt(T.fix.get(i+"|"+j),j)} → ${fmt(T.rows[i][j],j)}`).join("; "):(T.detail[i]||[]).join("<br>");
 let h="<tr>"+D.cols.map((c,j)=>`<th>${c}</th>`+(j===0?`<th class="why">${T.fixRows.size?"What the repair changed (before → after)":"What is wrong"}</th>`:"")).join("")+"</tr>";
 idx.slice(page*PER,(page+1)*PER).forEach(i=>{h+=`<tr class="${T.rowRules.has(i)?"badrow":""}">`+T.rows[i].map((v,j)=>{if(j===0)return `<td>${v}</td><td class="why">${why(i)}</td>`;
  const k=T.cell.get(i+"|"+j);if(T.fix.has(i+"|"+j))return `<td class="fix" data-tip="before: ${fmt(T.fix.get(i+"|"+j),j)}">${fmt(v,j)}</td>`;return k?`<td class="bad" data-tip="${k.map(x=>D.rules[x]).join("; ")}">${fmt(v,j)}</td>`:`<td${v===null?' class="na"':""}>${fmt(v,j)}</td>`}).join("")+"</tr>"});
 $("t").innerHTML=h;}
$("rule").onchange=e=>{rule=e.target.value;page=0;draw()};$("q").oninput=e=>{q=e.target.value.trim();page=0;draw()};
$("t").onmousemove=e=>{const c=e.target.closest("td[data-tip]"),tip=$("tip");if(!c){tip.style.display="none";return}tip.textContent=c.dataset.tip;tip.style.display="block";tip.style.left=Math.min(e.clientX+14,innerWidth-340)+"px";tip.style.top=(e.clientY+16)+"px"};$("t").onmouseleave=()=>$("tip").style.display="none";
$("prev").onclick=()=>{page=Math.max(0,page-1);draw()};$("next").onclick=()=>{page++;draw()};draw();
</script>"""


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/checks/data_viewer.html"
    real = pd.read_parquet(TABLES[0][1])
    cols = FRONT + [c for c in real.columns if c not in FRONT]
    pos = {c: i for i, c in enumerate(cols)}
    tables = []
    for name, path in TABLES:
        df = real if path == TABLES[0][1] else pd.read_parquet(path)
        cells, detail = bad_cells(df, real)
        bad = [[r, pos[c], k] for r, c, k in cells]
        tables.append(dict(name=name, rows=values(df, cols), bad=bad, detail=detail))
        if len(tables) == 3:  # cells the repair changed, with the old value
            before, after = tables[1]["rows"], tables[2]["rows"]
            tables[2]["fixed"] = [[r, j, before[r][j]] for r in range(len(after)) for j in range(len(cols))
                                  if before[r][j] != after[r][j]]
            print(f"repair changed {len(tables[2]['fixed'])} cells in {len({f[0] for f in tables[2]['fixed']})} rows")
        print(f"{name}: {len({b[0] for b in bad})} of {len(df)} rows break a rule")
    data = dict(cols=cols, rules=RULES, tables=tables,
                bools=[pos[c] for c in real.columns if str(real[c].dtype) == "boolean"])
    out.write_text(PAGE.replace("__DATA__", json.dumps(data, separators=(",", ":"))), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
