"""Assemble the score-blind master metrics files and self-contained HTML explorer."""
import argparse
import html
import json

import numpy as np
import pandas as pd

from master_extract import manifest, split_rows
from master_inventory import ROOT, REPORT, WORK
from shared import SCENES, windows_path, write_json

AXES=["model","split","environment","horizon","category","metric","representation","probe_fit","probe"]
SECTION={"representation":"Representation quality","physical":"Physical information","predictive":"Predictive quality","retrieval":"Retrieval"}
CSS="""
:root{color:#182531;background:#f5f7fa}body{font:16px system-ui;margin:35px auto;max-width:1250px;padding:0 18px}
h1{font-size:2.1rem}h2{margin-top:42px}a{color:#095691}p{max-width:90ch}nav a{margin-right:16px}
.panel{background:white;border:1px solid #dce3e8;border-radius:8px;padding:14px 18px}
.table{overflow:auto;max-height:550px}table{font-size:14px;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #dfe6ec;text-align:left;padding:8px;white-space:nowrap}
th{position:sticky;top:0;background:#eaf1f7;cursor:pointer}th:focus{outline:2px solid #095691}
td.num{text-align:right}label{display:inline-flex;gap:6px;margin:0 12px 12px 0;align-items:center}
select{font:inherit;padding:4px 6px;max-width:520px}.muted{color:#516375}
"""
SCRIPT=r"""
function wire(root) {
 for (const th of root.querySelectorAll('th')) {
  th.tabIndex=0;
  th.title='Sort by '+th.textContent;
  const sort=()=>{
   const table=th.closest('table'), i=th.cellIndex, body=table.tBodies[0];
   const asc=th.getAttribute('aria-sort')!=='ascending';
   for(const col of table.querySelectorAll('th')) col.removeAttribute('aria-sort');
   th.setAttribute('aria-sort',asc?'ascending':'descending');
   const rows=[...body.rows];
   rows.sort((a,b)=>{
    const x=a.cells[i].textContent.trim(), y=b.cells[i].textContent.trim();
    if(x==='—'||y==='—') return x===y?0:x==='—'?1:-1;
    const cmp=!Number.isNaN(Number(x))&&!Number.isNaN(Number(y))?Number(x)-Number(y):x.localeCompare(y);
    return asc?cmp:-cmp;
   }); rows.forEach(row=>body.appendChild(row));
  };
  th.onclick=sort;
  th.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();sort();}};
 }
}
wire(document);
const data=JSON.parse(document.getElementById('metrics-data').textContent);
const format=x=>x===null?'—':Number(x).toPrecision(5);
for (const panel of document.querySelectorAll('[data-metric-section]')) {
 const [split,env,horizon,metric]=panel.querySelectorAll('select');
 const section=data.sections[panel.dataset.metricSection];
 for (const [i,key] of section.labels.entries()) {
  const option=new Option(key,i); metric.add(option);
 }
 const target=panel.querySelector('tbody');
 const refresh=()=>{
  const key=[split.value,env.value,horizon.value,metric.value].join('.');
  const records=section.groups[key]||[];
  target.replaceChildren(...records.map(row=>{
   const tr=document.createElement('tr');
   const [id,val,lo,hi,windows,episodes,samples]=row;
   const values=[data.models[id][0],data.models[id][1],format(val),format(lo),format(hi),windows,episodes,samples];
   values.forEach((v,j)=>{const cell=tr.insertCell();cell.textContent=v;if(j>0)cell.className='num';});
   return tr;
  }));
  panel.querySelector('output').textContent=records.length?records.length+' models':'This metric is defined at a different horizon or data is unavailable.';
 };
 panel.querySelectorAll('select').forEach(select=>select.onchange=refresh);
 if (panel.dataset.metricSection==='retrieval') metric.selectedIndex=section.labels.indexOf('cross_episode_top1');
 refresh();
}
"""


def column(row):
    h="mean" if row.horizon==0 else f"h{row.horizon:02d}"
    return "__".join(str(k) for k in (row.split,row.environment,h,row.metric,row.representation,row.probe_fit,row.probe) if k)


def safe(x):
    return float(x) if np.isfinite(x) else None


def gather(models, partial):
    found=[]; problems=[]; checks=[]; extras=[]
    with np.load(windows_path()) as w: tags,clear=w["tags"],w["clear"]
    expected=split_rows(tags)
    for rec in models:
        name=rec["model"]
        p=WORK/"raw"/name
        if (p/"extraction.json").is_file():
            e=json.loads((p/"extraction.json").read_text())
            assert e["onnx_sha256"]==rec["onnx_sha256"] and e["window_sha256"]==rec["window_file_sha256"]
            extras.append({"model":name,"cpu_batch64_latency_ms":e["cpu_batch64_latency_ms"],
                           "cpu_latency_threads":e["threads"],"cpu_latency_node":e["cpu_hostname"],
                           "raw_cache":str((p/"latents.npz").relative_to(ROOT))})
        if not (p/"checks.json").exists():
            problems.append((name,"Both","Evaluation","Results pending"))
            continue
        audit=json.loads((p/"checks.json").read_text())
        tab=pd.read_csv(p/"metrics.csv",keep_default_na=False,na_values={"value":[""],"ci95_low":[""],"ci95_high":[""]})
        assert len(tab)==audit["raw_rows"] and set(tab.model)=={name}
        assert set(tab.split)=={"screen","confirm"} and not tab.duplicated(AXES).any()
        assert set(tab.environment)=={"pooled",*SCENES} and set(tab.horizon)=={0,5,10,15,20,25}
        assert not np.isinf(tab.value).any()
        assert all((tab.query("split=='screen' and environment=='pooled'").n_windows==668))
        assert all((tab.query("split=='confirm' and environment=='pooled'").n_windows==664))
        rate=tab[(tab.metric.str.contains("_top[0-9]+$|accuracy$",regex=True))&tab.value.notna()]
        assert rate.value.between(0,1).all()
        assert len(tab.query("environment=='pooled' and horizon>0 and metric=='cross_episode_top1'"))==10
        for split,q in expected.items():
            t=tab.query("split==@split and environment=='pooled' and horizon>0 and metric=='cross_episode_candidate_count'")
            assert (t.value==len(q)-3).all()
        found.append(tab)
        for split,reason in audit["teacher_forcing"].items():
            if not reason.startswith("Matched"):
                problems.append((name,split,"Teacher forcing",reason))
        for split,group in tab[tab.value.isna()].groupby("split"):
            missing=sorted(set(group.metric)-{"teacher_forced_mse","teacher_forced_target_variance_nmse"})
            if missing:
                problems.append((name,split,"Undefined metrics",", ".join(missing)))
        older=ROOT/rec["archived_screen"]/"details.npz"
        same_order=None
        if older.exists():
            with np.load(older) as o:
                rows=expected["screen"]
                if {"episode","scene","clear"}<=set(o.files):
                    same_order=bool(np.array_equal(o["episode"],tags[rows,0]) and
                        np.array_equal(o["scene"],tags[rows,2]) and np.array_equal(o["clear"],clear[rows,1:]))
                    if not same_order:
                        problems.append((name,"screen","Archived window audit","Archive differs in episode order, scene or wall mask"))
        flips=[]; flip_max_margin=None
        if same_order:
            with np.load(older) as old, np.load(p/"readouts.npz") as fresh:
                if "retrieval_hits" in old.files:
                    for h in (5,10,15,20,25):
                        value=fresh[f"screen_retrieval_h{h}"]
                        mismatch=(value[:,0]==1)!=old["retrieval_hits"][:,h//5-1]
                        flips.append(int(mismatch.sum()))
                        if mismatch.any():
                            maximum=float(np.max(abs(value[mismatch,1])))
                            flip_max_margin=max(flip_max_margin or 0.,maximum)
        for check in audit["archived_comparison"]:
            checks.append({"model":name,"archive_episode_scene_wall_mask_match":same_order,
                           "cross_episode_top1_changed_hit_counts_h05_to_h25":",".join(map(str,flips)) if check["metric"]=="top1" else "",
                           "max_abs_recomputed_margin_of_changed_hits":flip_max_margin if check["metric"]=="top1" else None,**check})
    if not partial:
        assert len(found)==23, f"{len(found)} of 23 metrics files available"
    detail=pd.concat(found,ignore_index=True) if found else pd.DataFrame(columns=AXES+["value"])
    return detail,pd.DataFrame(problems,columns=["model","split","metric","reason"]),pd.DataFrame(checks),pd.DataFrame(extras)


def table(frame):
    return '<div class="table">'+frame.astype(object).where(frame.notna(),"—").to_html(index=False,border=0,escape=True)+'</div>'


def explorer_js(detail,meta):
    models=[[row.model,str(row.official_score)] for row in meta.itertuples()]
    index={row[0]:i for i,row in enumerate(models)}
    sections={}
    for section in SECTION:
        d=detail[detail.category==section]
        labels=sorted({" / ".join(str(x) for x in (r.metric,r.representation,r.probe_fit,r.probe) if x)
                      for r in d.itertuples()})
        lookup={l:i for i,l in enumerate(labels)}
        groups={}
        for r in d.itertuples():
            label=" / ".join(str(x) for x in (r.metric,r.representation,r.probe_fit,r.probe) if x)
            key=f"{r.split}.{r.environment}.{r.horizon}.{lookup[label]}"
            groups.setdefault(key,[]).append([index[r.model],safe(r.value),safe(r.ci95_low),safe(r.ci95_high),
                    int(r.n_windows),int(r.n_episodes),int(r.n_observations)])
        sections[section]={"labels":labels,"groups":groups}
    return json.dumps({"models":models,"sections":sections},allow_nan=False,separators=(",",":")).replace("<","\\u003c")


def panel(section,title):
    return f'''<section id="{section}"><h2>{title}</h2><div class="panel" data-metric-section="{section}">
<label>Split <select><option value="screen">Screening</option><option value="confirm">Confirmation</option></select></label>
<label>Environment <select><option value="pooled">Pooled</option><option value="red_wall">Red wall</option><option value="green_maze">Green maze</option></select></label>
<label>Horizon <select><option value="0">Summary</option><option>5</option><option>10</option><option>15</option><option>20</option><option>25</option></select></label>
<label>Metric <select></select></label><output class="muted"></output>
<div class="table"><table><thead><tr><th>Model</th><th>Official score</th><th>Value</th><th>95% low</th><th>95% high</th><th>Windows</th><th>Episodes</th><th>Observations</th></tr></thead><tbody></tbody></table></div>
</div></section>'''


def render(partial=False):
    models=manifest()
    detail,missing,checks,extra=gather(models,partial)
    meta=pd.DataFrame(models)
    if not extra.empty:
        meta=meta.drop(columns=[c for c in extra if c!="model"],errors="ignore").merge(extra,on="model",how="left",validate="one_to_one")
    official=meta.set_index("model").official_score
    detail.insert(1,"official_score",detail.model.map(official))
    detail["evaluation_overlaps_training"]=detail.model.eq("ref_long")
    data=detail.copy()
    data["column"]=[column(r) for r in data.itertuples()]
    assert not data.duplicated(["model","column"]).any()
    wide=data.pivot(index="model",columns="column",values="value").reset_index()
    meta.merge(wide,on="model",how="left",validate="one_to_one").to_csv(REPORT/"master_metrics.csv",index=False)
    detail.to_csv(REPORT/"detailed_metrics.csv",index=False)
    missing.to_csv(REPORT/"missing_metrics.csv",index=False)
    checks.to_csv(REPORT/"consistency_checks.csv",index=False)
    meta.to_csv(REPORT/"checkpoint_manifest.csv",index=False)
    first=meta.copy()
    for split in ("screen","confirm"):
        for metric,label in [("cross_episode_top1","retrieval"),("late_cross_episode_top1","late retrieval"),
                             ("action_ranking_top1","action Top-1")]:
            vals=detail.query("split==@split and environment=='pooled' and horizon==0 and metric==@metric").set_index("model").value
            first[f"{split} {label} (%)"]=(100*first.model.map(vals)).round(2)
    first["ONNX MiB"]=(first.onnx_bytes.astype(float)/2**20).round(2)
    columns=["model","official_score","architecture_family","seed","optimizer_updates","exported_latent_dimension",
             "screen retrieval (%)","confirm retrieval (%)","screen late retrieval (%)","confirm late retrieval (%)",
             "screen action Top-1 (%)","confirm action Top-1 (%)","screen_overlap_episodes","confirm_overlap_episodes","ONNX MiB"]
    measured=detail.model.nunique()
    unequal=checks[~checks.verified] if len(checks) else checks
    unavailable=int(detail.value.isna().sum())
    limitation=(f"{measured}/23 models have standardized metrics. {unavailable:,} metric values are unavailable. "
                f"{len(unequal)} of {len(checks)} archive comparisons exceed the audit tolerance or could not be reproduced. "
                "Differences are logged with their original metric names and retained separately.")
    if len(unequal) and set(unequal.metric)<={"top1","top1_within"}:
        margin=unequal.maximum_absolute_delta.max()
        limitation += (f" The exceptions are Top-1 retrieval. The largest environment/horizon discrepancy is "
                       f"{100*margin:.3f} percentage points. Where the archive retained per-query hits, changed hits "
                       "are audited with their recomputed cosine margin.")
    links=' · '.join(f'<a href="{url}">{text}</a>' for url,text in (
        ("master_metrics.csv","Wide CSV"),("detailed_metrics.csv","Detailed CSV"),("checkpoint_manifest.csv","Checkpoint manifest"),
        ("metric_dictionary.md","Metric dictionary"),("consistency_checks.csv","Consistency audit"),("missing_metrics.csv","Missing metrics")))
    intro=("The official scores were supplied by the user. All 23 local exports were identified by SHA-256 and "
           "checked against their archived screening identity. The latest 14 also match the prepared download copies. "
           "No independent upload digest was supplied. Reference long overlaps both entire local evaluation splits. "
           "Confirmation episodes were inspected in earlier work.")
    html_report=("<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>World model master metrics</title><style>"+CSS+"</style><h1>World model master metrics</h1>"
        "<p>"+html.escape(limitation)+"</p><p>"+html.escape(intro)+"</p><p>"+links+"</p><nav>"+
        " ".join(f'<a href="#{key}">{label}</a>' for key,label in SECTION.items())+
        ' <a href="#metadata">Official scores and metadata</a> <a href="#missing">Missing metrics</a></nav>'
        '<section id="metadata"><h2>Official scores and model metadata</h2>'+table(first[columns])+'</section>'+
        "".join(panel(k,v) for k,v in SECTION.items())+
        '<section id="missing"><h2>Missing metrics and methodological limitations</h2>'
        '<p>Blank values are unavailable or undefined. Teacher forcing uses the native model or exact legacy ONNX graph slices only after reproducing the free rollout. '
        'Geometry uses an image-derived background estimate that can contain stationary sprites. Physical probes are fitted on the development episodes. '
        'The two NMSE denominators are separate metrics. The dictionary documents these and the unchanged candidate pools.</p>'+table(missing)+
        '</section><script type="application/json" id="metrics-data">'+explorer_js(detail,meta)+'</script><script>'+SCRIPT+'</script>')
    (REPORT/"evaluation_report.html").write_text(html_report)
    summary=f"""# World model master metrics

{limitation}

{intro}

The main CSV contains 23 model rows in official-score order. The two legacy models lack matched native training checkpoint files. Their teacher forcing uses isolated transition slices of the exact exported ONNX, verified against the saved autoregressive rollout. The long CSV preserves the split, environment, horizon, representation, probe training source, probe family, sample counts and available episode-bootstrap intervals. Raw inputs and outputs are in the checkpoint manifest and the corpus artifact directory. Missing metrics are tracked separately.

- [Interactive report](evaluation_report.html)
- [Wide metrics](master_metrics.csv)
- [Detailed metrics](detailed_metrics.csv)
- [Checkpoint manifest](checkpoint_manifest.csv)
- [Metric dictionary](metric_dictionary.md)
- [Consistency audit](consistency_checks.csv)
- [Missing metrics](missing_metrics.csv)
"""
    (REPORT/"summary.md").write_text(summary)
    print(f"{measured}/23 models, {len(detail):,} metric rows, {len(wide.columns)-1:,} wide metrics",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true")
    render(p.parse_args().partial)
