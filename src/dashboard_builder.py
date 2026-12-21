"""Build a self-contained HTML dashboard from the notebook's results.

Usage (new notebook cell, after sections 1-11 have run):

    from dashboard_builder import build_dashboard
    path = build_dashboard(
        events=events, features=features, results_df=results_df,
        ablation_df=ablation_df, inspection=inspection, delay_df=delay_df,
        thresholds=thresholds, test_df=test_df, val_df=val_df, train_df=train_df,
        out_path="dashboard.html", open_browser=True,
    )
"""
import json
import webbrowser
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


def _clean(obj):
    """Make DataFrame-derived values JSON safe (NaN -> None, numpy -> python)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else round(float(obj), 4)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d %H:%M:%S")
    if obj is pd.NaT or obj is pd.NA:
        return None
    return obj


def _records(df, cols=None):
    d = df if cols is None else df[cols]
    return _clean(d.astype(object).where(d.notna(), None).to_dict("records"))


def _user_graph(features, user, tail=18, seed=42):
    """Per-user identity-device-application graph with precomputed layout."""
    rows = features[features["user"] == user].tail(tail)
    G = nx.DiGraph()
    ukey = f"USER:{user}"
    G.add_node(ukey, kind="user", label=user, bad=False)
    edge_info = {}

    def add_edge(a, b, rel, bad):
        k = (a, b, rel)
        e = edge_info.setdefault(k, {"source": a, "target": b, "rel": rel, "count": 0, "bad": False})
        e["count"] += 1
        e["bad"] = e["bad"] or bad

    for r in rows.itertuples():
        dev, app = f"DEVICE:{r.device}", f"APP:{r.application}"
        bad = int(r.label) == 1
        for n, kind, lab in ((dev, "device", r.device), (app, "application", r.application)):
            if n not in G:
                G.add_node(n, kind=kind, label=lab, bad=False)
        if bad:
            G.nodes[app]["bad"] = True
        add_edge(ukey, dev, "uses_device", False)
        add_edge(ukey, app, "authenticates_to", bad)
        if r.previous_application != "START":
            prev = f"APP:{r.previous_application}"
            if prev not in G:
                G.add_node(prev, kind="application", label=r.previous_application, bad=False)
            add_edge(prev, app, "transition", bad)

    for e in edge_info.values():
        G.add_edge(e["source"], e["target"])
    pos = nx.spring_layout(G, seed=seed, k=0.9)
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    span_x = (max(xs) - min(xs)) or 1
    span_y = (max(ys) - min(ys)) or 1
    nodes = []
    for n, d in G.nodes(data=True):
        nodes.append({
            "id": n, "kind": d["kind"], "label": d["label"], "bad": d["bad"],
            "x": round((pos[n][0] - min(xs)) / span_x, 4),
            "y": round((pos[n][1] - min(ys)) / span_y, 4),
        })
    return {"nodes": nodes, "edges": list(edge_info.values())}


def build_dashboard(events, features, results_df, ablation_df, inspection, delay_df,
                    thresholds, test_df=None, val_df=None, train_df=None,
                    out_path="dashboard.html", open_browser=True, max_graph_users=12):
    # ---- KPIs ----
    kpis = {
        "events": int(len(events)),
        "positives": int(events["label"].sum()),
        "users": int(events["user"].nunique()),
        "days": int(events["day"].nunique()),
        "episodes": int(events["episode_id"].dropna().nunique()),
        "best_detector": str(results_df["F1"].idxmax()),
        "best_f1": float(results_df["F1"].max()),
    }
    splits = []
    for name, df in (("Train", train_df), ("Validation", val_df), ("Test", test_df)):
        if df is not None:
            splits.append({"split": name, "rows": int(len(df)), "positives": int(df["label"].sum())})

    # ---- tables ----
    detectors = _records(results_df.reset_index())
    ablation = _records(ablation_df.reset_index())
    episodes = _records(delay_df) if delay_df is not None and len(delay_df) else []
    thr = {k: round(float(v), 4) for k, v in thresholds.items()}

    insp = inspection.copy()
    insp["timestamp"] = pd.to_datetime(insp["timestamp"])
    cols = ["timestamp", "user", "role", "device", "application", "scenario", "episode_id",
            "label", "risk_score", "prediction"]
    top_risk = _records(insp.sort_values("risk_score", ascending=False).head(25), cols)
    fps = _records(insp[(insp.label == 0) & (insp.prediction == 1)].head(25), cols)
    fns = _records(insp[(insp.label == 1) & (insp.prediction == 0)].head(25), cols)

    # ---- charts ----
    per_day = events.groupby("day").agg(total=("label", "size"), attacks=("label", "sum")).reset_index()
    app_counts = events["application"].value_counts()
    role_counts = events.drop_duplicates("user")["role"].value_counts()
    scen = events[events.label == 1]["scenario"].value_counts()

    bins = np.linspace(0, 1, 21)
    neg = np.histogram(insp.loc[insp.label == 0, "risk_score"], bins=bins)[0]
    pos = np.histogram(insp.loc[insp.label == 1, "risk_score"], bins=bins)[0]
    hist = {"labels": [f"{bins[i]:.2f}-{bins[i+1]:.2f}" for i in range(len(bins) - 1)],
            "normal": neg.tolist(), "attack": pos.tolist()}

    # ---- graphs: attacked users first, then a few normal users ----
    attacked = list(events.loc[events.label == 1, "user"].drop_duplicates())
    others = [u for u in events["user"].drop_duplicates() if u not in attacked]
    graph_users = (attacked + others)[:max_graph_users]
    graphs = {u: _user_graph(features, u) for u in graph_users}
    user_meta = {u: {"role": str(events.loc[events.user == u, "role"].iloc[0]),
                     "attacked": u in attacked} for u in graph_users}

    payload = _clean({
        "kpis": kpis, "splits": splits, "detectors": detectors, "ablation": ablation,
        "episodes": episodes, "thresholds": thr, "top_risk": top_risk, "fps": fps, "fns": fns,
        "per_day": per_day.to_dict("list"),
        "apps": {"labels": app_counts.index.tolist(), "values": app_counts.tolist()},
        "roles": {"labels": role_counts.index.tolist(), "values": role_counts.tolist()},
        "scenarios": {"labels": scen.index.tolist(), "values": scen.tolist()},
        "hist": hist, "graphs": graphs, "user_meta": user_meta,
        "generated": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
    })

    html = _TEMPLATE.replace("__DATA__", json.dumps(payload))
    out = Path(out_path).resolve()
    out.write_text(html, encoding="utf-8")
    if open_browser:
        webbrowser.open(out.as_uri())
    return out


_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Identity Compromise Dashboard</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
:root{--bg:#f5f6f8;--card:#fff;--text:#1d2330;--muted:#6b7280;--line:#e5e7eb;--accent:#2563eb;--bad:#dc2626;--ok:#16a34a;--user:#7fb3d5;--dev:#82e0aa;--app:#f7dc6f}
@media(prefers-color-scheme:dark){:root{--bg:#0f1319;--card:#181e27;--text:#e6e9ef;--muted:#9aa3b2;--line:#2a3340;--accent:#60a5fa;--bad:#f87171;--ok:#4ade80}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,Segoe UI,sans-serif}
header{padding:20px 24px 4px}h1{margin:0;font-size:20px}.sub{color:var(--muted);font-size:12px}
.wrap{padding:12px 24px 40px;max-width:1400px;margin:auto}
.grid{display:grid;gap:14px}.kpis{grid-template-columns:repeat(auto-fit,minmax(160px,1fr))}
.two{grid-template-columns:repeat(auto-fit,minmax(420px,1fr))}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.card h2{margin:0 0 10px;font-size:13px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
.kpi .v{font-size:26px;font-weight:650}.kpi .l{color:var(--muted);font-size:12px}
table{width:100%;border-collapse:collapse;font-size:12.5px}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--muted);font-weight:600}.scroll{overflow-x:auto;max-height:340px;overflow-y:auto}
.tag{padding:1px 7px;border-radius:99px;font-size:11px}.t1{background:#fee2e2;color:#991b1b}.t0{background:#dcfce7;color:#166534}
.note{background:#fffbeb;color:#92400e;border:1px solid #fde68a;border-radius:8px;padding:10px 12px;font-size:12.5px;margin:10px 0 14px}
@media(prefers-color-scheme:dark){.note{background:#2b2410;color:#fcd34d;border-color:#5b4a14}}
select{background:var(--card);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:5px 8px}
.legend span{display:inline-flex;align-items:center;margin-right:12px;font-size:12px;color:var(--muted)}
.legend i{width:10px;height:10px;border-radius:50%;display:inline-block;margin-right:5px}
canvas{max-height:260px}
#gsvg{width:100%;height:480px}.best{background:rgba(37,99,235,.08)}
.tabs button{background:none;border:0;border-bottom:2px solid transparent;color:var(--muted);padding:6px 10px;cursor:pointer;font:inherit}
.tabs button.on{color:var(--text);border-color:var(--accent)}
</style></head><body>
<header><h1>Context-Aware Temporal Graph Detection &mdash; Dashboard</h1>
<div class="sub">Synthetic enterprise experiment &middot; generated <span id="gen"></span></div></header>
<div class="wrap">
<div class="note">Results come from a small simulated dataset with very few positive events. They show the pipeline runs; they are not evidence of real-world detection performance.</div>
<div class="grid kpis" id="kpis"></div>

<div class="grid two" style="margin-top:14px">
 <div class="card"><h2>Detector comparison (test period)</h2><canvas id="cDet"></canvas></div>
 <div class="card"><h2>Detector metrics</h2><div class="scroll"><table id="tDet"></table></div>
  <h2 style="margin-top:14px">Ablation: context features</h2><div class="scroll"><table id="tAbl"></table></div></div>
</div>

<div class="card" style="margin-top:14px">
 <h2>Identity &ndash; device &ndash; application graph</h2>
 <div style="display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-bottom:8px">
  <label>User <select id="gUser"></select></label><span id="gMeta" class="sub"></span>
  <div class="legend"><span><i style="background:var(--user)"></i>user</span><span><i style="background:var(--dev)"></i>device</span><span><i style="background:var(--app)"></i>application</span><span><i style="background:var(--bad)"></i>attack-linked</span></div>
 </div>
 <svg id="gsvg" viewBox="0 0 900 480"></svg>
 <div class="sub">Solid lines: authentication to an application. Dashed: previous&rarr;next application transition. Hover a node/edge for details.</div>
</div>

<div class="grid two" style="margin-top:14px">
 <div class="card"><h2>Events per day (attacks highlighted)</h2><canvas id="cDay"></canvas></div>
 <div class="card"><h2>Test risk scores (context-aware model)</h2><canvas id="cHist"></canvas></div>
 <div class="card"><h2>Events by application</h2><canvas id="cApp"></canvas></div>
 <div class="card"><h2>Users by role &amp; attack scenarios</h2><canvas id="cRole"></canvas>
  <div class="sub" id="scenTxt" style="margin-top:6px"></div></div>
</div>

<div class="grid two" style="margin-top:14px">
 <div class="card"><h2>Data splits &amp; thresholds</h2><div class="scroll"><table id="tSplit"></table></div>
  <h2 style="margin-top:14px">Attack episodes: detection &amp; delay</h2><div class="scroll"><table id="tEp"></table></div></div>
 <div class="card"><h2>Test events inspection</h2>
  <div class="tabs" id="tabs"><button class="on" data-t="top">Highest risk</button><button data-t="fps">False positives</button><button data-t="fns">Missed attacks</button></div>
  <div class="scroll"><table id="tInsp"></table></div></div>
</div>
</div>
<script>
const D=__DATA__;
const $=s=>document.querySelector(s);
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const fmt=v=>v===null||v===undefined?'&ndash;':(typeof v==='number'?(Number.isInteger(v)?v:v.toFixed(3)):v);
function table(el,rows,cols,hl){
  if(!rows.length){el.innerHTML='<tr><td class="sub">None</td></tr>';return}
  cols=cols||Object.keys(rows[0]);
  el.innerHTML='<thead><tr>'+cols.map(c=>`<th>${c}</th>`).join('')+'</tr></thead><tbody>'+
   rows.map(r=>`<tr class="${hl&&hl(r)?'best':''}">`+cols.map(c=>{
     let v=r[c];if(c==='label')return `<td><span class="tag t${v}">${v?'attack':'normal'}</span></td>`;
     return `<td>${fmt(v)}</td>`}).join('')+'</tr>').join('')+'</tbody>';
}
$('#gen').textContent=D.generated;
const k=D.kpis;
$('#kpis').innerHTML=[[k.events.toLocaleString(),'Authentication events'],[k.positives,'Attack events ('+k.episodes+' episodes)'],[k.users,'Users'],[k.days,'Days'],[k.best_detector,'Best F1 detector'],[k.best_f1.toFixed(3),'Best F1 (test)']]
 .map(([v,l])=>`<div class="card kpi"><div class="v">${v}</div><div class="l">${l}</div></div>`).join('');

// detectors
const dn=D.detectors.map(r=>r.Detector);
const mk=(m)=>D.detectors.map(r=>r[m]??0);
Chart.defaults.color=css('--muted');Chart.defaults.borderColor=css('--line');
new Chart($('#cDet'),{type:'bar',data:{labels:dn,datasets:[
 {label:'Precision',data:mk('Precision'),backgroundColor:'#60a5fa'},
 {label:'Recall',data:mk('Recall'),backgroundColor:'#34d399'},
 {label:'F1',data:mk('F1'),backgroundColor:'#f59e0b'}]},options:{scales:{y:{min:0,max:1}},plugins:{legend:{position:'bottom'}}}});
const bestF=Math.max(...D.detectors.map(r=>r.F1));
table($('#tDet'),D.detectors,['Detector','Threshold','Precision','Recall','F1','False alerts / 1,000 events','PR-AUC'],r=>r.F1===bestF);
table($('#tAbl'),D.ablation,['Feature set','Threshold','Precision','Recall','F1','False alerts / 1,000 events','PR-AUC']);

// graph
const sel=$('#gUser');
Object.keys(D.graphs).forEach(u=>{const o=document.createElement('option');o.value=u;
 o.textContent=u+' ('+D.user_meta[u].role+')'+(D.user_meta[u].attacked?' \u26A0 attacked':'');sel.appendChild(o)});
const NS='http://www.w3.org/2000/svg',W=900,H=480,P=60;
function drawGraph(u){
 const g=D.graphs[u],svg=$('#gsvg');svg.innerHTML='';
 $('#gMeta').textContent=g.nodes.length+' nodes \u00b7 '+g.edges.length+' edges';
 const byId={};g.nodes.forEach(n=>{n.px=P+n.x*(W-2*P);n.py=P+n.y*(H-2*P);byId[n.id]=n});
 const col={user:css('--user'),device:css('--dev'),application:css('--app')};
 const defs=document.createElementNS(NS,'defs');
 defs.innerHTML=['n','b'].map(t=>`<marker id="ar${t}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="${t==='b'?css('--bad'):'#8a93a3'}"/></marker>`).join('');
 svg.appendChild(defs);
 g.edges.forEach(e=>{const a=byId[e.source],b=byId[e.target];
  const dx=b.px-a.px,dy=b.py-a.py,len=Math.hypot(dx,dy)||1,r=24;
  const mx=(a.px+b.px)/2-dy*0.08,my=(a.py+b.py)/2+dx*0.08;
  const x2=b.px-dx/len*r,y2=b.py-dy/len*r;
  const p=document.createElementNS(NS,'path');
  p.setAttribute('d',`M${a.px},${a.py} Q${mx},${my} ${x2},${y2}`);p.setAttribute('fill','none');
  p.setAttribute('stroke',e.bad?css('--bad'):'#8a93a3');p.setAttribute('stroke-width',Math.min(1+e.count*0.4,4));
  p.setAttribute('opacity',e.bad?0.95:0.5);p.setAttribute('marker-end',`url(#ar${e.bad?'b':'n'})`);
  if(e.rel==='transition')p.setAttribute('stroke-dasharray','5 4');
  const t=document.createElementNS(NS,'title');t.textContent=`${e.rel}: ${a.label} \u2192 ${b.label} (x${e.count})${e.bad?' \u2014 attack event':''}`;
  p.appendChild(t);svg.appendChild(p)});
 g.nodes.forEach(n=>{const c=document.createElementNS(NS,'circle');
  c.setAttribute('cx',n.px);c.setAttribute('cy',n.py);c.setAttribute('r',n.kind==='user'?24:20);
  c.setAttribute('fill',col[n.kind]);c.setAttribute('stroke',n.bad?css('--bad'):'#555');c.setAttribute('stroke-width',n.bad?4:1);
  const t=document.createElementNS(NS,'title');t.textContent=n.kind+': '+n.label+(n.bad?' (touched by attack events)':'');c.appendChild(t);svg.appendChild(c);
  const tx=document.createElementNS(NS,'text');tx.setAttribute('x',n.px);tx.setAttribute('y',n.py+36);
  tx.setAttribute('text-anchor','middle');tx.setAttribute('font-size','11');tx.setAttribute('fill',css('--text'));tx.textContent=n.label;svg.appendChild(tx)});
}
sel.onchange=()=>drawGraph(sel.value);drawGraph(sel.value||Object.keys(D.graphs)[0]);

// charts
new Chart($('#cDay'),{type:'bar',data:{labels:D.per_day.day,datasets:[
 {label:'Events',data:D.per_day.total,backgroundColor:'#93c5fd',yAxisID:'y'},
 {label:'Attack events',data:D.per_day.attacks,type:'line',borderColor:css('--bad'),backgroundColor:css('--bad'),yAxisID:'y1',pointRadius:4}]},
 options:{scales:{y:{title:{display:true,text:'events'}},y1:{position:'right',grid:{drawOnChartArea:false},title:{display:true,text:'attacks'},ticks:{precision:0}}},plugins:{legend:{position:'bottom'}}}});
new Chart($('#cHist'),{type:'bar',data:{labels:D.hist.labels,datasets:[
 {label:'Normal',data:D.hist.normal,backgroundColor:'#93c5fd'},{label:'Attack',data:D.hist.attack,backgroundColor:css('--bad')}]},
 options:{scales:{y:{type:'logarithmic',min:0.8,title:{display:true,text:'events (log)'}},x:{title:{display:true,text:'risk score'},ticks:{maxRotation:60,font:{size:9}}}},plugins:{legend:{position:'bottom'}}}});
new Chart($('#cApp'),{type:'bar',data:{labels:D.apps.labels,datasets:[{label:'Events',data:D.apps.values,backgroundColor:'#fbbf24'}]},options:{indexAxis:'y',plugins:{legend:{display:false}}}});
new Chart($('#cRole'),{type:'doughnut',data:{labels:D.roles.labels,datasets:[{data:D.roles.values,backgroundColor:['#60a5fa','#34d399','#f59e0b','#a78bfa','#f87171']}]},options:{plugins:{legend:{position:'right'}}}});
$('#scenTxt').textContent='Attack events by scenario: '+D.scenarios.labels.map((l,i)=>l+' = '+D.scenarios.values[i]).join(', ');

// splits, thresholds, episodes
table($('#tSplit'),D.splits);
const tr=Object.entries(D.thresholds).map(([m,t])=>({Model:m,'Validation-selected threshold':t}));
$('#tSplit').insertAdjacentHTML('afterend','<div class="scroll"><table id="tThr"></table></div>');table($('#tThr'),tr);
table($('#tEp'),D.episodes);

// inspection tabs
const icols=['timestamp','user','role','application','scenario','episode_id','label','risk_score','prediction'];
function showTab(t){table($('#tInsp'),D[t],icols)}
document.querySelectorAll('#tabs button').forEach(b=>b.onclick=()=>{document.querySelectorAll('#tabs button').forEach(x=>x.classList.remove('on'));b.classList.add('on');showTab(b.dataset.t)});
showTab('top');
</script></body></html>
"""
