"""Training curves page for policy runs (README §17: learning curves, seed dispersion).

Reads every run under artifacts/policies/*/ — finished or still training — and
renders one HTML page: per-arm reward curves (episode pace-adjusted value per
10k-step bucket, every seed plus the seed mean), stop count and illegal-action
rate over training, and SB3's optimiser metrics from progress.csv (policy /
value / entropy loss, approx KL, clip fraction, explained variance). Re-run to
refresh; the page is static so it reflects disk state at build time.

    pace-f1 rl plot            -> artifacts/policies/training_curves.html
"""

from __future__ import annotations

import glob
import html
import json
import os
import re
from pathlib import Path

import pandas as pd

from pace_f1.settings import ARTIFACT_DIR

BUCKET = 10_000
LOSS_COLS = {
    "train/policy_gradient_loss": "policy-gradient loss",
    "train/value_loss": "value loss",
    "train/entropy_loss": "entropy loss",
    "train/approx_kl": "approx. KL",
    "train/clip_fraction": "clip fraction",
    "train/explained_variance": "explained variance",
}


def collect(pattern: str = "*_rl_*") -> dict:
    runs = []
    for d in sorted(glob.glob(str(ARTIFACT_DIR / "policies" / pattern)), key=os.path.getmtime):
        d = Path(d)
        m = re.match(r"(\d{8})_rl_([a-z0-9]+)_([a-z0-9]+)_([a-z0-9-]+?)(?:_(reactive))?(?:_(lap1))?(?:_(\d+k))?(?:_([a-z][a-z0-9]*))?_s(\d+)$", d.name)
        if not m:
            continue
        run = {"exp_id": d.name, "date": m[1], "arm": m[2] + ("/" + m[5] if m[5] else "") + ("/" + m[6] if m[6] else "") + ("/" + m[8] if m[8] else ""), "reward": m[3],
               "split": m[4], "rivals": m[5] or "actual", "start": m[6] or "grid", "budget": m[7] or "300k", "tag": m[8] or "", "seed": int(m[9]), "finished": (d / "summary.json").exists(), "eval_A": None,
               "eval_stops": None, "eval_illegal_acts": None, "reward_curve": [], "loss": {}}
        if run["finished"]:
            with open(d / "summary.json") as fh:
                s = json.load(fh)["policy_summary"]
            run["eval_A"] = s["mean_absolute_value"]; run["eval_stops"] = s["mean_stops"]
            run["eval_illegal_acts"] = s["illegal_action_rate_per_episode"]
        lc = d / "learning_curve.csv"
        if lc.exists() and lc.stat().st_size > 0:
            df = pd.read_csv(lc)
            df["b"] = (df["timesteps"] // BUCKET) * BUCKET
            df["win"] = df["absolute_value"] > 0
            df["not_worse"] = df["absolute_value"] >= 0
            has_beh = "stop_laps" in df
            if has_beh:
                laps_total = df["stop_laps"].fillna("").astype(str)
                first = laps_total.str.split(";").str[0]
                df["first_stop"] = pd.to_numeric(first, errors="coerce")
                comps = df["stop_comps"].fillna("").astype(str)
                for c in "SMH":
                    df[f"c_{c}"] = comps.str.count(c)
            agg = dict(A=("absolute_value", "mean"), A_sd=("absolute_value", "std"),
                       stops=("n_stops", "mean"), illegal=("illegal_actions", "mean"),
                       n=("absolute_value", "size"), win=("win", "mean"), not_worse=("not_worse", "mean"),
                       legal=("legal", "mean"), dnf=("retired", "mean"))
            if has_beh:
                agg.update(first_stop=("first_stop", "mean"), cS=("c_S", "sum"), cM=("c_M", "sum"), cH=("c_H", "sum"))
            g = df.groupby("b").agg(**agg).reset_index().fillna(0.0)
            run["reward_curve"] = [[int(r.b), round(float(r.A), 4), round(float(r.stops), 3),
                                    round(float(r.illegal), 3), int(r.n)] for r in g.itertuples()]
            run["stability"] = [[int(r.b), round(float(r.A_sd), 4)] for r in g.itertuples()]
            run["success"] = [[int(r.b), round(float(r.win), 4), round(float(r.not_worse), 4),
                               round(float(r.legal), 4), round(float(r.dnf), 4)] for r in g.itertuples()]
            if has_beh:
                tot = (g.cS + g.cM + g.cH).replace(0, 1)
                run["behaviour"] = [[int(r.b), round(float(r.first_stop), 2), round(float(r.cS / t), 3),
                                     round(float(r.cM / t), 3), round(float(r.cH / t), 3)]
                                    for r, t in zip(g.itertuples(), tot)]
            run["train_steps_seen"] = int(df["timesteps"].max())
        pc = d / "progress.csv"
        if pc.exists() and pc.stat().st_size > 0:
            try:
                pr = pd.read_csv(pc)
                x = pr["time/total_timesteps"] if "time/total_timesteps" in pr else pd.Series(range(len(pr)))
                for col in list(LOSS_COLS) + ["rollout/ep_rew_mean"]:
                    if col in pr:
                        v = pr[[col]].assign(x=x).dropna()
                        run["loss"][col] = [[int(a), round(float(b), 6)] for a, b in zip(v["x"], v[col])]
            except (OSError, ValueError, KeyError):
                run["loss_error"] = "progress.csv unreadable (half-written mid-run?)" 
        runs.append(run)
    return {"built_at": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"), "bucket": BUCKET, "runs": runs}


def _css() -> str:
    return """
<style>
:root{color-scheme:light;--bg:#F2F5F7;--surface:#FBFCFD;--surface-2:#EAEFF3;--ink:#101820;--ink-2:#3B4A55;--muted:#57666F;
--rule:#D8E1E7;--accent:#2a78d6;--grid:#DFE7EC;--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--s4:#eda100;--s5:#e87ba4;--good:#0ca30c;--warn:#fab219}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#0C1216;--surface:#131A1F;--surface-2:#1A242B;--ink:#E7EEF2;--ink-2:#B7C5CE;--muted:#8B9BA6;--rule:#24313A;--accent:#3987e5;--grid:#22303A;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--s4:#c98500;--s5:#d55181}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#0C1216;--surface:#131A1F;--surface-2:#1A242B;--ink:#E7EEF2;--ink-2:#B7C5CE;--muted:#8B9BA6;--rule:#24313A;--accent:#3987e5;--grid:#22303A;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--s4:#c98500;--s5:#d55181}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Source Sans 3","Segoe UI",system-ui,sans-serif}
.shell{max-width:1120px;margin:0 auto;padding:clamp(24px,4vw,48px) clamp(16px,3vw,36px) 80px}
h1,h2,h3{font-family:"Saira Semi Condensed",system-ui,sans-serif;letter-spacing:-.01em}h1{font-size:2.4rem;margin:.1em 0 .1em}
h2{font-size:1.45rem;margin:2em 0 .5em;padding-top:.5em;border-top:1px solid var(--rule)}h3{font-size:1.05rem;margin:0 0 4px;font-weight:600}
.eyebrow{font-size:.75rem;letter-spacing:.14em;text-transform:uppercase;color:var(--accent);font-weight:600;margin:0}
.sub{color:var(--muted);margin:0 0 8px;max-width:70ch}.meta{color:var(--muted);font-size:.85rem;font-family:"IBM Plex Mono",monospace}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:14px}
figure{margin:0;background:var(--surface);border:1px solid var(--rule);border-radius:10px;padding:14px 14px 8px}
figcaption{font-size:.8rem;color:var(--muted);margin-top:6px}svg{display:block;width:100%;height:auto;overflow:visible}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:.82rem;color:var(--ink-2);margin:0 0 8px}.legend i{display:inline-block;width:20px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}
.tw{overflow-x:auto;border:1px solid var(--rule);border-radius:9px;background:var(--surface);margin:12px 0}table{border-collapse:collapse;width:100%;font-size:.86rem;min-width:520px}
th{text-align:left;font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);padding:9px 12px;border-bottom:1px solid var(--rule)}td{padding:7px 12px;border-bottom:1px solid var(--rule);color:var(--ink-2)}
td.n,th.n{text-align:right;font-family:"IBM Plex Mono",monospace;font-variant-numeric:tabular-nums}.pill{display:inline-block;font-size:.7rem;font-weight:600;letter-spacing:.08em;text-transform:uppercase;padding:2px 8px;border-radius:999px;border:1px solid}
.pill.done{color:var(--good);border-color:var(--good)}.pill.live{color:var(--warn);border-color:var(--warn)}
.tip{position:fixed;pointer-events:none;opacity:0;background:var(--ink);color:var(--bg);font:.75rem "IBM Plex Mono",monospace;padding:5px 8px;border-radius:5px;white-space:nowrap;z-index:9}
</style>"""


def render(data: dict) -> str:
    runs = data["runs"]
    arms = sorted({r["arm"] for r in runs})
    def fmt(v, spec):
        return "" if v is None else format(v, spec)

    rows = "".join(
        f"<tr><td>{html.escape(r['exp_id'])}</td><td>{r['arm']}</td><td class='n'>{r['seed']}</td>"
        f"<td><span class='pill {'done' if r['finished'] else 'live'}'>{'finished' if r['finished'] else 'training'}</span></td>"
        f"<td class='n'>{r.get('train_steps_seen', 0):,}</td>"
        f"<td class='n'>{fmt(r['eval_A'], '+.3f')}</td>"
        f"<td class='n'>{fmt(r['eval_stops'], '.2f')}</td>"
        f"<td class='n'>{fmt(r['eval_illegal_acts'], '.3f')}</td></tr>"
        for r in runs)
    panels = "".join(
        f"""<h2>{'Feed-forward MaskablePPO' if a == 'ffppo' else 'Recurrent PPO (penalty masking)' if a == 'rppo' else a}</h2>
<div class="legend" id="lg-{a}"></div>
<div class="grid">
<figure><h3>Episode pace-adjusted value A</h3><svg id="A-{a}" viewBox="0 0 520 300" role="img"></svg><figcaption>Mean A per {data['bucket']:,}-step bucket of training episodes; 0 = matches the actual plan. Bold = seed mean.</figcaption></figure>
<figure><h3>Stops per race</h3><svg id="S-{a}" viewBox="0 0 520 300" role="img"></svg><figcaption>Real 2024 average is ≈1.6.</figcaption></figure>
<figure><h3>Illegal actions per episode</h3><svg id="I-{a}" viewBox="0 0 520 300" role="img"></svg><figcaption>Proposed-and-substituted actions; the env never executes one.</figcaption></figure>
</div>
<h3 style="margin-top:18px">Training stability</h3>
<div class="grid">
<figure><h3>Spread of A within each bucket (sd)</h3><svg id="SD-{a}" viewBox="0 0 520 300" role="img"></svg><figcaption>Episode-to-episode dispersion of the reward. Falling = policy settling; a jump = instability or collapse.</figcaption></figure>
<div id="stab-{a}" style="display:contents"></div>
</div>
<h3 style="margin-top:18px">Task success</h3>
<div class="grid">
<figure><h3>Share of episodes beating the actual plan</h3><svg id="W-{a}" viewBox="0 0 520 300" role="img"></svg><figcaption>P(A &gt; 0). A perfect imitation of the real strategy scores 0 here, so this is the "does it find something better" rate.</figcaption></figure>
<figure><h3>Share not worse than the actual plan</h3><svg id="NW-{a}" viewBox="0 0 520 300" role="img"></svg><figcaption>P(A ≥ 0).</figcaption></figure>
<figure><h3>Legal-plan rate and DNF rate</h3><svg id="LG-{a}" viewBox="0 0 520 300" role="img"></svg><figcaption>Legal (solid) should be 1.0 throughout under hard masking; DNF (dashed) is the simulator's retirement hazard, plan-independent.</figcaption></figure>
</div>
<h3 style="margin-top:18px">Policy behaviour</h3>
<div class="grid">
<figure><h3>Mean first-stop lap</h3><svg id="FS-{a}" viewBox="0 0 520 300" role="img"></svg><figcaption>When the policy makes its first stop. Drifting early = undercut-seeking; late = extending. Only runs logged after the behaviour fields were added.</figcaption></figure>
<figure><h3>Compound choice share</h3><svg id="CS-{a}" viewBox="0 0 520 300" role="img"></svg><figcaption>Share of fitted tyres that are SOFT / MEDIUM / HARD, seed mean.</figcaption></figure>
</div>
<div class="grid" id="loss-{a}"></div>""" for a in arms)
    page = f"""<title>PACE-F1 Training Curves</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Saira+Semi+Condensed:wght@600;700&family=Source+Sans+3:wght@400;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
{_css()}
<div class="shell">
<p class="eyebrow">PACE-F1 · Stage 4 · monitoring</p><h1>Training Curves</h1>
<p class="sub">Reward and optimiser curves for every policy run on disk — finished and in flight. Rebuild with <code>pace-f1 rl plot</code> to refresh.</p>
<p class="meta">built {data['built_at']} · {len(runs)} runs · reward A0, 300k steps, evaluation on 2024 (1,624 CRN episodes)</p>
<div class="tw"><table><thead><tr><th>run</th><th>arm</th><th class="n">seed</th><th>status</th><th class="n">steps seen</th><th class="n">held-out A</th><th class="n">stops</th><th class="n">illegal/ep</th></tr></thead><tbody>{rows}</tbody></table></div>
{panels}
</div><div class="tip" id="tip"></div>
<script>
const DATA={json.dumps(data, separators=(',', ':'))};
const NS='http://www.w3.org/2000/svg',tip=document.getElementById('tip');
const SC=['var(--s1)','var(--s2)','var(--s3)','var(--s4)','var(--s5)'];
function mk(t,a){{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);return e;}}
function txt(svg,x,y,s,a){{const t=svg.appendChild(mk('text',Object.assign({{x,y,fill:'var(--muted)','font-size':'10','font-family':'IBM Plex Mono, monospace'}},a||{{}})));t.textContent=s;return t;}}
function line(svgId,series,opts){{const svg=document.getElementById(svgId);if(!svg)return;svg.innerHTML='';
 const W=520,H=300,L=52,R=14,T=14,B=40;const pts=series.flatMap(s=>s.pts);if(!pts.length){{txt(svg,W/2,H/2,'no data yet',{{'text-anchor':'middle'}});return;}}
 const xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);let x0=0,x1=Math.max(...xs)||1,y0=Math.min(...ys),y1=Math.max(...ys);
 if(opts&&opts.zero){{y0=Math.min(y0,0);y1=Math.max(y1,0);}}const pad=(y1-y0||1)*0.08;y0-=pad;y1+=pad;
 const px=v=>L+(v-x0)/(x1-x0)*(W-L-R),py=v=>H-B-(v-y0)/(y1-y0)*(H-B-T);
 for(let k=0;k<=4;k++){{const yv=y0+(y1-y0)*k/4;svg.appendChild(mk('line',{{x1:L,x2:W-R,y1:py(yv),y2:py(yv),stroke:'var(--grid)'}}));txt(svg,L-6,py(yv)+3,yv.toFixed(Math.abs(y1-y0)<2?2:1),{{'text-anchor':'end'}});
  const xv=x0+(x1-x0)*k/4;svg.appendChild(mk('line',{{x1:px(xv),x2:px(xv),y1:T,y2:H-B,stroke:'var(--grid)'}}));txt(svg,px(xv),H-B+14,(xv/1000).toFixed(0)+'k',{{'text-anchor':'middle'}});}}
 if(opts&&opts.zero&&y0<0&&y1>0)svg.appendChild(mk('line',{{x1:L,x2:W-R,y1:py(0),y2:py(0),stroke:'var(--muted)','stroke-dasharray':'4 4'}}));
 series.forEach(s=>{{if(!s.pts.length)return;svg.appendChild(mk('polyline',{{points:s.pts.map(p=>px(p[0])+','+py(p[1])).join(' '),fill:'none',stroke:s.color,'stroke-width':s.bold?3:1.6,opacity:s.bold?1:0.85,'stroke-linejoin':'round'}}));
  const e=s.pts[s.pts.length-1];const c=svg.appendChild(mk('circle',{{cx:px(e[0]),cy:py(e[1]),r:s.bold?4:3,fill:s.color}}));
  c.addEventListener('mousemove',ev=>{{tip.textContent=s.name+' · '+(e[0]/1000).toFixed(0)+'k → '+e[1].toFixed(3);tip.style.opacity=1;tip.style.left=(ev.clientX+12)+'px';tip.style.top=(ev.clientY-28)+'px';}});c.addEventListener('mouseleave',()=>tip.style.opacity=0);}});
 txt(svg,(L+W-R)/2,H-4,'training steps',{{'text-anchor':'middle'}});}}
function meanSeries(list){{const m=new Map();list.forEach(s=>s.pts.forEach(p=>{{const a=m.get(p[0])||[];a.push(p[1]);m.set(p[0],a);}}));return [...m.entries()].filter(([k,v])=>v.length>=Math.max(2,list.length-1)).sort((a,b)=>a[0]-b[0]).map(([k,v])=>[k,v.reduce((x,y)=>x+y,0)/v.length]);}}
const arms=[...new Set(DATA.runs.map(r=>r.arm))];
arms.forEach(a=>{{const runs=DATA.runs.filter(r=>r.arm===a).sort((x,y)=>x.seed-y.seed);
 const lg=document.getElementById('lg-'+a);lg.innerHTML=runs.map((r,i)=>`<span><i style="background:${{SC[i%5]}}"></i>seed ${{r.seed}}${{r.finished?'':' (live)'}}</span>`).join('')+`<span><i style="background:var(--ink);height:4px"></i>seed mean</span>`;
 const draw=(id,key,idx,zero)=>{{const ser=runs.map((r,i)=>({{name:'seed '+r.seed,color:SC[i%5],pts:(r[key]||[]).map(p=>[p[0],p[idx]])}}));
  ser.push({{name:'seed mean',color:'var(--ink)',bold:true,pts:meanSeries(ser)}});line(id+'-'+a,ser,{{zero}});}};
 draw('A','reward_curve',1,true);draw('S','reward_curve',2,false);draw('I','reward_curve',3,false);
 draw('SD','stability',1,false);draw('W','success',1,false);draw('NW','success',2,false);draw('FS','behaviour',1,false);
 // legal (solid) + dnf (dashed) on one panel
 (()=>{{const ser=runs.map((r,i)=>({{name:'legal seed '+r.seed,color:SC[i%5],pts:(r.success||[]).map(p=>[p[0],p[3]])}}));
   line('LG-'+a,ser,{{}});const svg=document.getElementById('LG-'+a);const dn=runs.map((r,i)=>({{name:'dnf seed '+r.seed,color:SC[i%5],pts:(r.success||[]).map(p=>[p[0],p[4]])}}));
   const all=ser.concat(dn).filter(s=>s.pts.length);if(all.length){{line('LG-'+a,all,{{}});[...svg.querySelectorAll('polyline')].slice(ser.length).forEach(pl=>pl.setAttribute('stroke-dasharray','4 3'));}}}})();
 // compound share: seed-mean of S/M/H as three series
 (()=>{{const comp=['SOFT','MEDIUM','HARD'];const ser=comp.map((c,k)=>{{const per=runs.map(r=>({{pts:(r.behaviour||[]).map(p=>[p[0],p[2+k]])}}));return {{name:c,color:SC[k],pts:meanSeries(per)}};}});
   line('CS-'+a,ser,{{}});}})();
 const box=document.getElementById('loss-'+a);const cols=Object.keys(runs.reduce((acc,r)=>Object.assign(acc,r.loss),{{}}));
 if(!cols.length){{box.innerHTML='<figure><h3>Optimiser metrics</h3><figcaption>No progress.csv for these runs — they were launched before the SB3 CSV logger was wired in. Curves appear for every run started after that change.</figcaption></figure>';return;}}
 const names={json.dumps(LOSS_COLS)};names['rollout/ep_rew_mean']='rollout mean episode reward';
 cols.forEach(c=>{{const id='L-'+a+'-'+c.replace(/[^a-z]/gi,'');box.insertAdjacentHTML('beforeend',`<figure><h3>${{names[c]||c}}</h3><svg id="${{id}}" viewBox="0 0 520 300"></svg></figure>`);
  line(id,runs.map((r,i)=>({{name:'seed '+r.seed,color:SC[i%5],pts:r.loss[c]||[]}})),{{zero:c.includes('variance')||c.includes('rew')}});}});}});
</script>"""
    return page


def build(pattern: str = "*_rl_*", out: Path | None = None) -> Path:
    out = out or (ARTIFACT_DIR / "policies" / "training_curves.html")
    data = collect(pattern)
    out.write_text(render(data))
    with open(out.with_suffix(".json"), "w") as f:
        json.dump(data, f)
    return out
