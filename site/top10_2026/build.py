"""Build the results page for the ten most-criticised 2026 pit calls.

    python site/top10_2026/build.py

Reads the two review cards from artifacts/agents/master/2026/ and writes site/top10_2026/index.html.
"""

import html
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
E = html.escape

SRC = {
    "hun": "https://www.thestar.com.my/sport/motorsport/2026/07/27/motor-racing-hamilton-questions-costly-ferrari-pitstop-decision",
    "mia": "https://www.planetf1.com/news/lando-norris-undercut-miami-gp-mclaren-strategy-kimi-antonelli",
    "sin": "https://www.planetf1.com/news/lewis-hamilton-ferrari-strategy-fred-vasseur-singapore-grand-prix",
    "aus": "https://www.planetf1.com/news/lewis-hamilton-ferrari-strategy-vsc-australian-grand-prix",
    "aut": "https://racingnews365.com/did-this-red-bull-decision-cost-max-verstappen-the-victory-in-austria",
    "ita": "https://www.autosport.com/f1/news/should-ferrari-have-pitted-hamilton-under-the-vsc-at-the-italian-gp/10853535/",
    "mad": "https://www.gpblog.com/en/news/ex-f1-driver-slams-mclaren-over-norris-decision-it-made-absolutely-no-sense",
    "mver": "https://www.formula1.com/en/latest/article/it-was-just-too-difficult-to-keep-the-tyres-alive-verstappen-admits-regret-over-strategy-call-in-miami.h8v4jv39bH3RQPO5VRvcE",
    "rus": "https://www.speedweek.com/en/a/formula-1/george-russell-without-a-chance-mercedes-team-principal-wolff-explains-monza-strategy",
    "ant": "https://www.speedweek.com/en/a/formula-1/kimi-antonelli-s-chance-of-victory-in-austria-gone-because-mercedes-got-their-calculations-wrong",
}

# rank, race, lap, car, team call, critic quote, who, source, review verdict (class, text), live call
ROWS = [
    (1, "Hungary", 56, "Hamilton", "Pit for softs under the VSC", "I definitely don't think we should have taken a stop", "Hamilton", "hun", ("agree", "Agrees, split"), "Stop now"),
    (2, "Miami", 26, "Norris", "Stay out as Antonelli pits", "We should have boxed first", "Norris", "mia", ("agree", "Agrees, low confidence"), "No comparison"),
    (3, "Singapore", 39, "Hamilton", "Stay out under the VSC", "It was not a good call", "Vasseur, Ferrari", "sin", ("miss", "Agrees: a miss"), "Stop now"),
    (4, "Australia", 12, "Leclerc", "Stay out under the VSC", "At least one of us should have come in", "Hamilton", "aus", ("agree", "Agrees, low confidence"), "No comparison"),
    (4, "Australia", 12, "Hamilton", "Stay out under the VSC", "At least one of us should have come in", "Hamilton", "aus", ("dis", "Disagrees, low confidence"), "No comparison"),
    (5, "Austria", 44, "Verstappen", "Stay out after Russell stops", "Maybe we should have tried to be more aggressive", "Verstappen", "aut", ("dis", "Disagrees"), "Stop now"),
    (6, "Monza", 28, "Hamilton", "Stay out on old mediums", "it looked for all the world like the wrong one", "Autosport", "ita", ("agree", "Agrees"), "Stop now (tyre limit)"),
    (7, "Madrid", 15, "Norris", "Pit as the VSC ends", "It made absolutely no sense", "Jolyon Palmer", "mad", ("miss", "Agrees: lap 14 missed"), "Stop now"),
    (8, "Miami", 6, "Verstappen", "Pit under the safety car", "probably a bit too long, that stint", "Verstappen", "mver", ("agree", "Agrees"), "No comparison"),
    (9, "Monza", 28, "Russell", "Stay out under the VSC", "making two stops was the best option", "Wolff, Mercedes", "rus", ("agree", "Agrees, low confidence"), "No comparison"),
    (10, "Austria", 44, "Antonelli", "Stay out after Russell stops", "Answer: most likely yes", "Speedweek", "ant", ("dis", "Disagrees"), "Stop within 3 laps"),
]

AGREE = [
    ("Madrid, Norris, lap 15", "Agrees",
     "None of the 22 model versions shows a loss of 1 point. The stop and a stop one lap later are within 1 point either way. "
     "By lap 15 stopping was still sound. McLaren's real loss came a lap earlier, when the VSC arrived just after Norris passed the pit entry."),
    ("Miami, Verstappen, lap 6", "Agrees",
     "Stopping under the safety car scores 3 to 5 points better than staying out when the race finishes on a typical plan. "
     "If Red Bull kept its own plan, stopping a few laps later is about equal. Verstappen's regret was about the length of the stint that followed."),
    ("Monza, Hamilton, lap 28", "Agrees, with a caveat",
     "All 22 versions rate staying out ahead of a stop, by 0.5 to 6 points. Autosport's own model also found a stop would have changed little. "
     "The caveat: this keeps a 50-lap medium stint, the same kind of long run that fooled the review in Singapore, and live mode would have stopped him."),
    ("Hungary, Hamilton, lap 56", "Agrees, but weakly",
     "The 11 versions that follow Ferrari's plan only compare stopping now with stopping a few laps later, and rate them equal. "
     "The 11 on a typical plan mostly make no further stop and rate that 0.8 to 3 points better. A direct test of no further stop "
     "beats the real stop in all 11 versions, by 0.7 to 3.0 points, but it needs 40 laps on hards when the data supported 35."),
    ("Singapore, Hamilton, lap 39", "Agrees, and this is a miss",
     "20 of 22 versions rate staying out ahead of a stop. In the race Hamilton lost 1.8 to 3.1 s a lap to Leclerc after lap 42 and fell from P3 to P6. "
     "The review most likely misses this because its tyre model assumes steady wear, with no late drop-off. Live mode called the stop."),
]


CODE = {"Hamilton": "HAM", "Leclerc": "LEC", "Norris": "NOR", "Verstappen": "VER", "Russell": "RUS", "Antonelli": "ANT"}


@lru_cache(maxsize=1)
def shortlists() -> dict:
    """The live call for each car (scripts/top10_shortlist.py, D-118)."""
    p = ROOT / "artifacts" / "review" / "2026_top10" / "shortlist.json"
    return {(r["rank"], r["driver"]): r for r in json.loads(p.read_text(encoding="utf-8"))}


def live_cell(s: dict) -> str:
    m, x = s["main"], s["second"]
    out = E(m["call"])
    if m["past_data"]:
        out += f'<span class="sub">{"Far past the tyre data" if s["far_past_data"] else "Thin tyre data"}</span>'
    if x:
        out += (f'<span class="sub">Or {E(x["call"].lower())}: {s["second_vs_main"]:+.1f} pts'
                + (", thin tyre data" if x["past_data"] else "") + "</span>")
    return out


def card(driver: str) -> dict:
    p = ROOT / "artifacts" / "agents" / "master" / "2026" / f"2026_8_{driver}_44.json"
    return json.loads(p.read_text(encoding="utf-8"))["master"]["card"]


def row(r) -> str:
    rank, race, lap, car, call, quote, who, src, (cls, verdict), _ = r
    return (f'<tr><td class="num">{rank}</td><td><b>{race}</b><span class="sub">Lap {lap} · {car}</span></td>'
            f'<td>{E(call)}</td><td class="quote"><a href="{SRC[src]}">&ldquo;{E(quote)}&rdquo;</a>'
            f'<span class="sub">{E(who)}</span></td><td><span class="chip {cls}">{verdict}</span></td>'
            f'<td>{live_cell(shortlists()[(rank, CODE[car])])}</td></tr>')


def dis(title, plan, facts, c) -> str:
    return f"""<article class="case">
  <h3>{title}</h3>
  <p class="plan"><span>PACE's better plan</span>{plan}</p>
  <dl>{''.join(f'<div><dt>{k}</dt><dd>{v}</dd></div>' for k, v in facts)}</dl>
  <details><summary>Read the full review card</summary>
    <h4>Situation</h4><p>{E(c['situation'])}</p>
    <h4>Why</h4><p>{E(c['why'])}</p>
    {f"<h4>After the race</h4><p>{E(c['context'])}</p>" if c.get('context') else ''}
  </details>
</article>"""


CSS = """
:root{--bg:#f3f5f8;--panel:#fff;--fg:#14181f;--muted:#5a6473;--line:#d9dee6;--accent:#b85500;--papaya:#ff8000;
--ok:#1b7a54;--ok-bg:#dff3ea;--dis:#8f4300;--dis-bg:#ffe8d2;--miss:#b3161f;--miss-bg:#fde3e4;--none:#4c5665;--none-bg:#e7eaef;
--display:'Barlow Condensed','Arial Narrow',sans-serif;--body:'Inter',system-ui,sans-serif;--mono:'JetBrains Mono',ui-monospace,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0f1319;--panel:#181d25;--fg:#eef1f5;--muted:#9aa5b4;--line:#2b3340;--accent:#ff9a3d;
--ok:#6fdcae;--ok-bg:#12352a;--dis:#ffb873;--dis-bg:#40270f;--miss:#ff8d92;--miss-bg:#431a1e;--none:#b4becb;--none-bg:#2a313c;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#0f1319;--panel:#181d25;--fg:#eef1f5;--muted:#9aa5b4;--line:#2b3340;--accent:#ff9a3d;
--ok:#6fdcae;--ok-bg:#12352a;--dis:#ffb873;--dis-bg:#40270f;--miss:#ff8d92;--miss-bg:#431a1e;--none:#b4becb;--none-bg:#2a313c;color-scheme:dark}
*{box-sizing:border-box}body{background:var(--bg);color:var(--fg);font:15px/1.6 var(--body);padding-block:40px 64px;
padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
main{max-width:1080px;margin:0 auto;display:grid;gap:44px}
a{color:inherit;text-decoration-color:var(--papaya);text-underline-offset:3px}
a:focus-visible,summary:focus-visible{outline:2px solid var(--papaya);outline-offset:2px}
h1,h2,h3{font-family:var(--display);line-height:1.08;text-wrap:balance;margin:0}
h1{font-size:clamp(36px,6vw,58px);font-weight:700;letter-spacing:-.005em;max-width:17em}
h2{font-size:30px;font-weight:700}h3{font-size:24px;font-weight:700}
h4{font-size:12px;letter-spacing:.07em;text-transform:uppercase;color:var(--muted);margin:16px 0 2px}
.eyebrow{font:500 12px var(--mono);letter-spacing:.06em;color:var(--accent);text-transform:uppercase;margin:0 0 12px}
.lead{font-size:18px;line-height:1.55;max-width:44em;margin:16px 0 0}
.tally{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border-block:2px solid var(--fg);margin-top:26px}
.tally div{padding:12px 14px 12px 0}.tally div+div{border-left:1px solid var(--line);padding-left:14px}
.tally b{display:block;font:700 40px/1 var(--display)}.tally span{font-size:13px;color:var(--muted)}
.sec{display:grid;gap:14px}.sec>p{margin:0;max-width:46em;color:var(--muted)}
.wrap{overflow-x:auto;background:var(--panel);border:1px solid var(--line)}
table{border-collapse:collapse;width:100%;min-width:900px;font-size:14px}
th{font:500 11px var(--mono);letter-spacing:.05em;text-transform:uppercase;color:var(--muted);text-align:left;padding:10px 12px;border-bottom:1px solid var(--fg)}
td{padding:10px 12px;border-bottom:1px solid var(--line);vertical-align:top}tr:last-child td{border-bottom:0}
.num{font-family:var(--mono);color:var(--muted)}.sub{display:block;font-size:12.5px;color:var(--muted)}.quote{max-width:270px}.quote a{text-decoration-thickness:1px}
.muted{color:var(--muted)}
.chip{display:inline-block;font-size:12.5px;font-weight:600;padding:2px 8px;white-space:nowrap}
.agree{color:var(--ok);background:var(--ok-bg)}.dis{color:var(--dis);background:var(--dis-bg)}.miss{color:var(--miss);background:var(--miss-bg)}.none{color:var(--none);background:var(--none-bg)}
.two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.case{background:var(--panel);border:1px solid var(--line);padding:20px;display:grid;gap:12px;align-content:start;min-width:0}
.plan{margin:0;font-weight:500}.plan span{display:block;font:500 11px var(--mono);letter-spacing:.05em;text-transform:uppercase;color:var(--accent);margin-bottom:2px}
dl{margin:0;display:grid;gap:5px}dl div{display:flex;justify-content:space-between;gap:16px;border-bottom:1px dotted var(--line);padding-bottom:4px}
dt{color:var(--muted);font-size:13.5px}dd{margin:0;font:500 13px var(--mono);text-align:right}
details p{margin:0;font-size:14px}summary{cursor:pointer;font-weight:600;font-size:14px;color:var(--accent)}
.list{display:grid;background:var(--panel);border:1px solid var(--line)}
.list article{display:grid;grid-template-columns:230px minmax(0,1fr);gap:18px;padding:14px 18px;border-bottom:1px solid var(--line)}.list article:last-child{border-bottom:0}
.list h3{font:600 15px/1.35 var(--body)}.list .sub{margin-top:2px}.list p{margin:0;max-width:62em}
.limits{margin:0;padding-left:20px;display:grid;gap:8px;max-width:50em}
footer{border-top:1px solid var(--line);padding-top:14px;font-size:13px;color:var(--muted);max-width:56em}
@media (max-width:760px){.tally{grid-template-columns:repeat(2,minmax(0,1fr))}.tally div:nth-child(3){border-left:0;padding-left:0}.tally div:nth-child(n+3){border-top:1px solid var(--line)}
.two{grid-template-columns:minmax(0,1fr)}.list article{grid-template-columns:minmax(0,1fr);gap:4px}}
"""


def main() -> None:
    ver, ant = card("VER"), card("ANT")
    page = f"""<title>The Ten Criticised Calls</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500&display=swap">
<style>{CSS}</style>
<main>
<header>
  <p class="eyebrow">PACE-F1 · 2026 season · rounds 1–20</p>
  <h1>Ten pit calls the paddock criticised, checked by PACE</h1>
  <p class="lead">PACE disagreed with the team on 3 of the 11 cars, backed 8 and marked none as a likely mistake. Four of those grades rest on thin tyre data. Its biggest gaps are Singapore and Madrid, where it spotted Stroll about 36 seconds before Norris's last chance to box but made no firm call.</p>
  <div class="tally">
    <div><b>3</b><span>Disagrees with the team (1 low confidence)</span></div>
    <div><b>8</b><span>Agrees with the team (3 low confidence)</span></div>
    <div><b>1.5 s</b><span>To spot Stroll stopping at Madrid</span></div>
    <div><b>0</b><span>Likely mistakes</span></div>
  </div>
</header>

<section class="sec">
  <h2>All ten calls</h2>
  <p>Ranked by how widely the press criticised each call. Australia covers both Ferraris, so ten calls make eleven cars. The list and laps were fixed before PACE ran.</p>
  <div class="wrap"><table>
    <thead><tr><th>#</th><th>Race, lap, car</th><th>Team's call</th><th>What critics said</th><th>Full review</th><th>PACE live call</th></tr></thead>
    <tbody>{''.join(row(r) for r in ROWS)}</tbody>
  </table></div>
</section>

<section class="sec">
  <h2>Where PACE disagreed: Austria, lap 44</h2>
  <p>Russell stopped on lap 43. PACE would have brought Verstappen and Antonelli in on the next lap. Most versions see a clear loss from waiting, but not all, so these are fair alternatives and not proven mistakes.</p>
  <div class="two">
    {dis("Verstappen, Red Bull", "Box at the end of lap 44 for new hards and run to the finish.",
         [("Team's real stop", "Lap 49"), ("Versions losing 1+ point", "14 of 18"), ("Average loss", "1.62 pts"), ("Smallest loss", "−0.09 pts"), ("Race result", "P2, 1.6 s behind Russell")], ver)}
    {dis("Antonelli, Mercedes", "Box at the end of lap 44 for his last new hards and run to the finish.",
         [("Team's real stop", "Lap 51"), ("Versions preferring the stop", "18 of 18"), ("Average loss", "1.36 pts"), ("Smallest loss", "0.30 pts"), ("Race result", "P3, under 2 s behind Russell")], ant)}
  </div>
</section>

<section class="sec">
  <h2>Why PACE agreed with the team</h2>
  <p>Written from the simulator's numbers, with no API cost.</p>
  <div class="list">{''.join(f'<article><div><h3>{E(t)}</h3><span class="sub">{E(s)}</span></div><p>{E(b)}</p></article>' for t, s, b in AGREE)}</div>
</section>

<section class="sec">
  <h2>Madrid: the incident call</h2>
  <p>PACE now watches every car during the lap. It spotted Stroll in time, leaned towards boxing Norris, but the gain never cleared the noise, so it made no firm call.</p>
  <div class="two">
    <article class="case"><h3>What PACE saw</h3><dl>
      <div><dt>Stroll starts to slow</dt><dd>0 s</dd></div>
      <div><dt>PACE alert</dt><dd>+1.5 s</dd></div>
      <div><dt>Time to update the call</dt><dd>25 ms</dd></div>
      <div><dt>First yellow</dt><dd>+5.5 s</dd></div>
      <div><dt>Norris's last chance to box</dt><dd>+38 s</dd></div>
      <div><dt>VSC declared</dt><dd>+42.6 s</dd></div>
    </dl></article>
    <article class="case"><h3>What the call was worth</h3><dl>
      <div><dt>PACE's lean to box, live</dt><dd>+0.1 to +0.2 pts</dd></div>
      <div><dt>Noise on that lean</dt><dd>0.12 to 0.15 pts</dd></div>
      <div><dt>Boxing on lap 14, knowing the VSC</dt><dd>+3.7 pts</dd></div>
      <div><dt>Across 11 model versions</dt><dd>+2.8 to +4.6 pts</dd></div>
      <div><dt>Simulated win chance</dt><dd>42% to 92%</dd></div>
    </dl></article>
  </div>
</section>

<section class="sec">
  <h2>Four calls graded on thin tyre data</h2>
  <p>The first run would not grade these because the tyre data could not support the alternative. They now carry a low-confidence grade with a wider tyre limit.</p>
  <div class="list">
    <article><div><h3>Miami, Norris, lap 26</h3><span class="sub">Agrees, low confidence</span></div><p>With the limit widened by 25%, no version shows a loss of 1 point (average 0.07). Norris and McLaren both said the timing decided the win, so this may be a PACE miss.</p></article>
    <article><div><h3>Australia, Hamilton, lap 12</h3><span class="sub">Disagrees, low confidence</span></div><p>A stop needs 46 laps on hards against 27 supported. 11 of 22 versions see a loss of at least 1 point from staying out, and the average is 0.97.</p></article>
    <article><div><h3>Australia, Leclerc, lap 12</h3><span class="sub">Agrees, low confidence</span></div><p>On the same long hard stint, 8 of 22 versions see a loss of at least 1 point and the average is 0.49. The version least critical of Ferrari favours staying out.</p></article>
    <article><div><h3>Monza, Russell, lap 28</h3><span class="sub">Agrees, low confidence</span></div><p>He had no new sets, so this assumes his least-worn used sets from the weekend. None of the 22 versions shows a loss from staying out.</p></article>
  </div>
</section>

<section class="sec">
  <h2>What this test shows</h2>
  <ul class="limits">
    <li><b>PACE is cautious.</b> It rarely blames a team, which keeps false alarms low. Here it also let a real error through.</li>
    <li><b>Long stints are the weak point.</b> Steady-wear tyres make very long runs look better than they were (Singapore, possibly Monza), and the tyre limit blocks four other cars.</li>
    <li><b>Live mode was stricter on tyres and caught Singapore.</b> Applying the same limit to the team's real plan in the full review is the first fix to try.</li>
    <li><b>Some calls need a second option.</b> The review's team-plan versions never test skipping a real stop. Live mode now gives one or two calls: in Hungary, stop for softs, or stay out to the finish with a tyre risk the strategist must judge.</li>
  </ul>
</section>

<footer>Full review: every model version and rival response at the fixed lap. "Likely mistake" needs a confirmed loss of at least 1 point in every version; it is not the paper's flag, which also passes a season-wide false-alarm check. Points come from PACE's own simulator. Press selection and rule: docs/top10_2026_protocol.md. The four low-confidence grades and the Madrid replay were added after the first run; the fixed label for those four cars was "not judged". The expert did not label these calls blind. Grades cost nothing; the two review cards cost $1.81 in API credit.</footer>
</main>"""
    out = Path(__file__).with_name("index.html")
    out.write_text(page, encoding="utf-8")
    print(out, len(page))


if __name__ == "__main__":
    main()
