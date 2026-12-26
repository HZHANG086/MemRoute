"""Offline HTML report. Embedded experiment data is untrusted throughout."""
import json


def render(summary: dict, rows: list[dict]) -> str:
    """Return one UTF-8 HTML page that also works from a file:// URL."""
    # Avoid inlining prompts or any provider metadata added to traces later.
    keys = ("id", "scenario", "strategy", "question", "context", "retrieved",
            "gold", "prediction", "error", "tokens", "latency_ms", "success")
    data = {"summary": summary, "rows": [
        {key: row[key] for key in keys} for row in rows
    ]}
    payload = json.dumps(data, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    # Protect the raw-text script context, including the HTML parser's <!-- state.
    return _PAGE.replace("__DATA__", payload.replace("<", r"\u003c"))


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Agent Memory Benchmark · Experiment report</title>
<style>
:root{--ink:#162c32;--muted:#52656b;--line:#d8e0df;--teal:#00685a;--warm:#a04523;--pale:#eef5f2;
 --mono:ui-monospace,"SFMono-Regular",Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#fbfcfa;font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
header,main,footer{width:min(1160px,92%);margin:auto}
header,nav,.brand,.row,.pager,.filters,.tags{display:flex;align-items:center;flex-wrap:wrap;gap:14px}
header,.row,footer{justify-content:space-between}
header{padding:20px 0;border-bottom:1px solid var(--line)}
.brand{font-weight:800;letter-spacing:.08em;gap:9px;font-size:14px}
nav{gap:24px;font-size:14px} a{color:var(--teal);text-underline-offset:4px}
nav a{text-decoration:none}a:hover{text-decoration:underline}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(32px,4.3vw,56px);letter-spacing:-.05em;line-height:1.1;margin:10px 0 15px}
h2{font-size:24px;letter-spacing:-.03em}h3{font-size:16px;margin:16px 0 6px}
p{color:var(--muted)}.intro{padding:36px 0 0}
.eyebrow,small,.number,.badge{font:600 12px/1.5 var(--mono);letter-spacing:.06em;color:var(--teal);text-transform:uppercase}
.number{margin-right:12px;vertical-align:middle}
.tags{gap:8px;margin-top:18px}.badge{letter-spacing:0;text-transform:none;padding:4px 9px;border-radius:5px;background:#e4f2ec}
.badge.alert{background:#ffebe2;color:var(--warm)}
section{padding:36px 0;border-bottom:1px solid var(--line)}
.scroll{overflow:auto;margin:15px 0 10px;border-block:1px solid var(--line)}
table{width:100%;border-collapse:separate;border-spacing:0;text-align:right;font-variant-numeric:tabular-nums;background:white;font-size:14px}
th,td{white-space:nowrap;padding:12px 11px;border-bottom:1px solid #e6eceb}
th{font-weight:600}thead th{font-size:13px;color:var(--muted);background:#f2f5f4}
tr:last-child>*{border-bottom:none}
th:first-child{position:sticky;left:0;text-align:left;background:#fff;z-index:1;box-shadow:1px 0 var(--line)}
thead th:first-child{background:#f2f5f4}
#scores td:nth-child(2){min-width:116px;color:var(--teal);font-weight:700}
.track{display:block;margin-top:4px;height:4px;background:#e3eeeb;border-radius:2px}
.fill{display:block;height:100%;background:var(--teal);border-radius:inherit}
.ablation th{color:var(--muted);font-weight:500}
#scores tr:not(.ablation) + .ablation>*{border-top:1px solid var(--line)}
#finding{padding:15px 20px;border-left:3px solid var(--teal);margin-top:20px;background:#eaf3f0}
#finding h3{margin:0 0 5px;font-size:18px}
#finding button{margin-top:10px;color:var(--teal);font-size:13px;font-weight:600}
.note,details,footer{font-size:13px;color:var(--muted)}
details{margin-top:12px}summary{cursor:pointer;font-weight:600;color:var(--teal)}
dl{display:grid;grid-template-columns:auto 1fr;gap:6px 18px}
dt{font-weight:650;color:var(--ink)}dd{margin:0}
label{font-size:13px;font-weight:600;display:grid;gap:4px}
select,button{font:inherit;color:var(--ink);border:1px solid #bccbc9;border-radius:6px;background:#fff;padding:7px 10px;cursor:pointer;min-height:36px}
button:hover:enabled{border-color:var(--teal);color:var(--teal);background:var(--pale)}
button:disabled{opacity:.45;cursor:default}
:focus-visible{outline:3px solid #2379ac;outline-offset:3px}
#heat td{padding:2px;min-width:105px;border-bottom:none;text-align:center}
#heat th{text-align:center}
#heat th:first-child{text-align:left}
#heat button{border-color:transparent;width:100%;font-weight:600;border-radius:4px}
#heat button:hover{box-shadow:inset 0 0 0 2px var(--ink)}
#heat button:focus-visible{outline-offset:-3px}
.filters{margin:14px 0;gap:12px;align-items:end}.filters label{flex:1;min-width:150px}
select{max-width:100%}
.pager{font-size:13px;gap:8px}
.compare{display:flex;gap:6px;flex-wrap:wrap;font-size:13px}
.compare [aria-pressed=true]{background:var(--ink);color:white;opacity:1}
#trace{margin-top:20px;overflow-wrap:anywhere}
.question{font-size:21px;font-weight:600;line-height:1.35;margin:10px 0 16px;letter-spacing:-.02em;color:var(--ink)}
#trace td{white-space:normal;text-align:left;min-width:160px}#trace th{text-align:left}
.miss{color:var(--warm);background:#fff3eb}
code{font:12px/1.5 var(--mono);background:#edf1f0;color:#42545a;padding:2px 5px;border-radius:3px}
.evidence{display:grid;grid-template-columns:1fr 2fr;gap:20px}
.event{padding:10px 0;border-top:1px solid var(--line)}.event p{color:var(--ink);margin-top:5px}
footer{padding:20px 0 40px;overflow-wrap:anywhere}footer code{white-space:normal}
@media(max-width:680px){
 header,nav,.row{gap:10px}nav{font-size:13px}
 .intro,section{padding-top:24px}section{padding-bottom:24px}.intro{padding-bottom:0}
 .evidence,dl{grid-template-columns:1fr;gap:4px}
 th,td{padding:10px 8px}th:first-child{max-width:140px;white-space:normal}
}
</style>
</head>
<body>
<header>
<div class="brand">
<svg width="30" height="30" viewBox="0 0 30 30" aria-hidden="true">
<path d="M1 20 15 27 29 20V24L15 31 1 24Z" fill="#92bfae"/>
<path d="M1 13 15 20 29 13V17L15 24 1 17Z" fill="#208977"/>
<path d="M1 8 15 1 29 8 15 15Z" fill="#00685a"/></svg>
MEMBENCH</div>
<nav aria-label="Report"><a href="#comparison">Results</a><a href="#scenarios">Scenarios</a><a href="#explorer">Traces</a></nav>
</header>
<main>
<noscript>Enable JavaScript to explore the embedded results. The report works offline.</noscript>
<div class="intro">
<div class="eyebrow">Experiment report / Synthetic data</div>
<h1>Agent Memory Benchmark</h1>
<p id="subtitle"></p><div class="tags" id="meta"></div>
<div id="finding" hidden></div>
</div>
<section id="comparison">
<h2><span class="number">01</span>Strategy comparison</h2>
<div id="scores" class="scroll" role="region" tabindex="0" aria-label="Aggregate results"></div>
<p class="note" id="token-note"></p>
<details><summary>Metrics and ablations</summary><dl id="key"></dl></details>
</section>
<section id="scenarios">
<div class="row"><h2><span class="number">02</span>Results by scenario</h2>
<label>Metric<select id="metric"></select></label></div>
<div class="scroll" id="heat" role="region" tabindex="0" aria-label="Per-scenario results"></div>
<p class="note" id="heat-note"></p>
</section>
<section id="study" hidden>
<h2><span class="number">+</span>How much history does an agent need?</h2>
<p class="note" id="design"></p>
<div id="sweep" class="scroll" role="region" tabindex="0" aria-label="Task success at different retrieval depths"></div>
<p>Exact lookup uses the project and field keys supplied with the query. Its score shows how much the structured schema simplifies the task. A single retrieved record cannot support both fields in a two-fact question.</p>
</section>
<section id="explorer">
<div class="row"><h2><span class="number">03</span>Trace explorer</h2>
<div class="pager"><span id="count" role="status"></span>
<button id="prev">Previous</button><button id="next">Next</button></div></div>
<div class="filters">
<label>Strategy<select id="strategy"></select></label>
<label>Scenario<select id="scenario"></select></label>
<label>Outcome<select id="error"></select></label>
<button id="reset">Reset</button>
</div>
<article id="trace" aria-live="polite"></article>
</section>
</main>
<footer>Dataset SHA-256 <code id="sha"></code></footer>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const {summary, rows} = JSON.parse(document.getElementById("data").textContent);
const {config, overall, scenarios} = summary;
const $ = id => document.getElementById(id);
const el = (tag, text, cls) => {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
};
const fmt = key => String(key).replaceAll("_", " ").replace(/^./, c => c.toUpperCase());
const strategies = Object.keys(overall);
const cases = Object.keys(scenarios);
const ablations = ["no_updates", "no_gate", "no_scope"];
const methodLabels = new Map([
  ["none", "No memory"], ["vector", "TF-IDF vector"], ["adaptive", "Adaptive"],
  ["no_updates", "− Updates"], ["no_gate", "− Gate"], ["no_scope", "− Scope"]
]);
const method = k => methodLabels.get(k) || fmt(k);
const measures = new Map([
  ["task_success", ["Task success", "Episodes with every requested value and evidence ID correct."]],
  ["recall_at_k", ["Recall@" + config.k, "Coverage of the required historical evidence in the retrieved set."]],
  ["factual_accuracy", ["Fact accuracy", "Fraction of requested fields with correct values, including nulls."]],
  ["hallucination_rate", ["Hallucination", "Incorrect or unsupported non-null claims divided by all non-null claims."]],
  ["retrieval_rate", ["Retrieval calls", "Fraction of episodes that invoked retrieval."]],
  ["avg_tokens", ["Avg. tokens", "Mean input and output token count per episode."]],
  ["p95_ms", ["P95 (ms)", "95th percentile of measured latency on the machine used for this run."]]
]);
const lower = ["hallucination_rate", "avg_tokens", "p95_ms"];
const arrow = k => k === "retrieval_rate" ? "" : lower.includes(k) ? " ↓" : " ↑";
const percent = v => (100 * v).toFixed(1) + "%";
const ms = v => v === 0 ? "0" : Number(v.toPrecision(3)).toString();
const show = (k, v) => v == null ? "—" : k === "p95_ms" ? ms(v) : k === "avg_tokens" ? v.toFixed(1) : percent(v);
function table(target, title, headers) {
  const t = el("table");
  t.setAttribute("aria-label", title);
  const tr = t.createTHead().insertRow();
  for (const label of headers) { const th = el("th",label); th.scope = "col"; tr.append(th); }
  $(target).replaceChildren(t);
  return t.createTBody();
}
function line(body, label, cls = "") {
  const tr = body.insertRow();
  tr.className = cls;
  const th = el("th",label);
  th.scope = "row";
  tr.append(th);
  return tr;
}
$("subtitle").textContent = config.reader === "rules"
  ? "A deterministic reader checks structured memories. These scores measure retrieval and rule-based decisions, without an LLM."
  : "A shared model reads the evidence retrieved by each strategy. Reader · " + config.reader;
const plural = (n, singular, many = singular+"s") => n+" "+(n === 1 ? singular : many);
for (const tag of [plural(config.episodes,"episode"), plural(cases.length,"scenario"),
  plural(strategies.length,"strategy","strategies"), "Top " + config.k, "Seed " + config.seed,
  plural(config.repeats,"timing repeat")]) {
  $("meta").append(el("span",tag,"badge"));
}
$("sha").textContent = config.dataset_sha256;
$("token-note").textContent = "— means undefined. " + (config.tokenizer === "regex_proxy"
  ? "Token counts are lexical estimates and cannot determine billing."
  : config.tokenizer === "api_usage" ? "Token counts come from the server."
  : "Token counts use " + config.tokenizer + " on message bodies and outputs.") + " Latency excludes indexing and scoring.";
const scores = table("scores","Overall metrics",["Strategy", ...Array.from(measures, ([k,[label]])=>label+arrow(k))]);
for (const name of strategies) {
  const tr = line(scores,method(name),ablations.includes(name) ? "ablation" : "");
  for (const key of measures.keys()) {
    const value = overall[name][key];
    const td = el("td",show(key,value));
    if (key === "task_success" && value != null) {
      const bar = el("span",null,"track");
      const fill = el("span",null,"fill");
      fill.style.width = percent(value);
      bar.append(fill);
      td.append(bar);
    }
    tr.append(td);
  }
}
for (const [key,[title,desc]] of measures) {
  $("metric").add(new Option(title,key));
  $("key").append(el("dt",title),el("dd",desc));
}
for (const [name,note] of [
  ["none","The reader gets only the current context."],
  ["vector","TF-IDF cosine similarity ranks historical records."],
  ["adaptive","Skip retrieval when context suffices. Search the project's latest valid records as of the requested day."],
  ["no_updates","Retain all historical versions through the requested day in the project."],
  ["no_gate","Invoke adaptive search even if current context covers the request."],
  ["no_scope","Allow adaptive search to consider all projects."]
]) {
  if (strategies.includes(name)) $("key").append(el("dt",method(name)),el("dd",note));
}
// Choose foreground from the actual cell luminance to maintain AA contrast.
function shade(node, ratio, warm) {
  const dark = warm ? [141,53,20] : [0,87,76];
  const rgb = dark.map(v=>Math.round(248 + (v-248)*ratio));
  const linear = rgb.map(v=>v <= 10 ? v/3294.6 : ((v/255 + .055)/1.055)**2.4);
  const luminance = .2126*linear[0] + .7152*linear[1] + .0722*linear[2];
  node.style.backgroundColor = "rgb("+rgb.join(",")+")";
  node.style.color = luminance > .179 ? "#000" : "#fff";
}
function heatmap() {
  const k = $("metric").value;
  const body = table("heat",measures.get(k)[0],["Scenario",...strategies.map(method)]);
  let max = 0;
  for (const scenario of cases) for (const strategy of strategies)
    max = Math.max(max,scenarios[scenario][strategy]?.[k] ?? 0);
  const scale = ["avg_tokens","p95_ms"].includes(k) ? max || 1 : 1;
  for (const c of cases) {
    const tr = line(body,fmt(c));
    for (const name of strategies) {
      const stats = scenarios[c][name];
      const value = stats?.[k];
      const cell = el("td");
      const b = el("button",show(k,value));
      b.disabled = !stats;
      b.title = fmt(c) + " · " + method(name) + " · " + plural(stats?.n ?? 0,"episode");
      b.setAttribute("aria-label",b.title + " · " + b.textContent + " · View traces");
      if (value != null) shade(b,value/scale,lower.includes(k));
      else b.style.backgroundColor = "#f0f1f1";
      b.onclick = () => {
        $("strategy").value = name;
        $("scenario").value = c;
        $("error").value = "";
        filter();
        $("explorer").scrollIntoView();
        $("strategy").focus({preventScroll:true});
      };
      cell.append(b);
      tr.append(cell);
    }
  }
  $("heat-note").textContent = "Darker cells indicate larger values" +
    (lower.includes(k) ? " (lower is better)." : ".") + " Select a cell to inspect its traces.";
}
$("metric").onchange = heatmap;
heatmap();
const outcome = k => k === "ok" ? "Success" : fmt(k);
const study = summary.sensitivity;
if (study?.length) {
  $("study").hidden = false;
  const seeds = [...new Set(study.map(r=>r.seed))];
  const methods = [...new Set(study.map(r=>r.method))];
  const depths = [...new Set(study.map(r=>r.k))];
  const count = study.filter(r=>r.method===methods[0] && r.k===depths[0]).reduce((n,r)=>n+r.episodes,0);
  $("design").textContent = "Separate Python rules study · "+count+" episodes · seeds "+seeds.join(", ")+" · same templates across seeds. Cells show task success.";
  const tableBody = table("sweep","Retrieval depth",["Method",...depths.map(k=>"Top "+k)]);
  for (const name of methods) {
    const row = line(tableBody,name==="key_lookup" ? "Exact key lookup" : method(name));
    for (const k of depths) {
      const wins = study.filter(r=>r.k===k && r.method===name).reduce((n,r)=>n+r.successes,0);
      const cell = el("td",(100*wins/count).toFixed(2)+"%");
      cell.title = wins + " / " + count;
      row.append(cell);
    }
  }
}
const paired = summary.paired_task_success;
if (paired) {
  const panel = $("finding");
  panel.hidden=false;
  const pp = n => (n>0 ? "+" : "") + (n*100).toFixed(1);
  const [lo,hi] = paired.interval_95;
  panel.append(el("h3","Adaptive vs. TF-IDF · " + pp(paired.adaptive_minus_vector) + " percentage points in task success"),
    el("p",paired.wins + " wins, " + paired.losses + " losses and " +
    (config.episodes - paired.wins - paired.losses) + " ties. Paired 95% bootstrap interval within these scenarios, " +
    pp(lo) + " to " + pp(hi) + " percentage points."));
  const better = new Set(rows.filter(r => r.strategy === "adaptive" && r.success).map(r=>r.id));
  const example = rows.find(r => r.strategy === "vector" && !r.success && better.has(r.id));
  if (example) {
    const jump = el("button","Inspect a TF-IDF failure that adaptive solved  ↓");
    jump.onclick = () => {
      $("strategy").value="vector";
      $("scenario").value=example.scenario;
      $("error").value=example.error;
      filter(example.id);
      $("explorer").scrollIntoView();
      $("strategy").focus({preventScroll:true});
    };
    panel.append(jump);
  }
}
let matches = [], index = 0;
const filters = ["strategy","scenario","error"];
function filter(episode = null) {
  matches = rows.filter(row => filters.every(k => !$(k).value || $(k).value === row[k]));
  index = episode === null ? 0 : Math.max(0,matches.findIndex(row => row.id === episode));
  trace();
}
for (const [id, keys, showKey, all] of [
  ["strategy", strategies, method, "All strategies"],
  ["scenario", cases, fmt, "All scenarios"],
  ["error", Array.from(new Set(rows.map(r=>r.error))).sort(), outcome, "All outcomes"]
]) {
  $(id).add(new Option(all,""));
  for (const key of keys) $(id).add(new Option(showKey(key),key));
  $(id).onchange = () => filter();
}
$("reset").onclick = () => {for (const k of filters) $(k).value = ""; filter();};
$("prev").onclick = () => {if (index > 0) {index--; trace();}};
$("next").onclick = () => {if (index+1 < matches.length) {index++; trace();}};
function evidence(title, records, empty) {
  const box = el("div");
  box.append(el("h3",title + " · " + records.length));
  if (!records.length) box.append(el("p",empty,"note"));
  for (const e of records) {
    const entry = el("div",null,"event");
    entry.append(el("code",e.id + " · day " + e.day + " · " + e.op),
      el("p",e.text),el("span",e.project + " / " + e.field + " · " + (e.value ?? "null"),"note"));
    box.append(entry);
  }
  return box;
}
function trace() {
  const row = matches[index];
  $("count").textContent = (row ? index+1 : 0) + " / " + matches.length;
  $("prev").disabled = index === 0;
  $("next").disabled = index+1 >= matches.length;
  const root = $("trace");
  root.replaceChildren();
  if (!row) {
    root.append(el("p","No matching traces. Reset the filters to see every result."));
    return;
  }
  const title = el("div",null,"row");
  title.append(el("code",row.id + " / " + fmt(row.scenario) + " / " + method(row.strategy)),
    el("span",outcome(row.error),row.success ? "badge" : "badge alert"));
  root.append(title,el("p",row.question,"question"));
  const peers = rows.filter(r => r.id === row.id && r.scenario === row.scenario);
  if (peers.length > 1) {
    const compare = el("div",null,"compare");
    compare.setAttribute("role","group");
    compare.setAttribute("aria-label","Compare this episode across strategies");
    for (const peer of peers) {
      const b = el("button",method(peer.strategy) + (peer.success ? " · pass" : " · fail"));
      b.disabled = peer === row;
      b.setAttribute("aria-pressed",String(b.disabled));
      b.onclick = () => {
        $("strategy").value = peer.strategy;
        $("error").value = "";
        filter(peer.id);
        $("strategy").focus({preventScroll:true});
      };
      compare.append(b);
    }
    root.append(compare);
  }
  const scroll = el("div",null,"scroll");
  scroll.id = "fields";
  scroll.tabIndex = 0;
  scroll.setAttribute("role","region");
  scroll.setAttribute("aria-label","Field and evidence check");
  root.append(scroll);
  const body = table("fields","Field values and citations",["Field","Expected","Predicted"]);
  for (const f of new Set([...Object.keys(row.gold), ...Object.keys(row.prediction)])) {
    const tr = line(body,fmt(f));
    const g = row.gold[f], p = row.prediction[f];
    const visible = p && (p.evidence === null || row.context.concat(row.retrieved).some(e=>e.id===p.evidence));
    const correct = g && p && visible && g.value === p.value && g.evidence === p.evidence;
    for (const item of [g,p]) {
      const td = el("td",item ? (item.value ?? "null") + " " : "Missing field");
      if (item) td.append(el("code",item.evidence ?? "no citation"));
      if (item === p && !correct) { td.className = "miss"; td.append(" · mismatch"); }
      tr.append(td);
    }
  }
  root.append(el("p",row.tokens + " tokens · " + ms(row.latency_ms) + " ms","note"));
  const group = el("div",null,"evidence");
  group.append(evidence("Current context",row.context,"No inline facts."),
    evidence("Retrieved evidence",row.retrieved,"No historical records returned."));
  root.append(group);
}
filter();
</script>
</body>
</html>
"""
