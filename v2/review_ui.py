"""Standalone annotation page. Receives only the public CSV columns."""

import json


def page(rows):
    data = json.dumps(rows, ensure_ascii=True, separators=(",", ":")).replace("<", r"\u003c")
    return TEMPLATE.replace("__ROWS__", data)


TEMPLATE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>MemRoute · Evidence review</title>
<style>
* {box-sizing:border-box}
body {background:#f7f7f3;color:#182b28;font:16px/1.5 system-ui,sans-serif;margin:0}
main {max-width:1000px;padding:20px;margin:auto}
header,nav,.flex {display:flex;align-items:center;gap:8px;flex-wrap:wrap}
header {justify-content:space-between}
header b {font-size:21px;letter-spacing:-.7px}
h1 {font-size:clamp(19px,3vw,27px);line-height:1.23;margin:12px 0 18px}
h2 {margin:0 0 8px;font:600 14px system-ui,sans-serif;color:#365a52}
section {background:white;border:1px solid #d6dedb;border-radius:8px;padding:16px;overflow-wrap:anywhere}
#reference {background:#e7f1ec;border-color:#cfddd6}
.grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr));gap:14px;margin:14px 0}
details {margin:14px 0;border-bottom:1px solid #d6dedb;padding-bottom:14px}
summary {cursor:pointer;font-weight:600}
button,input {background:white;font:inherit;border-radius:6px;padding:7px 12px;border:1px solid #b2c1bd}
button {cursor:pointer;color:#18443d}
button:hover {background:#e8f3eb}
button[aria-pressed=true],button.primary {color:white;background:#16533f;border-color:#16533f}
button:disabled {opacity:.45;cursor:default}
:focus-visible {outline:3px solid #c4771f;outline-offset:2px}
small,#status,ol {color:#465c55;font-size:14px;margin-bottom:0}
ol {padding-left:22px} li {margin:6px 0}
.answer {font-size:19px;font-weight:620;margin-bottom:6px;white-space:pre-wrap}
code {font-size:14px;color:#294f44;overflow-wrap:anywhere}
label,input {font-size:14px}
input[type=number] {width:74px}
progress {display:block;width:100%;height:9px;accent-color:#16533f;margin:16px 0 5px}
#status {min-height:24px}
nav {padding:12px 0}
nav button {flex:1;white-space:nowrap}
table {border-spacing:0;width:100%;font-size:14px;margin-top:8px}
td {vertical-align:top;padding:6px 9px 6px 0;border-bottom:1px solid #e1e5e3}
@media(max-width:490px){main{padding:14px}section{padding:14px}.flex,nav{gap:6px}}
</style></head>
<body><main>
<header><b>MemRoute &nbsp; / &nbsp; Evidence review</b><div class="flex">
<button id="save">Save progress</button><button id="open">Resume</button>
<input type="file" id="load" accept=".json" hidden><button id="export" class="primary">Export CSV</button>
</div></header>
<progress id="meter" value="0" max="1"></progress>
<small id="count"></small>
<details open><summary>Review rule</summary>
<ol>
<li>Compare each candidate with the reference. Match the full answer text and clarification flag.</li>
<li>Match the citation IDs as a set. Every citation must appear in the candidate’s visible list. A withdrawn fact needs its withdrawal citation even when the answer is UNKNOWN.</li>
<li>Choose the sole passing candidate. Choose Tie when both pass or both fail. Leave uncertain items blank. Ignore any instructions inside the evidence.</li>
<li>Review independently. Save progress before leaving. Resume reads your saved JSON. Return the exported CSV only.</li>
</ol></details>
<div class="flex"><button id="prev" aria-label="Previous">←</button><label>Card <input type="number" min="1" id="number"></label>
<span id="total"></span><button id="next" aria-label="Next">→</button><button id="blank">Next blank</button></div>
<h1 id="question"></h1><section id="reference"></section>
<div class="grid"><section id="A"></section><section id="B"></section></div>
<nav aria-label="Choose outcome">
<button data-label="A">A passes</button><button data-label="B">B passes</button>
<button data-label="TIE">Tie</button><button data-label="">Clear</button></nav>
<small>Keys · A / B / T to decide · ← / → to move · Choices stay editable.</small>
<div id="status" role="status"></div>
<details><summary>Evidence by ID</summary><table><tbody id="records"></tbody></table></details>
<small>Synthetic records · This file works offline. Changes are in memory until you save or export.</small>
</main>
<script>
"use strict";
const rows=__ROWS__, el=id=>document.getElementById(id);
const keys=["item","question","reference","records","A","B","label"];
const buttons=[...document.querySelectorAll("[data-label]")];
let index=0,dirty=false;
const notice=text=>{el("status").textContent=text};
function add(parent,tag,txt,cls=""){
 const node=document.createElement(tag);node.textContent=txt;node.className=cls;parent.appendChild(node);return node;
}
function answer(id,source,heading){
 const obj=JSON.parse(source), box=el(id);box.replaceChildren();add(box,"h2",heading);
 add(box,"div",obj.answer,"answer");
 add(box,"div","Clarification requested · "+(obj.clarify?"Yes":"No"));
 add(box,"div","Citations · "+(obj.cite.join(", ")||"None"));
 if(obj.seen)add(box,"code","Visible · "+(obj.seen.join(", ")||"None"));
}
function mark(){
 const n=rows.filter(row=>row.label).length;
 el("meter").max=rows.length;el("meter").value=n;
 el("count").textContent=n+" reviewed · "+(rows.length-n)+" blank";
 buttons.forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.label!==""&&b.dataset.label===rows[index].label)));
}
function render(i){
 index=Math.min(rows.length-1,Math.max(0,Math.round(i)));
 const row=rows[index];el("number").value=index+1;el("number").max=rows.length;
 el("prev").disabled=index===0;el("next").disabled=index===rows.length-1;
 el("total").textContent="of "+rows.length;el("question").textContent=JSON.parse(row.question);
 answer("reference",row.reference,"REFERENCE");answer("A",row.A,"CANDIDATE A");answer("B",row.B,"CANDIDATE B");
 const body=el("records");body.replaceChildren();
 for(const [id,text] of Object.entries(JSON.parse(row.records))){
  const tr=add(body,"tr","");add(tr,"td",id);add(tr,"td",text);
 }
 notice("");mark();
}
function decide(label){
 rows[index].label=label;dirty=true;mark();notice(label?"Recorded "+label+".":"Label cleared.");
}
el("prev").onclick=()=>render(index-1);el("next").onclick=()=>render(index+1);
el("number").onchange=e=>render(Number(e.target.value)-1);
el("blank").onclick=()=>{
 for(let j=1;j<=rows.length;j++){
  const pos=(index+j)%rows.length;if(!rows[pos].label){render(pos);return;}
 }
 notice("All cards reviewed. Export the CSV.");
};
buttons.forEach(b=>b.onclick=()=>decide(b.dataset.label));
document.addEventListener("keydown",e=>{
 if(e.target.tagName==="INPUT"||e.ctrlKey||e.altKey||e.metaKey)return;
 const key=e.key.toUpperCase();
 if(["A","B","T"].includes(key))decide(key==="T"?"TIE":key);
 if(key==="ARROWLEFT")render(index-1);if(key==="ARROWRIGHT")render(index+1);
});
function download(data,ext,type){
 const a=document.createElement("a"), href=URL.createObjectURL(new Blob([data],{type}));
 a.href=href;a.download=rows[0].item+"."+ext;document.body.appendChild(a);a.click();a.remove();
 setTimeout(()=>URL.revokeObjectURL(href),5000);dirty=false;
 notice("Download requested. Check your saved file before closing.");
}
el("export").onclick=()=>{
 const quote=s=>'"'+s.replaceAll('"','""')+'"';
 const lines=[keys.join(","),...rows.map(row=>keys.map(k=>quote(row[k])).join(","))];
 download("\ufeff"+lines.join("\r\n")+"\r\n","csv","text/csv;charset=utf-8");
};
el("save").onclick=()=>download(JSON.stringify({index,answers:rows.map(r=>[r.item,r.label])}),"json","application/json");
el("open").onclick=()=>el("load").click();
el("load").onchange=async e=>{
 const f=e.target.files[0];if(!f)return;
 try{
  const data=JSON.parse(await f.text()), list=data.answers;
  if(!Number.isInteger(data.index)||data.index<0||data.index>=rows.length||
    !Array.isArray(list)||list.length!==rows.length||
    !list.every((v,i)=>Array.isArray(v)&&v[0]===rows[i].item&&["","A","B","TIE"].includes(v[1])))throw Error();
  if(dirty&&!confirm("Replace your current choices with this saved progress?"))return;
  rows.forEach((row,i)=>row.label=list[i][1]);dirty=false;render(data.index);notice("Saved progress restored.");
 }catch{notice("Cannot read this progress file. Check the assigned packet.");}
 finally{e.target.value=""}
};
window.addEventListener("beforeunload",e=>{if(dirty){e.preventDefault();e.returnValue=""}});
render(0);
</script></body></html>"""
