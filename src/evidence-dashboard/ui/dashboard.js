const byId=id=>document.getElementById(id);
const state={components:[],evidence:[]};
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const fmt=(n,u="")=>n===null||n===undefined?"—":Number(n).toLocaleString(undefined,{maximumFractionDigits:4})+u;
const pill=v=>'<span class="pill '+esc(v)+'">'+esc(v)+'</span>';
async function api(path){const r=await fetch(path,{cache:"no-store"});if(!r.ok)throw Error("HTTP "+r.status);return r.json();}
function summary(){
 const e=state.evidence,c=state.components;
 byId("mComponents").textContent=c.length;byId("mObservations").textContent=e.length;
 byId("mFailures").textContent=e.filter(x=>x.verdict==="FAIL").length;
 byId("mAbstain").textContent=e.filter(x=>x.verdict==="ABSTAIN").length;
 byId("recordCount").textContent=e.length+" records · newest first";
}
function components(){
 const q=byId("search").value.toLowerCase(),f=byId("filter").value;
 const list=state.components.filter(c=>(c.name+" "+c.component_id).toLowerCase().includes(q)&&(f==="ALL"||c.latest_verdict===f));
 byId("components").innerHTML=list.length?list.map(c=>{
 const n=c.observations||0,p=c.passes||0,x=c.failures||0,a=c.abstentions||0;
 return '<article class="card" tabindex="0" role="button" data-component="'+esc(c.component_id)+'"><div class="cardtop"><div><h4>'+esc(c.name)+'</h4><code>'+esc(c.component_id)+'</code></div>'+pill(c.latest_verdict||"ABSTAIN")+'</div><div class="counts"><span><b>'+n+'</b> runs</span><span><b>'+p+'</b> pass</span><span><b>'+x+'</b> fail</span><span><b>'+a+'</b> abstain</span></div><div class="bar"><i class="p" style="width:'+(n?p/n*100:0)+'%"></i><i class="f" style="width:'+(n?x/n*100:0)+'%"></i><i class="a" style="width:'+(n?a/n*100:0)+'%"></i></div><div class="foot"><span>Latest observed verdict</span><span>Inspect evidence ↗</span></div></article>';
 }).join(""):'<div class="empty">No components match this filter.</div>';
}
function evidenceRows(){
 const e=state.evidence;
 byId("rows").innerHTML=e.length?e.map(x=>{const p=x.payload,u=p.unit||"";
 return '<tr tabindex="0" data-evidence="'+x.evidence_id+'"><td>'+esc(p.component_name)+'<small>'+esc(p.metric)+' · #'+x.evidence_id+'</small></td><td>'+fmt(p.claimed,u)+'</td><td>'+fmt(p.measured,u)+'</td><td>'+fmt(x.discrepancy,u)+'</td><td>'+pill(x.verdict)+'</td><td>'+esc(new Date(x.created_at).toLocaleString())+'</td></tr>';
 }).join(""):'<tr><td colspan="6" class="empty">No evidence recorded. No synthetic measurements are preloaded.</td></tr>';
}
function detail(x){
 const p=x.payload||{},u=p.unit||"";
 byId("detailTitle").textContent=(p.component_name||p.component_id||"Observation")+" · #"+x.evidence_id;
 const fields=[["VERDICT",pill(x.verdict)],["METRIC",esc(p.metric)],["CLAIMED",fmt(p.claimed,u)],["MEASURED",fmt(p.measured,u)],["ABSOLUTE DELTA",fmt(x.discrepancy,u)],["TOLERANCE",fmt(p.tolerance,u)],["TEST / ENVIRONMENT",esc((p.test_id||"—")+" / "+(p.environment||"—"))],["MEASUREMENT TIME",esc(p.measured_at||x.created_at)],["RAW SOURCE",esc(p.source||"Not supplied")]];
 byId("detailBody").innerHTML='<div class="detailgrid">'+fields.map(f=>'<article><label>'+f[0]+'</label><strong>'+f[1]+'</strong></article>').join("")+'</div><p class="muted">'+esc(x.rationale||"No rationale recorded.")+'</p><p class="eyebrow">RAW EVIDENCE PAYLOAD</p><pre>'+esc(JSON.stringify(p.raw||{},null,2))+'</pre><p class="eyebrow">INTEGRITY PROVENANCE</p><pre>SHA-256: '+esc(x.event_hash)+'\nPREVIOUS: '+esc(x.previous_hash||"")+'</pre>';
 byId("detail").hidden=false;byId("detail").scrollIntoView({behavior:"smooth",block:"start"});
}
async function load(){
 try{
 const results=await Promise.all([api("/api/components"),api("/api/evidence?limit=500"),api("/api/health")]);
 state.components=results[0].components;state.evidence=results[1].evidence;
 const chain=results[2].chain;byId("health").className="health "+(chain.valid?"ok":"bad");
 byId("healthText").textContent=chain.valid?"LEDGER ONLINE":"CHAIN INVALID";
 byId("chainText").textContent=chain.valid?"CHAIN · "+chain.checked+" VERIFIED":"CHAIN · BROKEN AT #"+chain.broken_at;
 summary();components();evidenceRows();
 }catch(err){byId("health").className="health bad";byId("healthText").textContent="API UNAVAILABLE";byId("chainText").textContent=err.message;byId("components").innerHTML='<div class="empty">Local API unavailable. Start with: python -m src.evidence-dashboard.server</div>';}
}
byId("search").addEventListener("input",components);byId("filter").addEventListener("change",components);
byId("components").addEventListener("click",e=>{const card=e.target.closest("[data-component]");if(card)api("/api/history?component_id="+encodeURIComponent(card.dataset.component)).then(r=>{if(r.history[0])detail(r.history[0]);});});
byId("rows").addEventListener("click",e=>{const row=e.target.closest("[data-evidence]");if(row){const x=state.evidence.find(v=>String(v.evidence_id)===row.dataset.evidence);if(x)detail(x);}});
byId("close").addEventListener("click",()=>byId("detail").hidden=true);
load();setInterval(load,15000);
