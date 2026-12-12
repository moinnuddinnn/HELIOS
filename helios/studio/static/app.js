'use strict';
const $ = id => document.getElementById(id);
let token = '', network = null, research = null, busy = false, generation = 0;
const esc = v => String(v ?? '—').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num = (v,d=3) => typeof v === 'number' && Number.isFinite(v) ? v.toFixed(d) : '—';
const percent = v => typeof v === 'number' ? num(v*100,1)+'%' : '—';
const short = v => v ? String(v).slice(0,12)+'…' : '—';
function table(headers, rows) {
  if (!rows.length) return '<p>No records available.</p>';
  return '<div class="scroll"><table><thead><tr>'+headers.map(h=>`<th>${esc(h)}</th>`).join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>`<td>${esc(v)}</td>`).join('')+'</tr>').join('')+'</tbody></table></div>';
}
async function api(path, options={}) {
  if (!token) throw Error('Connect with your operator token first.');
  const response = await fetch(path, {...options, headers:{'X-Helios-Token':token,'Content-Type':'application/json'},cache:'no-store'});
  const data = await response.json();
  if (!response.ok) throw Error(typeof data.detail==='string'?data.detail:JSON.stringify(data.detail??data));
  return data;
}
function message(text){$('message').textContent=text;}
function taskRows(tasks){return tasks.map(t=>[short(t.id),t.spec.kind,t.state,t.worker_id,t.attempts,t.selection,num(t.report?.result?.runtime_seconds,5)]);}
function renderNetwork(data){
  network=data;
  window.dispatchEvent(new CustomEvent('helios:network',{detail:data}));
  const workers=data.workers, tasks=data.tasks, completed=tasks.filter(t=>t.state==='completed');
  const cards=[['Registered workers',workers.length],['Online workers',workers.filter(w=>w.online).length],['Queued',tasks.filter(t=>t.state==='queued').length],['Running',tasks.filter(t=>t.state==='running').length],['Completed',completed.length]];
  $('cards').innerHTML=cards.map(([k,v])=>`<div class="card"><small>${esc(k)}</small><strong>${esc(v)}</strong></div>`).join('');
  const headers=['Task','Workload','Status','Worker','Attempts','Selection','Runtime (s)'];
  $('recent').innerHTML=table(headers,taskRows(tasks.slice(-8).reverse()));
  $('task-table').innerHTML=table(headers,taskRows(tasks.slice().reverse()));
  $('worker-table').innerHTML=table(['Worker','Status','CPU','Cores','RAM available (MiB)','Assumed W','Assumed g/kWh'],workers.map(w=>[w.worker_id,w.online?'Online':'Offline',w.cpu_model,w.logical_cores,num(w.available_ram_mb,0),w.assumed_power_watts,w.carbon_intensity]));
  const grouped=new Map();
  for(const t of completed){const r=t.report?.result??{};const method=r.energy_method??'UNAVAILABLE';const scope=r.energy_scope??'unknown';const k=method+' / '+scope;const g=grouped.get(k)??{count:0,joules:0,observed:0};g.count++;if(typeof r.energy_joules==='number'&&Number.isFinite(r.energy_joules)){g.joules+=r.energy_joules;g.observed++;}grouped.set(k,g);}
  $('energy').innerHTML=table(['Method / scope','Reports','Energy observations','Reported energy (Wh)'],[...grouped].map(([k,v])=>[k,v.count,v.observed,v.observed?num(v.joules/3600,6):'—']));
  const previous=$('task-select').value;
  $('task-select').replaceChildren(...tasks.slice().reverse().map(t=>{const o=document.createElement('option');o.value=t.id;o.textContent=`${short(t.id)} ${t.spec.kind} / ${t.state}`;return o;}));
  if(tasks.some(t=>t.id===previous)) $('task-select').value=previous;
  showTask();
}
function showTask(){const t=network?.tasks.find(x=>x.id===$('task-select').value);$('task-detail').textContent=t?JSON.stringify(t,null,2):'No task available.';}
async function refresh(){if(!token||busy)return;busy=true;const g=generation;try{const data=await api('/network');if(g!==generation)return;renderNetwork(data);$('connection').textContent='Connected';message('Live network refreshed at '+new Date().toLocaleTimeString());}catch(e){if(g===generation){$('connection').textContent='Unavailable';message(e.message+' — displayed data may be stale.');}}finally{busy=false;}}
function renderComparison(){const report=research?.[$('experiment').value];const rows=report?.summary??[];const max=Math.max(0,...rows.map(r=>r.mean_emissions_grams??0));$('comparison').innerHTML=table(['Policy','Energy (kWh)','Carbon (g)','Response (s)','Completed','Wh/job','Reward'],rows.map(r=>[r.policy,num(r.mean_energy_kwh,5),num(r.mean_emissions_grams),num(r.mean_response_seconds,2),percent(r.mean_completion_rate),num(r.energy_per_completed_job_wh,4),num(r.mean_reward,2)]));if(rows.length&&max>0){$('comparison').insertAdjacentHTML('beforeend','<p>Estimated simulated emissions (relative scale)</p>'+rows.map(r=>`<div style="display:flex;align-items:center;gap:12px;margin:7px 0"><span style="width:120px">${esc(r.policy)}</span><div class="barbg"><div class="bar" style="width:${Math.max(0,Math.min(100,100*(r.mean_emissions_grams??0)/max))}%"></div></div><span>${num(r.mean_emissions_grams)} g</span></div>`).join(''));}}
function renderResearch(){renderComparison();const r=research?.prediction;const runtime=r?.runtime;$('prediction').innerHTML=runtime?`<p>Selected: <strong>${esc(runtime.selected_model)}</strong> · ${esc(runtime.observations)} observations · ${esc(runtime.holdout_observations)} held out</p>`+table(['Model','CV MAE (s)','CV RMSE (s)','CV MAPE (%)'],Object.entries(runtime.cross_validation??{}).map(([k,v])=>[k,num(v.mae,6),num(v.rmse,6),num(v.mape_percent,2)]))+`<p>Held-out MAE: ${num(runtime.holdout_metrics?.mae,6)} s · Energy: ${esc(r.energy_status)}</p>`:'<p>No prediction report found.</p>';
 const h=(research?.dqn?.training_history??[]).filter(x=>Number.isFinite(x.reward));if(!h.length){$('training').textContent='No training history found.';return;}const min=Math.min(...h.map(x=>x.reward)),max=Math.max(...h.map(x=>x.reward));const points=h.map((x,i)=>`${20+i*660/Math.max(1,h.length-1)},${180-(x.reward-min)*155/(max-min||1)}`).join(' ');$('training').innerHTML=`<svg viewBox="0 0 700 200" role="img" aria-label="DQN reward by episode"><path d="M20 15V180H680" stroke="#687786" fill="none"/><polyline points="${points}" fill="none" stroke="#61e2b4" stroke-width="3"/></svg><p>${h.length} episodes · Reward range ${num(min,2)} to ${num(max,2)} · ${esc(research.dqn.gradient_updates)} gradient updates</p>`;}
async function loadResearch(){const g=generation;try{const data=await api('/studio/research');if(g===generation){research=data;renderResearch();}}catch(e){if(g===generation)$('comparison').textContent=e.message;}}
async function loadLedger(){const g=generation;try{const d=await api('/studio/ledger');if(g!==generation)return;const r=d.report;$('ledger-report').innerHTML=r?`<p>Saved CLI report · Chain ${esc(r.chain_id)} · Contract ${esc(r.contract)} · Recorded ${esc(r.total_on_chain)}</p>`+table(['Task','Commitment','Transaction','Block','Gas','Historical status'],(r.records??[]).map(x=>[short(x.task_id),short(x.report_hash),x.transaction_hash,x.block_number,x.gas_used,x.status])):'<p>No saved ledger report. Run the ledger CLI sync command.</p>';}catch(e){if(g===generation)$('ledger-report').textContent=e.message;}}
async function verifyLive(){const b=$('verify-live'),g=generation;b.disabled=true;$('live-result').textContent='Checking local chain…';try{const r=await api('/studio/ledger/live');if(g===generation)$('live-result').innerHTML=`<p>Live chain ${esc(r.chain_id)} · ${esc(r.total_on_chain)} on-chain completions</p>`+table(['Task','Current commitment status'],r.records.map(x=>[x.task_id,x.status]));}catch(e){if(g===generation)$('live-result').textContent=e.message;}finally{b.disabled=false;}}
$('auth').addEventListener('submit',async e=>{e.preventDefault();generation++;window.dispatchEvent(new Event('helios:workload-session-reset'));token=$('token').value.trim();$('token').value='';await refresh();});
$('lock').addEventListener('click',()=>{generation++;token='';network=null;research=null;window.dispatchEvent(new Event('helios:lock'));$('token').value='';for(const id of ['cards','recent','energy','worker-table','task-table','task-select','task-detail','comparison','prediction','training','ledger-report','live-result','submission'])$(id).replaceChildren();$('connection').textContent='Locked';message('Disconnected. Enter your token to reconnect.');});
for(const b of document.querySelectorAll('nav button'))b.addEventListener('click',()=>{for(const p of document.querySelectorAll('.page'))p.hidden=p.id!==b.dataset.page;for(const n of document.querySelectorAll('nav button'))n.classList.toggle('active',n===b);$('title').textContent=b.textContent.trim().replace(/^\d+\s*/, '');if(b.dataset.page==='research')loadResearch();if(b.dataset.page==='ledger')loadLedger();});
$('task-select').addEventListener('change',showTask);$('experiment').addEventListener('change',renderComparison);$('research-refresh').addEventListener('click',loadResearch);$('ledger-refresh').addEventListener('click',loadLedger);$('verify-live').addEventListener('click',verifyLive);
const form=$('submit-form');form.elements.kind.addEventListener('change',()=>{const k=form.elements.kind.value;const preset=k==='train_mlp'?[64,15,128,50]:k==='train_random_forest'?[100,1,200,1]:[512,30,2048,100];form.elements.size.value=preset[0];form.elements.iterations.value=preset[1];form.elements.size.max=preset[2];form.elements.iterations.max=preset[3];});
form.addEventListener('submit',async e=>{e.preventDefault();const button=form.querySelector('button'),g=generation;button.disabled=true;const data=Object.fromEntries(new FormData(form));for(const k of ['size','iterations','threads','deadline_seconds'])data[k]=Number(data[k]);try{const r=await api('/tasks',{method:'POST',body:JSON.stringify(data)});if(g===generation){$('submission').textContent='Submitted: '+r.task_id;await refresh();}}catch(e){if(g===generation)$('submission').textContent=e.message;}finally{button.disabled=false;}});
window.addEventListener('helios:refresh',refresh);
window.addEventListener('helios:workload-request',event=>{
  event.preventDefault();
  const {action,spec,resolve,reject}=event.detail;
  const paths={preview:'/fusion/preview',submit:'/tasks'};
  if(!Object.hasOwn(paths,action)||!token||$('connection').textContent!=='Connected'){
    reject(new Error('Connect to HELIOS before submitting or previewing.'));return;
  }
  const g=generation;
  api(paths[action],{method:'POST',body:JSON.stringify(spec)}).then(result=>{
    if(g!==generation){reject(new Error('Session changed'));return;}
    resolve(result);
    if(action==='submit')refresh();
  }).catch(error=>{
    if(g!==generation){reject(new Error('Session changed'));return;}
    reject(error);
  });
});
setInterval(refresh,3000);

window.addEventListener('helios:task-verify',event=>{
  event.preventDefault();
  const {resolve,reject}=event.detail;
  if(!token||$('connection').textContent!=='Connected'){
    reject(new Error('Connect to HELIOS before checking evidence.'));return;
  }
  const g=generation;
  api('/studio/ledger/live').then(result=>{
    if(g!==generation){reject(new Error('Session changed'));return;}
    resolve(result);
  }).catch(error=>reject(g===generation?error:new Error('Session changed')));
});

window.addEventListener('helios:research-v2-request',event=>{
  event.preventDefault();
  const {resolve,reject}=event.detail;
  if(!token||$('connection').textContent!=='Connected'){
    reject(new Error('Connect to HELIOS before loading research.'));return;
  }
  const g=generation;
  api('/studio/research/v2').then(result=>{
    if(g!==generation){reject(new Error('Session changed'));return;}
    resolve(result);
  }).catch(error=>reject(g===generation?error:new Error('Session changed')));
});
