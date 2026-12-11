'use strict';
const $ = id => document.getElementById(id);
let token = '', generation = 0, timer = null, refreshing = false;
function label(id, value) { $(id).textContent = value; }
function node(parent, type, value) { const el = document.createElement(type); el.textContent = value; parent.append(el); return el; }
function table(parent, rows, keys) {
  if (!rows.length) { node(parent, 'p', 'No records.'); return; }
  const wrap = document.createElement('div'); wrap.style.overflowX = 'auto'; parent.append(wrap);
  const t = document.createElement('table'); wrap.append(t);
  const head = t.createTHead().insertRow(); keys.forEach(k => node(head, 'th', k));
  const body = t.createTBody(); rows.forEach(row => { const tr = body.insertRow(); keys.forEach(k => { const v = row[k]; node(tr, 'td', v === null || v === undefined ? '—' : typeof v === 'number' ? Number(v.toPrecision(5)).toString() : String(v)); }); });
}
async function api(path, data) {
  const current = generation;
  const opts = {headers: {'X-Helios-Token': token}};
  if (data !== undefined) { opts.method = 'POST'; opts.headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(data); }
  const response = await fetch(path, opts); const result = await response.json();
  if (current !== generation) throw new Error('Session changed');
  if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : JSON.stringify(result.detail));
  return result;
}
function spec() { const d = Object.fromEntries(new FormData($('spec'))); ['size','iterations','threads','deadline_seconds'].forEach(k => d[k] = Number(d[k])); return d; }
function clearViews() { ['status','workers','tasks','prediction','ledger','reports'].forEach(id => $(id).replaceChildren()); }
function controls(enabled) { ['refresh','preview','submit','verify','research'].forEach(id => $(id).disabled = !enabled); }
function reportError(err) { if (err.message !== 'Session changed') label('message', err.message); }
async function refresh() {
  if (!token || refreshing) return; refreshing = true;
  try {
    const [s, net] = await Promise.all([api('/fusion/status'), api('/network')]);
    label('status', 'Model: '+s.model+' | RL and MILP: '+s.rl_and_milp+' | Last automatic ledger status: '+(s.automatic_ledger ? s.automatic_ledger.state+' at '+new Date(s.automatic_ledger.checked_at*1000).toLocaleTimeString() : 'Not available'));
    $('workers').replaceChildren(); node($('workers'),'h3','Workers'); table($('workers'),net.workers,['worker_id','online','cpu_model','logical_cores','available_ram_mb']);
    $('tasks').replaceChildren(); node($('tasks'),'h3','Recent tasks'); table($('tasks'),net.tasks.slice(-12).reverse().map(t=>({...t,kind:t.spec.kind,runtime:t.report?.result?.runtime_seconds,energy_method:t.report?.result?.energy_method})),['id','kind','state','worker_id','selection','runtime','energy_method']);
  } catch(err) {reportError(err);} finally { refreshing=false; }
}
$('connect').addEventListener('submit', async e => { e.preventDefault(); generation++; clearInterval(timer); token=$('token').value; $('token').value=''; clearViews(); controls(false); try {await api('/fusion/status'); controls(true); label('message','Connected. Token retained in memory only.'); await refresh(); timer=setInterval(refresh,4000);} catch(err){reportError(err);} });
$('lock').onclick=()=>{generation++; token=''; $('token').value=''; clearInterval(timer); controls(false); clearViews(); label('message','Locked.');};
$('refresh').onclick=refresh;
$('preview').onclick=async()=>{if(!$('spec').reportValidity()) return; try{const p=await api('/fusion/preview',spec()); const el=$('prediction'); el.replaceChildren(); node(el,'p',p.scope); node(el,'p','All eligible candidates comparable: '+p.all_candidates_comparable); table(el,p.workers.map(w=>({...w,point:w.prediction?.runtime_seconds,lower:w.prediction?.lower_seconds,upper:w.prediction?.upper_seconds})),['worker_id','eligible_now','supported','reason','point','lower','upper','estimated_upper_energy_joules','estimated_upper_emissions_grams']);}catch(err){reportError(err);}};
$('spec').onsubmit=async e=>{e.preventDefault(); $('submit').disabled=true; try{const r=await api('/tasks',spec()); label('message','Submitted: '+r.task_id); await refresh();}catch(err){reportError(err);}finally{if(token) $('submit').disabled=false;}};
$('verify').onclick=async()=>{try{const r=await api('/studio/ledger/live'); const el=$('ledger'); el.replaceChildren(); node(el,'p','Chain '+r.chain_id+' | Contract '+r.contract+' | On-chain completions '+r.total_on_chain); table(el,r.records,['task_id','status']);}catch(err){reportError(err);}};
$('research').onclick=async()=>{try{const r=await api('/fusion/research'); const el=$('reports'); el.replaceChildren(); for(const [key,report] of Object.entries(r)){node(el,'h3',key); if(!report){node(el,'p','Report unavailable');continue;} node(el,'p',report.data_origin||'See source report for provenance'); if(key==='prediction'){node(el,'p','Selected model: '+report.selected_model); table(el,Object.entries(report.cross_validation).map(([model,v])=>({model,...v})),['model','mae_seconds','mean_absolute_log_error','mape_percent']); node(el,'p','Held-out: '+JSON.stringify(report.holdout_metrics)); node(el,'p','Interval: '+JSON.stringify(report.interval));}else if(key==='benchmark'){node(el,'p',`${report.observations} observations; ${report.energy_measured_rows} measured-energy rows`); table(el,report.workloads,['workload_type','observations','median_runtime_seconds','median_sampled_peak_rss_mb']);}else{const rows=report.summary||report.results||[]; table(el,rows,rows.length?Object.keys(rows[0]).filter(k=>typeof rows[0][k]!=='object'):[]);}}}catch(err){reportError(err);}};
