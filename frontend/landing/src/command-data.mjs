export const states = ['queued','running','completed','failed','expired','cancelled'];
export const names = {matrix_multiply:'Matrix multiplication',train_mlp:'Neural network training',train_random_forest:'Random Forest training'};
export const runtime = t => {const n=t?.report?.result?.runtime_seconds;return typeof n==='number'&&Number.isFinite(n)&&n>0?n:null;};
export const title = t => names[t?.spec?.kind] || t?.spec?.kind || 'Unknown workload';
export const recent = tasks => [...tasks].reverse();
export function filterTasks(tasks, state, search='') {
  const q=search.trim().toLowerCase();
  return recent(tasks).filter(t=>(state==='all'||(state==='attention'?['failed','expired','cancelled'].includes(t.state):t.state===state))&&(!q||[t.id,t.worker_id,title(t),t.spec?.kind,t.selection,t.state].some(v=>String(v??'').toLowerCase().includes(q))));
}
export function summarize(data) {
  const tasks=data?.tasks??[],workers=data?.workers??[];
  const count=s=>tasks.filter(t=>t.state===s).length;
  const busy=new Set(tasks.filter(t=>t.state==='running').map(t=>t.worker_id));
  const energy={measured:{count:0,joules:0},estimated:{count:0,joules:0},unavailable:{count:0,joules:0}};
  for(const t of tasks.filter(t=>t.state==='completed')){
    const r=t.report?.result??{},j=r.energy_joules;
    const valid=typeof j==='number'&&Number.isFinite(j)&&j>=0;
    const key=!valid?'unavailable':r.energy_method==='INTEL_RAPL_PACKAGE'?'measured':r.energy_method==='ESTIMATED_CONSTANT_POWER'?'estimated':'unavailable';
    energy[key].count++; if(key!=='unavailable')energy[key].joules+=j;
  }
  const series=tasks.filter(t=>t.state==='completed'&&runtime(t)!==null).slice(-20);
  return {online:workers.filter(w=>w.online).length,workers:workers.length,queued:count('queued'),running:count('running'),completed:count('completed'),attention:count('failed')+count('expired')+count('cancelled'),workerRows:workers.map(w=>({...w,activity:!w.online?'Offline':busy.has(w.worker_id)?'Busy':'Idle'})),energy,series};
}
export function selectionLabel(s){if(!s)return 'Not assigned';if(s.includes('fallback'))return 'Fair availability fallback';if(s==='v2_supported_single_candidate')return 'Supported single candidate';if(s.startsWith('v2_upper_'))return 'Prediction-aware · '+s.slice(9);return s.replaceAll('_',' ');}
