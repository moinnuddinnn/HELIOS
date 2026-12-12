export const finite = v => typeof v === 'number' && Number.isFinite(v);
export const rows = v => Array.isArray(v) ? v.filter(x => x && typeof x === 'object') : [];
export const entries = v => v && typeof v === 'object' && !Array.isArray(v) ? Object.entries(v) : [];
export const label = v => ({complexity_ridge:'Complexity Ridge',torch_mlp:'PyTorch MLP',dqn_v1:'DQN v1',dqn_v2:'DQN v2',fft:'FFT',train_mlp:'Neural network',train_svm:'SVM',train_random_forest:'Random Forest',xgboost:'XGBoost',online_greedy_edf:'Online greedy EDF',online_rolling_milp:'Rolling MILP',offline_milp:'Offline MILP',offline_greedy:'Offline greedy',alibaba_arrivals:'Alibaba arrivals'}[v] ?? String(v??'Unknown').replaceAll('_',' ').replace(/^./,c=>c.toUpperCase()));
export function rank(data,key,ascending=true){return rows(data).filter(r=>finite(r[key])).slice().sort((a,b)=>(ascending?1:-1)*(a[key]-b[key]));}
export function modelRows(report){return entries(report?.cross_validation).map(([name,metrics])=>({name,...metrics}));}
export function scenarios(report){return [...new Set(rows(report?.summary).map(r=>r.scenario).filter(Boolean))];}
export function scenarioRows(report,scenario){return rows(report?.summary).filter(r=>r.scenario===scenario);}
export function reduction(baseline,newValue){return finite(baseline)&&baseline>0&&finite(newValue)?100*(baseline-newValue)/baseline:null;}
export function median(values){const a=values.filter(finite).slice().sort((x,y)=>x-y);return a.length?(a[Math.floor((a.length-1)/2)]+a[Math.floor(a.length/2)])/2:null;}
function parseNumber(v){return v!==null&&v!==undefined&&String(v).trim()!==''&&Number.isFinite(Number(v))?Number(v):null;}
export function scalingRows(data){const groups=new Map();for(const r of rows(data)){if(!r.workload_type)continue;const g=groups.get(r.workload_type)??{two:[],four:[]};g.two.push(parseNumber(r.speedup_2));g.four.push(parseNumber(r.speedup_4));groups.set(r.workload_type,g);}return [...groups].map(([name,g])=>({name,two:median(g.two),four:median(g.four)}));}
export function trainingRows(report){return rows(report?.training_history).filter(r=>finite(r.episode)&&finite(r.reward)).slice().sort((a,b)=>a.episode-b.episode);}
export function paretoRows(report,scenario){const group=rows(report?.pareto_runs).find(r=>r.scenario===scenario);const nondominated=new Set(rows(group?.sampled_nondominated).map(r=>r.weights_name));return rows(group?.solutions).filter(r=>finite(r.mean_response_seconds)&&finite(r.emissions_grams)).map(r=>({...r,nondominated:nondominated.has(r.weights_name)}));}
export const pct=v=>finite(v)?v*100:null;
