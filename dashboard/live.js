const $ = id => document.getElementById(id);
const fmt = (n,d=0) => Number(n||0).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
let backend={ready:false},run={phase:'idle'},streamReady=false,starting=false,lastSequence=-1,notice='';
let history=[],transitions=[],runId=null,completedRuns=[],baseline=[];
const localPage=['localhost','127.0.0.1'].includes(location.hostname);
const embedded=new URLSearchParams(location.search).get('embed')==='1'&&window.parent!==window;
if(embedded){
  document.body.classList.add('embedded');
  const resize=new ResizeObserver(()=>parent.postMessage({type:'triage:height',height:document.querySelector('main').getBoundingClientRect().height},location.origin));
  resize.observe(document.querySelector('main'));
}else if(!localPage){location.replace('index.html?v=20261207-learned-first#live');}
let apiBase=localPage&&!embedded?location.origin:'',accessKey='',streamController=null,connectionVersion=0;
function api(path,options={}){
  if(!apiBase)throw Error('Connect a GPU backend first.');
  return fetch(apiBase+path,{...options,signal:options.signal?AbortSignal.any([options.signal,AbortSignal.timeout(6000)]):AbortSignal.timeout(6000),mode:'cors',credentials:'omit',cache:'no-store',
    headers:{...options.headers,...(accessKey?{Authorization:'Bearer '+accessKey}:{})}});
}
const active = () => starting || run.phase==='running'||Boolean(run.ab_active);

function chart(){
  const W=760,H=310,L=48,R=20,T=43,B=257;
  const end=Math.max($('pattern').value==='trace8'?114:32,(run.elapsed_s||0)+2,...baseline.map(s=>s.elapsed_s+2)),peak=Math.max(100,...history.map(s=>s.queued||0),...baseline.map(s=>s.queued||0));
  const max=Math.ceil(peak/100)*100,x=v=>L+v/end*(W-L-R),y=v=>B-v/max*(B-T);
  let svg=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Live queue size and actual selected modes">`;
  if((run.pattern||$('pattern').value)==='pulse')svg+=`<rect x="${x(10)}" y="${T}" width="${x(20)-x(10)}" height="${B-T}" fill="#f4d5a5" opacity=".17"/><text x="${x(15)}" y="${T+17}" text-anchor="middle" font-size="10" fill="#b39b70">PLANNED BURST</text>`;
  for(let i=0;i<=4;i++){const v=max*i/4;svg+=`<line class="gridline" x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}"/><text class="axis" x="${L-10}" y="${y(v)+4}" text-anchor="end">${fmt(v)}</text>`;}
  for(let i=0;i<=4;i++){const v=end*i/4;svg+=`<text class="axis" x="${x(v)}" y="282" text-anchor="middle">${fmt(v)}s</text>`;}
  let mode=0,since=0;
  for(const t of [...transitions,{time:run.elapsed_s||0,to:null}]){
    svg+=`<rect x="${x(since)}" y="21" width="${Math.max(0,x(t.time)-x(since))}" height="14" rx="2" fill="${mode?'#bba2e1':'#9fd3bf'}"/>`;
    mode=t.to;since=t.time;
  }
  if(baseline.length){const points=baseline.map(s=>`${x(s.elapsed_s)},${y(s.queued)}`).join(' ');svg+=`<polyline points="${points}" fill="none" stroke="${baseline[0]?.policy==='learned'?'#9473df':'#148d7c'}" stroke-width="2" stroke-dasharray="5 4"/>`;}
  if(history.length){
    const points=history.map(s=>`${x(s.elapsed_s)},${y(s.queued)}`).join(' '),last=history.at(-1);
    svg+=`<polygon points="${L},${B} ${points} ${x(last.elapsed_s)},${B}" fill="#148d7c" opacity=".09"/><polyline points="${points}" fill="none" stroke="${run.policy==='learned'?'#9473df':'#148d7c'}" stroke-width="2"/><circle cx="${x(last.elapsed_s)}" cy="${y(last.queued)}" r="4.5" fill="#148d7c" stroke="white" stroke-width="2"/>`;
  }else svg+=`<text x="390" y="150" text-anchor="middle" font-size="12" fill="#a2afbd">Launch requests to see new measurements</text>`;
  svg+='<text class="axis" x="390" y="305" text-anchor="middle">Elapsed wall-clock time →</text></svg>';
  $('live-chart').innerHTML=svg;
}

function render(){
  if(embedded)parent.postMessage({type:'triage:status',phase:run.phase,ready:Boolean(backend.ready)},location.origin);
  $('start').disabled=!backend.ready||!streamReady||active();
  const short=$('pattern').value==='trace20',trace=short||$('pattern').value==='trace8',fixedCount=short?2057:10435;
  for(const value of [10435,2057])$('count').querySelector(`[value="${value}"]`).hidden=!trace||value!==fixedCount;
  if(trace){if(!['10435','2057'].includes($('count').value))$('count').dataset.normal=$('count').value;$('count').value=String(fixedCount);}
  else if(['10435','2057'].includes($('count').value))$('count').value=$('count').dataset.normal||'1000';
  $('horizon-note').textContent=short?'20 s arrival window':trace?'112.5 s arrival window':'30 s arrival window';
  $('ab-status').textContent=run.ab_active?`A/B leg ${run.ab_stage}/2 · ${run.policy==='fcfs'?'FCFS baseline':'Learned switch'}${run.phase==='complete'?' · draining complete; next leg starts after a 5 s pause.':''}`:$('policy').value==='ab'?`A/B runs learned switch first, then FCFS on identical traffic. ${short?'Quick excerpt: about one minute, including queue drain.':'Full trace: about 4.5 minutes.'}`:'Single-policy run. Use A/B to compare a matched pair automatically.';
  $('start').textContent=starting?'Connecting…':$('policy').value==='ab'?'Start live A/B ↗':`Launch ${fmt(trace?fixedCount:$('count').value)} requests ↗`;
  $('stop').disabled=!active()||starting;
  for(const id of ['seed','count','pattern','policy'])$(id).disabled=active();
  $('count').disabled=active()||trace;
  $('connect').disabled=active();
  $('apply-connection').disabled=active();
  $('endpoint').disabled=active();$('access-key').disabled=active();
  $('connection').className=`live-connection ${backend.ready?'ready':''}`;
  $('connection').textContent=backend.ready?`Connected · ${backend.model} · ${backend.stack || "OpenAI-compatible API"}${backend.gpu ? " · " + backend.gpu : ""}`:backend.message||'Backend is not connected.';
  $('side-status').textContent=backend.ready?'Backend connected':'Backend not connected';
  const launched=Boolean(run.id);
  $('current-mode').textContent=launched?(run.mode?'DQN':'FCFS'):'STANDBY';
  $('mode-card').classList.toggle('dqn',Boolean(run.mode));
  $('mode-note').textContent=run.policy==='fcfs'?'FCFS baseline: requests wait for the next available slot.':run.policy==='burst'?'Rule-based switching: burst ratio with hysteresis and a 2 s hold.':launched?(run.mode?'The learned selector has chosen the frozen admission DQN.':'The learned selector is holding FCFS. Switching is never forced.'):'Connect a backend, then launch requests.';
  $('switch-count').textContent=`${fmt(run.switches)} switches`;
  $('elapsed').textContent=`${fmt(run.elapsed_s,1)} s`;
  $('queued').textContent=fmt(run.queued);
  $('inflight').innerHTML=`${fmt(run.inflight)}<small>/ 32</small>`;
  const attainment=run.phase==='complete'?run.final_attainment:(run.arrived?run.on_time/run.arrived:null);
  $('attainment').innerHTML=attainment==null?'—':`${fmt(attainment*100,1)}<small>%</small>`;
  $('attainment-note').textContent=run.phase==='complete'?'Final attainment · all arrivals':'Pending requests are not yet on time';
  const phase=run.phase==='running'?(run.elapsed_s<10?'WARMUP':run.elapsed_s<20?'BURST':run.elapsed_s<30?'RECOVERY':'DRAINING'):run.phase.toUpperCase();
  $('phase').textContent=trace&&run.phase==='running'?'PEAK-HEAVY TRACE':$('pattern').value==='steady'&&run.phase==='running'&&run.elapsed_s<30?'STEADY TRAFFIC':phase;
  $('counters').innerHTML=[['Arrived',`${fmt(run.arrived)} / ${fmt(run.total)}`],['Admitted',fmt(run.admitted)],['Completed',fmt(run.completed)],['On time',fmt(run.on_time)],['Dropped',fmt(run.dropped)],['DEFER decisions',fmt(run.defer_decisions)],['Errors',fmt(run.errors)],['Recent arrivals',`${fmt(run.recent_rps,1)} req/s`],['Reference rate',`${fmt(run.reference_rps,1)} req/s`]].map(([k,v])=>`<div class="snapshot-row"><span>${k}</span><strong>${v}</strong></div>`).join('');
  $('action').textContent=run.last_action==null?'—':['ADMIT','DEFER','DROP'][run.last_action];
  $('action-info').textContent=run.last_action==null?'No admission decision yet.':`${run.admit_feasible?'ADMIT was feasible.':'ADMIT was masked by the concurrency limit.'} Last selector/action call: ${fmt(run.last_decision_ms,3)} ms.`;
  if(transitions.length){
    $('transitions').className='';
    $('transitions').innerHTML=[...transitions].reverse().slice(0,50).map(t=>`<div class="transition"><span class="${t.to?'to-dqn':'to-fcfs'}">${t.to?'FCFS → DQN':'DQN → FCFS'}</span><span>${fmt(t.time,2)} s <small>· queue ${fmt(t.queue)}</small></span></div>`).join('');
  }else{
    $('transitions').className='empty';
    $('transitions').textContent=launched?'No mode changes observed. The selector may stay in FCFS.':'No transitions yet.';
  }
  if(notice)$('run-message').textContent=notice;
  else if(run.message)$('run-message').textContent=run.message;
  else if(active())$('run-message').textContent='New requests are being processed. Telemetry is observational; policy weights are frozen.';
  else $('run-message').textContent='Connect a backend and launch a new run when ready.';
  $('run-message').classList.toggle('failed',run.phase==='failed'||Boolean(notice));
  renderComparison();
  chart();
}

function renderComparison(){
 const matches=completedRuns.filter(r=>r.seed===Number($('seed').value)&&r.pattern===$('pattern').value&&(['trace8','trace20'].includes(r.pattern)||r.requests===Number($('count').value)));
 const rows=run.ab_id?matches.filter(r=>r.ab_id===run.ab_id):matches;
 if(!rows.length){$('comparison').className='empty';$('comparison').textContent='No completed runs for these settings yet.';return;}
 $('comparison').className='comparison-results';
 const names={fcfs:'FCFS',learned:'Learned switch',burst:'Dynamic switch (rule)'};
 $('comparison').innerHTML=rows.map(r=>`<div class="comparison-row"><strong>${names[r.policy]}</strong><div class="comparison-bar"><i style="width:${Math.max(0,Math.min(100,r.attainment*100))}%;background:${r.policy==='fcfs'?'#148d7c':'#9473df'}"></i></div><b>${fmt(r.attainment*100,1)}%</b><span>${fmt(r.on_time)} on time · ${fmt(r.dropped)} dropped · ${fmt(r.errors)} errors · ${fmt(r.switches)} switches</span></div>`).join('');
 const latest=p=>[...rows].reverse().find(r=>r.policy===p),base=latest('fcfs'),learned=latest('learned');
 if(base&&learned){const delta=100*(learned.attainment-base.attainment);$('comparison').innerHTML+=`<p class="comparison-delta">Latest learned switch vs. FCFS: <strong>${delta>=0?'+':''}${fmt(delta,1)} percentage points</strong>. Fresh runs; results may vary.</p>`;}
}

function accept(next){
  if(next.comparison)completedRuns=next.comparison;
  const fresh=Boolean(next.id&&next.id!==runId);
  const previousSwitches=fresh?0:(run.switches||0);
  if(fresh&&run.ab_id&&next.ab_id===run.ab_id&&run.ab_stage===1&&next.ab_stage===2)baseline=[...history];
  else if(fresh&&next.ab_id!==run.ab_id)baseline=[];
  if((!next.id&&runId)||fresh){runId=next.id;history=[];transitions=[];}
  if(fresh){$('seed').value=String(next.seed);$('pattern').value=next.pattern;$('policy').value=next.ab_id?'ab':next.policy||'learned';if(!['trace8','trace20'].includes(next.pattern))$('count').value=String(next.requests);}
  if(next.id&&next.phase==='running'){
    if((next.switches||0)>previousSwitches)transitions.push({time:next.mode_since_s,to:next.mode,queue:next.queued});
    if(history.length&&next.elapsed_s===history.at(-1).elapsed_s)history[history.length-1]=next;
    else history.push(next);
  }
  run=next;render();
}

async function health(){
  const version=connectionVersion;
  $('connection').textContent='Checking the model server…';
  try{
    const response=await api('/api/health');if(!response.ok)throw Error(`HTTP ${response.status}: ${await response.text()}`);
    const result=await response.json();if(version!==connectionVersion)return;backend=result.backend;completedRuns=result.completed_runs||[];
    if(!active()&&!run.id)accept(result.run);else render();
  }catch(error){if(version!==connectionVersion)return;backend={ready:false,message:apiBase?`Cannot connect: ${error.message}`:'Connect a GPU backend below to launch real requests.'};render();}
}

async function connectStream(version){
  lastSequence=-1;
  while(version===connectionVersion&&apiBase){
    streamController=new AbortController();
    try{
      const response=await api('/api/snapshots?since='+lastSequence,{signal:streamController.signal});
      if(!response.ok)throw Error(`HTTP ${response.status}`);
      const result=await response.json();if(version!==connectionVersion)return;
      if(result.events.length&&result.events.at(-1).seq<lastSequence){lastSequence=-1;run={phase:'idle'};runId=null;history=[];transitions=[];baseline=[];}
      streamReady=true;$('stream-status').textContent='TELEMETRY CONNECTED';$('stream-status').className='pill green';
      for(const message of result.events){
        if(message.seq<lastSequence)continue;
        lastSequence=message.seq;backend=message.backend;accept(message.run);
      }
      render();
    }catch(error){
      if(version!==connectionVersion)return;
      streamReady=false;$('stream-status').textContent='TELEMETRY DISCONNECTED';$('stream-status').className='pill amber';render();
    }
    await new Promise(resolve=>setTimeout(resolve,streamReady?250:2000));
  }
}

$('apply-connection').addEventListener('click',()=>{
  try{
    const url=new URL($('endpoint').value.trim()||location.origin);
    if((url.protocol!=='https:'&&!(localPage&&url.protocol==='http:'&&['127.0.0.1','localhost'].includes(url.hostname)))||url.username||url.password||url.search||url.hash||url.pathname!=='/')throw Error('Use an HTTPS controller origin without a path, credentials, or query.');
    connectionVersion++;streamController?.abort();streamReady=false;
    notice='';backend={ready:false,message:'Checking the configured backend…'};
    apiBase=url.origin;accessKey=$('access-key').value.trim();
    run={phase:'idle'};runId=null;history=[];transitions=[];baseline=[];
    health();connectStream(connectionVersion);
  }catch(error){$('connection').textContent=error.message;}
});

$('connect').addEventListener('click',health);
for(const id of ['count','pattern','seed','policy'])$(id).addEventListener('change',render);
$('start').addEventListener('click',async()=>{
  notice='';starting=true;render();
  try{
    const response=await api('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({seed:Number($('seed').value),requests:Number($('count').value),pattern:$('pattern').value,policy:$('policy').value})});
    if(!response.ok)throw Error(await response.text());
    const next=await response.json();if(run.id!==next.id)accept(next);
  }catch(error){notice=error.message;}
  finally{starting=false;render();}
});
$('stop').addEventListener('click',async()=>{
  $('stop').disabled=true;
  try{const response=await api('/api/stop',{method:'POST'});if(!response.ok)throw Error(await response.text());accept(await response.json());}
  catch(error){notice=error.message;render();}
});
window.addEventListener('pagehide',()=>{connectionVersion++;streamController?.abort();});
if(apiBase){$('endpoint').value=apiBase;connectStream(connectionVersion);}
else{$('remote-settings').open=true;$('stream-status').textContent='CONNECT A BACKEND';}
render();health();
