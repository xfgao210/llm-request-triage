const POLICIES = ['fcfs','dqn','burst','learned'];
const LABEL = {fcfs:'FCFS',dqn:'Admission DQN',burst:'Burst switching',learned:'Learned switching'};
const SHORT = {fcfs:'FCFS',dqn:'DQN',burst:'Burst',learned:'Learned'};
const COLOR = {fcfs:'#60738b',dqn:'#6790ce',burst:'#29a68a',learned:'#9473df'};
const state = {view:'overview',load:8,gain:false,seed:27,policy:'learned',time:0,playing:false,speed:12,limit:10};
let data, frame, lastFrame, toastTimer, liveFrame, livePhase='idle', liveReady=false;
const app = document.querySelector('#app');
const fmt = (v,d=2) => Number(v).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
const num = v => fmt(v,0);
const signed = v => `${v>=0?'+':''}${fmt(v)}`;
const esc = s => String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const tip = (title,lines) => `data-tip="${esc(JSON.stringify({title,lines}))}" tabindex="0"`;
const row = (s,p,l=state.load) => data.records.find(r=>r.seed===Number(s)&&r.policy===p&&r.multiplier===l);
const summary = p => data.summary.find(r=>r.policy===p&&r.multiplier===state.load);
const diagnostic = (s=state.seed,p=state.policy) => data.diagnostics.find(r=>r.seed===Number(s)&&r.policy===p);
const trace = () => data.traces[`${state.seed}-${state.policy}`];
const panelHead = (title,sub,extra='') => `<div class="panel-header"><div><h2 class="panel-title">${title}</h2><p class="panel-subtitle">${sub}</p></div>${extra}</div>`;
const iconDownload = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.3"><path d="M8 1v9m-3-3 3 3 3-3M2 10v4h12v-4"/></svg>';
const policyLegend = () => POLICIES.map(p=>`<span><i class="legend-dot" style="background:${COLOR[p]}"></i>${LABEL[p]}</span>`).join('');
const strip = (load=state.load) => `<div class="study-strip"><span><strong>10,435</strong> arrivals / replay</span><span><strong>${load===8?'112.5':'900'}</strong> s arrival window</span><span><strong>5 s</strong> completion SLO</span><span><strong>32</strong> max in flight</span><span class="badge">${load}× TRAFFIC</span></div>`;
const seedFilters = () => `<div class="filter-group"><span class="filter-label">SEED</span><div class="seed-buttons">${data.seeds.map(s=>`<button data-seed="${s}" class="${state.seed===s?'active':''}" aria-pressed="${state.seed===s}">${s}</button>`).join('')}</div></div>`;
const policyFilter = () => `<div class="filter-group"><label for="policy" class="filter-label">POLICY</label><select id="policy" class="select">${POLICIES.map(p=>`<option value="${p}" ${state.policy===p?'selected':''}>${LABEL[p]}</option>`).join('')}</select></div>`;

function hero(eyebrow,title,description,actions=''){
  return `<section class="hero"><div><div class="eyebrow"><span class="line"></span>${eyebrow}</div><h1>${title}</h1><p>${description}</p></div><div class="hero-actions">${actions}</div></section>`;
}

function spark(p){
  const vals=data.seeds.map(s=>row(s,p).attainment*100),max=Math.max(...vals,1);
  return `<svg class="metric-spark" viewBox="0 0 75 30" aria-hidden="true"><path d="${vals.map((v,i)=>`${i?'L':'M'}${i*14+2},${27-v/max*22}`).join(' ')}" fill="none" stroke="${COLOR[p]}" stroke-width="1.5"/>${vals.map((v,i)=>`<circle cx="${i*14+2}" cy="${27-v/max*22}" r="2" fill="${COLOR[p]}"/>`).join('')}</svg>`;
}

function metrics(){
  const f=summary('fcfs'),l=summary('learned'),gain=l.paired_gain_vs_fcfs_mean_pp,latency=(l.p95_latency_mean_s/f.p95_latency_mean_s-1)*100;
  return `<section class="metrics" aria-label="Study metrics">
    <article class="metric"><div class="label">FCFS attainment <span class="mini-icon">◷</span></div><div class="value">${fmt(f.attainment_mean_pct)}<small>%</small></div><div class="foot">Baseline · six-seed mean</div>${spark('fcfs')}</article>
    <article class="metric highlight"><div class="label">Learned switching <span class="mini-icon">⌁</span></div><div class="value">${fmt(l.attainment_mean_pct)}<small>%</small></div><div class="foot">± ${fmt(l.attainment_sample_std_pct)} pp sample SD</div>${spark('learned')}</article>
    <article class="metric"><div class="label">Paired gain vs FCFS <span class="mini-icon">↗</span></div><div class="value" style="color:${gain>=0?'var(--teal)':'#b26e55'}">${signed(gain)}<small>pp</small></div><div class="foot"><em class="${gain<0?'caution':''}">${state.load===8?'2 clear wins / 6':'No mean gain'}</em> ${state.load===8?'1 near tie':''}</div></article>
    <article class="metric"><div class="label">Learned mean P95 <span class="mini-icon">◴</span></div><div class="value">${fmt(l.p95_latency_mean_s)}<small>s</small></div><div class="foot"><em class="caution">${signed(latency).replace('.00','')}%</em> vs ${fmt(f.p95_latency_mean_s)} s FCFS</div></article>
  </section>`;
}

function attainmentChart(){
  const W=650,H=280,top=40,bottom=214,max=state.load===8?40:105;
  const y=v=>bottom-v/max*(bottom-top);
  let s=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="SLO attainment across all six seeds, with policy means">`;
  for(let v=0;v<=(state.load===8?40:100);v+=state.load===8?10:25)s+=`<line class="gridline" x1="42" x2="630" y1="${y(v)}" y2="${y(v)}"/><text class="axis" x="28" y="${y(v)+4}" text-anchor="end">${v}%</text>`;
  POLICIES.forEach((p,i)=>{
    const x=110+i*151,m=summary(p);
    s+=`<text x="${x}" y="20" text-anchor="middle" fill="${COLOR[p]}" font-size="16" font-weight="600">${fmt(m.attainment_mean_pct)}<tspan font-size="10">%</tspan></text>`;
    data.seeds.forEach((seed,j)=>{
      const r=row(seed,p),gain=100*(r.attainment-row(seed,'fcfs').attainment);
      s+=`<circle class="point" cx="${x+(j-2.5)*9}" cy="${y(r.attainment*100)}" r="4.9" fill="${COLOR[p]}" opacity=".77" stroke="white" stroke-width="1.5" ${tip(`Seed ${seed} · ${LABEL[p]}`,[`${fmt(r.attainment*100)}% SLO attainment`,`${signed(gain)} pp vs paired FCFS`,`P95 completion: ${fmt(r.p95_latency_s)} s`])}/>`;
    });
    s+=`<line x1="${x-23}" x2="${x+23}" y1="${y(m.attainment_mean_pct)}" y2="${y(m.attainment_mean_pct)}" stroke="#243a50" stroke-width="2"/><text x="${x}" y="241" text-anchor="middle" font-size="11" fill="#697b8e">${SHORT[p]}</text><text x="${x}" y="260" text-anchor="middle" font-size="9" fill="#9aa5b2">SD ${fmt(m.attainment_sample_std_pct)} pp</text>`;
  });
  return s+'</svg>';
}

function tradeoffChart(){
  const W=410,H=280,xMax=state.load===8?60:1,yMin=state.load===8?0:95,yMax=state.load===8?40:101;
  const x=v=>49+v/xMax*327,y=v=>222-(v-yMin)/(yMax-yMin)*177;
  let s=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Mean SLO attainment versus mean P95 latency"><text x="51" y="19" fill="#83a79a" font-size="9">↖ HIGHER ATTAINMENT, LOWER LATENCY</text>`;
  for(let i=0;i<=4;i++){const v=yMin+(yMax-yMin)*i/4;s+=`<line class="gridline" x1="48" x2="377" y1="${y(v)}" y2="${y(v)}"/><text class="axis" x="38" y="${y(v)+4}" text-anchor="end">${fmt(v,0)}%</text>`;}
  for(let i=0;i<=3;i++)s+=`<text class="axis" x="${x(xMax*i/3)}" y="244" text-anchor="middle">${fmt(xMax*i/3,state.load===8?0:1)}s</text>`;
  POLICIES.forEach(p=>{const r=summary(p),px=x(r.p95_latency_mean_s),py=y(r.attainment_mean_pct),dx=p==='learned'?12:p==='fcfs'?-12:0,dy=p==='fcfs'?-16:p==='learned'?-14:23,anchor=p==='fcfs'?'end':p==='learned'?'start':'middle';s+=`<circle class="point" cx="${px}" cy="${py}" r="8" fill="${COLOR[p]}" stroke="white" stroke-width="3" ${tip(LABEL[p],[`${fmt(r.attainment_mean_pct)}% mean attainment`,`${fmt(r.p95_latency_mean_s)} s mean per-seed P95`])}/><text x="${px+dx}" y="${py+dy}" text-anchor="${anchor}" fill="${COLOR[p]}" font-size="10">${SHORT[p]}</text>`;});
  return s+'<text x="215" y="273" text-anchor="middle" fill="#92a0b0" font-size="10">Mean per-seed P95 completion latency →</text></svg>';
}

function matrix(){
  return `<table class="matrix"><thead><tr><th>SEED</th>${POLICIES.map(p=>`<th>${SHORT[p]}</th>`).join('')}</tr></thead><tbody>${data.seeds.map(s=>{
    const best=Math.max(...POLICIES.map(p=>row(s,p).attainment));
    return `<tr><td>${String(s).padStart(2,'0')}</td>${POLICIES.map(p=>{const r=row(s,p),gain=100*(r.attainment-row(s,'fcfs').attainment),v=state.gain?gain:r.attainment*100,heat=state.gain?(v<0?`rgba(208,139,109,${Math.min(.27,.06+Math.abs(v)/50)})`:`rgba(33,155,120,${Math.min(.30,.035+v/55)})`):`rgba(33,155,120,${.025+Math.min(.28,v/(state.load===8?100:350))})`;return `<td><button class="${r.attainment===best?'winner':''}" data-inspect-seed="${s}" data-inspect-policy="${p}" style="--heat:${heat}" aria-label="Inspect seed ${s}, ${LABEL[p]} at 8x" ${tip(`Seed ${s} · ${LABEL[p]}`,[`${fmt(r.attainment*100)}% attainment`,`${signed(gain)} pp vs FCFS`,`Click to inspect its recorded 8× replay`])}>${state.gain?signed(v):fmt(v)}${state.gain?'':'%'}</button></td>`;}).join('')}</tr>`;
  }).join('')}</tbody></table>`;
}

function overview(){
  return hero('REAL BACKEND / FINAL STUDY','Six seeds. One pressure test.','Explore how admission policies behave under bursty LLM traffic. Every point is a completed experiment.',`<button class="button" data-export="overview">${iconDownload} Export CSV</button><button class="button primary" data-nav="replay">Open replay lab <span>↗</span></button>`)+strip()+metrics()+
  `<div class="overview-grid"><section class="panel">${panelHead('Averages don’t tell the whole story','SLO attainment · every seed, with a mean marker',`<div class="segmented" aria-label="Traffic multiplier"><button data-load="1" class="${state.load===1?'active':''}" aria-pressed="${state.load===1}">1× native</button><button data-load="8" class="${state.load===8?'active':''}" aria-pressed="${state.load===8}">8× pressure</button></div>`)}<div class="chart-wrap">${attainmentChart()}</div><div class="chart-legend"><span><i class="legend-dot" style="background:#8a9aaf"></i>One selected checkpoint / seed</span><span><i class="legend-line"></i>Six-seed mean</span></div><div class="chart-note">All arrivals count toward attainment, including policy drops. Sample SD is not a confidence interval.</div></section>
  <section class="panel">${panelHead('The latency trade-off','Higher attainment can come with a longer tail')}<div class="chart-wrap">${tradeoffChart()}</div><div class="chart-legend"><span><i class="legend-dot" style="background:#c7d1dc"></i>Mean across six seed evaluations</span></div><div class="chart-note">P95 values are averaged across seeds, not pooled. ${state.load===1?'The attainment axis is zoomed to 95–101%.':'Sequential replays include runtime variability.'}</div></section></div>
  <div class="overview-grid"><section class="panel">${panelHead('Explore the individual runs','Click a cell to open its recorded 8× replay',`<div class="segmented"><button data-matrix="absolute" class="${!state.gain?'active':''}">Attainment</button><button data-matrix="gain" class="${state.gain?'active':''}">vs FCFS</button></div>`)}${matrix()}<div class="chart-note">A small green dot marks the highest attainment within each seed. Gains are percentage points.</div></section>
  <section class="panel">${panelHead('What the evidence says','Signals worth investigating, without cherry-picking')}<div class="insights"><div class="insight"><span class="insight-index">01</span><div><h3>A small mean gain. No stable advantage.</h3><p>At 8×, learned switching gains 1.44 pp, but loses in three seeds and is nearly tied in one.</p></div></div><div class="insight"><span class="insight-index">02</span><div><h3>Some drops happen after the deadline.</h3><p>Seed 47: 427 of 521 learned-policy drops occur after the 5 s SLO has already expired.</p><button class="detail-link" data-inspect-seed="47" data-inspect-policy="learned" data-destination="audit">Inspect decision audit →</button></div></div><div class="insight"><span class="insight-index">03</span><div><h3>No switch doesn’t mean the same outcome.</h3><p>Seed 37 never enters DQN, yet differs from FCFS. Selector overhead and timing need isolation.</p></div></div></div></section></div>
  <div class="bottom-caption"><span class="caption-icon">ⓘ</span><div><strong>Scope matters.</strong> One previously inspected traffic cohort, synthetic token prompts, a frozen 0.5B model, and sequential wall-clock replays. These are exploratory admission results, not a production performance guarantee.</div></div>`;
}

function timelineSVG(){
  const t=trace(),samples=t.samples,W=760,H=292,L=54,R=20,top=46,bottom=238,end=samples.at(-1)[0],max=Math.ceil(Math.max(...samples.map(s=>s[1]))/250)*250||250;
  const x=v=>L+v/end*(W-L-R),y=v=>bottom-v/max*(bottom-top);
  let s=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Reconstructed waiting queue over time, with FCFS and DQN mode bands">`;
  const changes=[[0,0],...t.changes,[end,null]];
  for(let i=0;i<changes.length-1;i++){const [a,mode]=changes[i],b=changes[i+1][0],left=x(a),width=x(b)-left;s+=`<rect x="${left}" y="23" width="${width}" height="8" rx="1" fill="${mode?'#c9b5ec':'#b8dace'}"/>`;if(mode)s+=`<rect x="${left}" y="40" width="${width}" height="${bottom-40}" fill="#9473df" opacity=".045"/>`;}
  for(let i=0;i<=4;i++){const v=max*i/4;s+=`<line class="gridline" x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}"/><text class="axis" x="${L-12}" y="${y(v)+4}" text-anchor="end">${num(v)}</text>`;}
  const points=samples.map(r=>`${x(r[0])},${y(r[1])}`).join(' ');
  const visible=samples.filter(r=>r[0]<=state.time),current=visible.at(-1)||samples[0];
  s+=`<polyline points="${points}" fill="none" stroke="#d9e3e4" stroke-width="1.8"/>`;
  if(visible.length>1){const line=visible.map(r=>`${x(r[0])},${y(r[1])}`).join(' ');s+=`<polygon points="${x(visible[0][0])},${bottom} ${line} ${x(current[0])},${bottom}" fill="#148d7c" opacity=".10"/><polyline points="${line}" fill="none" stroke="#148d7c" stroke-width="2"/>`;}
  for(let i=0;i<=4;i++){const v=end*i/4;s+=`<text class="axis" x="${x(v)}" y="261" text-anchor="middle">${num(v)}s</text>`;}
  s+=`<line x1="${x(112.5)}" x2="${x(112.5)}" y1="40" y2="${bottom}" stroke="#d3b877" stroke-dasharray="4 4"/><text x="${Math.min(x(112.5)+5,W-95)}" y="281" font-size="9" fill="#b29b6f">Arrivals end · 112.5s</text>`;
  s+=`<line x1="${x(current[0])}" x2="${x(current[0])}" y1="38" y2="${bottom}" stroke="#168b77" stroke-dasharray="3 3"/><circle cx="${x(current[0])}" cy="${y(current[1])}" r="4.5" fill="#168b77" stroke="white" stroke-width="2"/>`;
  return s+'</svg>';
}

function snapshotHTML(){
  const t=trace(),s=t.samples[Math.min(Math.floor(state.time),t.samples.length-1)];
  return `<h3>Replay snapshot</h3><div class="time-code">${fmt(s[0],1)}<span style="font-size:13px;color:#9aabb7;margin-left:4px">s</span></div>${[['Mode',`<span class="mode-badge ${s[8]?'dqn':''}">${s[8]?'DQN':'FCFS'}</span>`],['Waiting',num(s[1])],['Arrived',num(s[2])],['Admitted',num(s[3])],['Completed',num(s[4])],['On-time completions',`<span class="accent">${num(s[5])}</span>`],['Dropped',num(s[6])],['DEFER decisions',num(s[7])]].map(([label,value])=>`<div class="snapshot-row"><span>${label}</span><strong>${value}</strong></div>`).join('')}`;
}

function switchTable(limit=state.limit){
  const all=data.switches.filter(r=>r.seed===state.seed&&r.policy===state.policy),shown=all.slice(0,limit);
  if(!all.length)return `<div class="empty"><strong>${state.policy==='learned'?'No recorded mode transitions.':'This policy does not switch modes.'}</strong>${state.policy==='learned'?'The selector stayed in FCFS throughout this run.':'Choose Burst or Learned switching to inspect transition windows.'}</div>`;
  return `<div class="audit-table-wrap"><table class="audit-table"><thead><tr><th>Time</th><th>Transition</th><th>Queue median</th><th>DEFER</th><th>Drops</th><th>On-time¹</th></tr></thead><tbody>${shown.map(r=>`<tr><td>${fmt(r.time_s,2)} s</td><td class="${r.direction==='fcfs_to_dqn'?'up':'down'}">${r.direction==='fcfs_to_dqn'?'FCFS → DQN':'DQN → FCFS'}</td><td>${r.before_queue_median==null?'—':num(r.before_queue_median)} <span class="muted">→</span> ${r.after_queue_median==null?'—':num(r.after_queue_median)}</td><td>${num(r.before_defers)} <span class="muted">→</span> ${num(r.after_defers)}</td><td>${num(r.before_drops)} <span class="muted">→</span> ${num(r.after_drops)}</td><td>${num(r.before_admitted_on_time)} <span class="muted">→</span> ${num(r.after_admitted_on_time)}${!r.before_window_complete||!r.after_window_complete?'*':''}</td></tr>`).join('')}</tbody></table></div><div class="audit-bottom"><span>${shown.length} of ${all.length} transitions</span>${shown.length<all.length?'<button class="button" data-more="true">Show more ↓</button>':'<span>All transitions shown</span>'}</div>`;
}

function replay(){
  const r=row(state.seed,state.policy,8),d=diagnostic(),end=trace().samples.at(-1)[0];
  return hero('REPLAY LAB / RECORDED INFERENCE','Look inside a replay.','Play a real experiment’s saved trace. Inspect queue buildup and policy decisions at your own pace.',`<button class="button" data-export="trace">${iconDownload} Export trace</button>`)+strip(8)+`<div class="filter-bar">${seedFilters()}${policyFilter()}<span class="pill gray">1 SECOND SAMPLES · 8× ONLY</span></div>
  <div class="replay-grid"><section class="panel">${panelHead('Waiting requests over time','Reconstructed client queue · not internal GPU occupancy',`<div class="replay-controls"><label class="sr-only" for="speed">Playback speed</label><select class="speed" id="speed">${[4,12,24].map(v=>`<option value="${v}" ${v===state.speed?'selected':''}>${v}× speed</option>`).join('')}</select><button class="button ghost" data-reset="true" aria-label="Reset replay">↺</button></div>`)}<div class="chart-wrap" id="timeline">${timelineSVG()}</div><div class="chart-legend"><span><i class="legend-dot" style="background:#b8dace"></i>FCFS mode</span><span><i class="legend-dot" style="background:#c9b5ec"></i>DQN mode</span><span><i class="legend-line" style="background:#148d7c"></i>Waiting queue</span></div><div class="transport"><button class="play" id="play" aria-label="${state.playing?'Pause':'Play'} replay">${state.playing?'Ⅱ':'▶'}</button><span class="time" id="clock">${fmt(state.time,1)}s</span><div class="scrub"><label class="sr-only" for="scrubber">Replay time in seconds</label><input type="range" min="0" max="${end}" step="0.1" value="${state.time}" id="scrubber"><div class="scrub-labels"><span>EPISODE START</span><span>INCLUDES COMPLETION DRAIN</span></div></div><span class="time">${num(end)}s</span></div></section><aside class="panel replay-side" id="snapshot">${snapshotHTML()}</aside></div>
  <div class="detail-grid"><article class="panel detail-card"><div class="detail-label">Final SLO attainment</div><div class="detail-value">${fmt(r.attainment*100)}<span style="font-size:14px;color:#98a5b2">%</span></div><p>${num(r.on_time)} / ${num(r.arrivals)} arrivals · includes drops</p></article><article class="panel detail-card"><div class="detail-label">P95 admission wait</div><div class="detail-value">${fmt(d.admission_wait_p95_s)}<span style="font-size:14px;color:#98a5b2"> s</span></div><p>Arrival to admission decision, before backend work</p></article><article class="panel detail-card"><div class="detail-label">Drops after the SLO expired</div><div class="detail-value">${num(d.drops_after_slo)}<span style="font-size:14px;color:#98a5b2"> / ${num(d.drops)}</span></div><p>Discarding later cannot recover that request’s SLO</p></article></div>
  <section class="panel">${panelHead('Around each switch','Two-second windows before → after each transition')}<div id="switch-table">${switchTable()}</div><div class="chart-note">¹ Eventual on-time outcomes of requests admitted in each window. * A startup/end window is incomplete. Windows can overlap; these are descriptive associations, not causal effects.</div></section>
  <div class="bottom-caption"><span class="caption-icon">ⓘ</span><div><strong>Historical playback, not a live workload.</strong> ${esc(data.meta.trace_note)} No inference endpoint is connected.</div></div>`;
}

function modeScatter(){
  const W=550,H=265,L=47,R=35,T=34,B=213,x=v=>L+v/100*(W-L-R),y=v=>B-(v+15)/40*(B-T);
  let s=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="DQN mode time versus paired attainment gain for learned switching">`;
  for(const v of [-10,0,10,20])s+=`<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="${v===0?'#b7c5cf':'#edf0f4'}" stroke-dasharray="${v===0?'':'3 4'}"/><text class="axis" x="35" y="${y(v)+4}" text-anchor="end">${v>0?'+':''}${v}pp</text>`;
  for(const v of [0,25,50,75,100])s+=`<text class="axis" x="${x(v)}" y="235" text-anchor="middle">${v}%</text>`;
  data.seeds.forEach(seed=>{const d=diagnostic(seed,'learned'),gain=100*(row(seed,'learned',8).attainment-row(seed,'fcfs',8).attainment),share=100*d.dqn_mode_fraction_admission_period;s+=`<circle class="point" cx="${x(share)}" cy="${y(gain)}" r="6" fill="${gain>.1?'#269a80':'#a892d0'}" stroke="white" stroke-width="2" ${tip(`Seed ${seed}`,[`${fmt(share)}% of admission period in DQN`,`${signed(gain)} pp versus FCFS`,`${num(d.switches)} mode transitions`])}/><text x="${x(share)+9}" y="${y(gain)-9}" fill="#697d91" font-size="10">${seed}</text>`;});
  return s+'<text x="280" y="262" fill="#95a2b0" font-size="10" text-anchor="middle">Admission-period time spent in DQN mode →</text></svg>';
}

function failureDecomposition(){
  const d=diagnostic(),r=row(state.seed,state.policy,8),total=r.arrivals;
  const components=[['On-time completions',r.on_time,'#339e82'],['Dropped',r.drops,'#e3bb76'],['Admitted after deadline',d.admitted_after_slo,'#b3a1ce'],['Other late / failed completions',total-r.on_time-r.drops-d.admitted_after_slo,'#dbe1e9']];
  return `<section class="panel evidence-card"><h3>Where the SLO was lost</h3><p>Seed ${state.seed} · ${LABEL[state.policy]} · ${num(total)} arrivals</p><div class="failure-bar">${components.map(([label,n,color])=>`<span style="width:${n/total*100}%;background:${color}" ${tip(label,[`${num(n)} requests`,`${fmt(n/total*100)}% of arrivals`])}></span>`).join('')}</div><div class="failure-legend">${components.map(([label,n,color])=>`<div><span><i class="legend-dot" style="background:${color}"></i>${label}</span><b>${num(n)}</b></div>`).join('')}</div><div class="warning-label">A measurement limit</div><p>DEFER includes capacity backoff. The original logs do not record action masks or selector CPU time, so forced waiting cannot be separated from discretionary waiting.</p></section>`;
}

function audit(){
  const d=diagnostic();
  return hero('DECISION AUDIT / OBSERVATIONAL EVIDENCE','Follow the cost of a decision.','Queue age, deferral and late rejection explain where to investigate next. They do not establish causality.',`<button class="button" data-export="diagnostics">${iconDownload} Export diagnostics</button>`)+`<div class="filter-bar">${seedFilters()}${policyFilter()}<button class="button ghost" data-nav="replay">Open this replay ↗</button></div><div class="audit-layout"><section class="panel">${panelHead('More DQN time ≠ a better outcome','Learned switching · six seeds · 8× traffic')}<div class="chart-wrap">${modeScatter()}</div><div class="chart-note">Seed 37 stays in FCFS but still underperforms its baseline replay. Selector overhead and runtime variation remain unresolved.</div></section>${failureDecomposition()}</div>
  <div class="detail-grid"><article class="panel detail-card"><div class="detail-label">Recorded DEFER decisions</div><div class="detail-value">${num(d.defer_decisions)}</div><p>${num(d.deferred_requests)} distinct requests · includes capacity backoff</p></article><article class="panel detail-card"><div class="detail-label">Requests reaching 20 deferrals</div><div class="detail-value">${num(d.requests_with_20_defers)}</div><p>20 × 0.25 s uses the full 5 s SLO before inference</p></article><article class="panel detail-card"><div class="detail-label">Median wait before DROP</div><div class="detail-value">${d.drop_wait_median_s==null?'—':fmt(d.drop_wait_median_s)+'<span style="font-size:14px;color:#98a5b2"> s</span>'}</div><p>${num(d.drops_after_slo)} drops occur after the deadline</p></article></div>
  <section class="panel">${panelHead('Transition evidence','Queue median, decisions and cohort outcomes · 2 s before → 2 s after')}<div id="switch-table">${switchTable()}</div><div class="chart-note">¹ On-time counts refer to requests admitted in each window, followed to completion. * Incomplete window. Decision-sampled queue medians are not time-weighted; adjacent windows can overlap.</div></section><div class="bottom-caption"><span class="caption-icon">ⓘ</span><div><strong>Association is not a switch effect.</strong> Before/after cohorts contain different requests. Backend capacity can cause client-side queues; this view does not isolate the original bottleneck.</div></div>`;
}

function stop(){state.playing=false;cancelAnimationFrame(frame);lastFrame=undefined;}
function render(){
  const live=state.view==='live', liveRoot=document.querySelector('#live-root');
  app.hidden=live;liveRoot.hidden=!live;
  if(live){
    if(!liveFrame){
      liveFrame=document.createElement('iframe');
      liveFrame.title='Live learned-switch controls';liveFrame.src='live.html?embed=1&v=20261207-learned-first';
      liveFrame.className='live-frame';liveRoot.append(liveFrame);
    }
  }else app.innerHTML=`<div>${state.view==='overview'?overview():state.view==='replay'?replay():audit()}</div>`;
  app.setAttribute('aria-busy','false');
  document.querySelector('#breadcrumb-view').textContent={overview:'Overview',replay:'Replay lab',audit:'Decision audit',live:'Live learned switch'}[state.view];
  document.title=`${document.querySelector('#breadcrumb-view').textContent} · LLM Triage`;
  document.querySelectorAll('[data-view]').forEach(a=>{a.classList.toggle('active',a.dataset.view===state.view);if(a.dataset.view===state.view)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');});
  document.querySelector('.side-study strong').textContent=live?'Interactive GPU demo':`Peak-heavy / ${state.view==='overview'?state.load:8}×`;
  document.querySelector('#context-label').textContent=live?'LIVE DEMO':'CURRENT STUDY';
  document.querySelector('#context-description').textContent=live?'Frozen selector + admission DQN. Real requests when launched.':'Frozen policies. Real inference. Saved traces.';
  document.querySelector('#context-status').textContent=live?'Connection status is shown in the demo':'All six seeds complete';
  document.querySelector('.breadcrumb').textContent=live?'Demo':'Research';
  document.querySelector('.saved-badge').textContent=live?'Live backend required':'Saved experiment';
  updateLiveStatus();
  document.querySelector('.hardware').hidden=live;
  hideTip();
}
function navigate(view){if(!['overview','replay','audit','live'].includes(view))view='overview';stop();state.view=view;state.limit=10;render();window.scrollTo({top:0,behavior:'instant'});}
function go(view){if(location.hash===`#${view}`)navigate(view);else location.hash=view;}
function updateLiveStatus(){
  if(state.view==='live')document.querySelector('.saved-badge').textContent=liveReady?'GPU backend connected':'Live backend required';
  document.querySelector('#live-nav-status').hidden=livePhase!=='running';
  document.querySelector('.page-footer>span').textContent=livePhase==='running'?'Live demo running · switching tabs does not stop requests':state.view==='live'?'Live controls · inference runs only when launched':'Offline analysis · no GPU jobs or cloud requests';
}
window.addEventListener('message',event=>{
  if(event.origin!==location.origin||event.source!==liveFrame?.contentWindow)return;
  if(event.data?.type==='triage:status'&&['idle','running','complete','cancelled','failed'].includes(event.data.phase)){
    livePhase=event.data.phase;liveReady=event.data.ready===true;updateLiveStatus();return;
  }
  if(event.data?.type!=='triage:height')return;
  const height=Number(event.data.height);
  if(Number.isFinite(height)&&height>0&&height<20000)liveFrame.style.height=`${Math.ceil(height)}px`;
});
function toast(message){const el=document.querySelector('#toast');el.textContent=message;el.classList.add('show');clearTimeout(toastTimer);toastTimer=setTimeout(()=>el.classList.remove('show'),2600);}
function refreshReplay(){
  if(state.view!=='replay')return;
  document.querySelector('#timeline').innerHTML=timelineSVG();
  document.querySelector('#snapshot').innerHTML=snapshotHTML();
  document.querySelector('#clock').textContent=`${fmt(state.time,1)}s`;
  document.querySelector('#scrubber').value=state.time;
  document.querySelector('#play').textContent=state.playing?'Ⅱ':'▶';
  document.querySelector('#play').setAttribute('aria-label',`${state.playing?'Pause':'Play'} replay`);
}
function tick(now){
  if(!state.playing)return;
  if(lastFrame!=null)state.time=Math.min(trace().samples.at(-1)[0],state.time+(now-lastFrame)/1000*state.speed);
  lastFrame=now;refreshReplay();
  if(state.time>=trace().samples.at(-1)[0]){stop();refreshReplay();toast('Replay complete · no new inference was run');return;}
  frame=requestAnimationFrame(tick);
}

function exportCSV(kind){
  let rows,filename;
  if(kind==='trace'){rows=trace().samples.map(values=>Object.fromEntries(data.meta.trace_columns.map((k,i)=>[k,values[i]])));filename=`seed-${state.seed}-${state.policy}-8x-trace.csv`;}
  else if(kind==='diagnostics'){rows=data.diagnostics;filename='six-seed-decision-diagnostics.csv';}
  else{rows=data.records.filter(r=>r.multiplier===state.load).map(({seed,policy,multiplier,arrivals,completed,on_time,attainment,drops,errors,p95_latency_s})=>({seed,policy,multiplier,arrivals,completed,on_time,attainment,drops,errors,p95_latency_s}));filename=`six-seed-results-${state.load}x.csv`;}
  const keys=Object.keys(rows[0]),quote=v=>`"${String(v??'').replaceAll('"','""')}"`,csv=[keys.join(','),...rows.map(r=>keys.map(k=>quote(r[k])).join(','))].join('\r\n');
  const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8;'})),a=document.createElement('a');a.href=url;a.download=filename;a.click();setTimeout(()=>URL.revokeObjectURL(url),500);toast('CSV exported from saved experiment data');
}

function hideTip(){document.querySelector('#tooltip').hidden=true;}
function showTip(el,x,y){
  const value=JSON.parse(el.dataset.tip),tooltip=document.querySelector('#tooltip');
  tooltip.innerHTML=`<strong>${esc(value.title)}</strong>${value.lines.map(l=>`<span>${esc(l)}</span>`).join('<br>')}`;
  tooltip.hidden=false;
  tooltip.style.left=`${Math.max(8,Math.min(innerWidth-tooltip.offsetWidth-10,x+14))}px`;
  tooltip.style.top=`${Math.max(8,Math.min(innerHeight-tooltip.offsetHeight-10,y+14))}px`;
}
document.addEventListener('pointerover',e=>{const el=e.target.closest('[data-tip]');if(el)showTip(el,e.clientX,e.clientY);else hideTip();});
document.addEventListener('pointermove',e=>{const el=e.target.closest('[data-tip]');if(el)showTip(el,e.clientX,e.clientY);});
document.addEventListener('focusin',e=>{const el=e.target.closest('[data-tip]');if(el){const r=el.getBoundingClientRect();showTip(el,r.x,r.y);}else hideTip();});
document.addEventListener('click',e=>{
  const b=e.target.closest('button,a');if(!b)return;
  if(b.dataset.view){e.preventDefault();go(b.dataset.view);return;}
  if(b.dataset.nav){go(b.dataset.nav);return;}
  if(b.dataset.load){state.load=Number(b.dataset.load);render();return;}
  if(b.dataset.matrix){state.gain=b.dataset.matrix==='gain';render();return;}
  if(b.dataset.seed){stop();state.seed=Number(b.dataset.seed);state.time=0;state.limit=10;render();return;}
  if(b.dataset.inspectSeed){stop();state.seed=Number(b.dataset.inspectSeed);state.policy=b.dataset.inspectPolicy;state.time=0;go(b.dataset.destination||'replay');return;}
  if(b.dataset.export){exportCSV(b.dataset.export);return;}
  if(b.dataset.more){state.limit+=10;document.querySelector('#switch-table').innerHTML=switchTable();return;}
  if(b.dataset.reset){stop();state.time=0;refreshReplay();return;}
  if(b.id==='play'){if(state.playing){stop();refreshReplay();}else{if(state.time>=trace().samples.at(-1)[0])state.time=0;state.playing=true;lastFrame=undefined;refreshReplay();frame=requestAnimationFrame(tick);}}
});
app.addEventListener('change',e=>{if(e.target.id==='policy'){stop();state.policy=e.target.value;state.time=0;state.limit=10;render();}if(e.target.id==='speed')state.speed=Number(e.target.value);});
app.addEventListener('input',e=>{if(e.target.id==='scrubber'){stop();state.time=Number(e.target.value);refreshReplay();}});
window.addEventListener('hashchange',()=>{if(data)navigate(location.hash.slice(1));});
window.addEventListener('blur',hideTip);
try{
  const response=await fetch('data.json');if(!response.ok)throw Error(`Data request returned ${response.status}`);
  data=await response.json();if(data.records.length!==48||Object.keys(data.traces).length!==24)throw Error('The final experiment dataset is incomplete.');
  navigate(location.hash.slice(1)||'overview');
}catch(error){app.hidden=true;const el=document.querySelector('#error');el.hidden=false;el.textContent=`Could not load the saved experiment: ${error.message}. Start the local server with node dashboard/server.mjs.`;console.error(error);}
