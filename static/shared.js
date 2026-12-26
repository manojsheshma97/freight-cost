// Helpers used by both pages.
const $=s=>document.querySelector(s),esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const usd=(n,d=0)=>'$'+Number(n).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}),num=n=>Number(n).toLocaleString('en-US');
const day=s=>new Date(s+'T00:00').toLocaleDateString('en-US',{month:'short',day:'numeric',year:'numeric'}),city=s=>s.toLowerCase().replace(/\b\w/g,c=>c.toUpperCase());
const cell=(l,v,sub)=>`<div class="cell"><span class="t">${l}${sub?`<span class="sub">${sub}</span>`:''}</span><span class="v">${v}</span></div>`;
const out=(url,text)=>`<a href="${esc(url)}" target="_blank" rel="noopener">${text}</a>`;
async function api(path,body){let r;try{r=await fetch('/api/'+path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})}catch{throw Error('Freight Cost is not running. Start it again with start.sh.')}
 const d=await r.json().catch(()=>({}));if(!r.ok)throw Error(Array.isArray(d.detail)?d.detail.map(x=>`Check ${x.loc.at(-1)}: ${x.msg}.`).join(' '):d.detail||'Something went wrong. Try again.');return d}

// Draws lines over time. lines: [{name,color,points:[[date,value]]}]; forecast: {date,value,low,high}
function lineChart(box,{lines,forecast,format,label,gapDays=400,dateText=day}){
 const time=d=>+new Date(d+'T00:00'),all=lines.flatMap(l=>l.points),draw=()=>{
  const W=Math.max(260,box.clientWidth),H=220,L=44,R=14,T=12,B=26;
  const days=[...new Set(all.map(p=>p[0]))].sort(),xs=[...days,...(forecast?[forecast.date]:[])].map(time),x0=Math.min(...xs),x1=Math.max(...xs);
  const ys=[...all.map(p=>p[1]),...(forecast?[forecast.low,forecast.high]:[])],rawTop=Math.max(...ys)*1.05,step=[.25,.5,1,2,5,10,20].find(s=>rawTop/s<=5)||50,top=Math.ceil(rawTop/step)*step;
  const X=t=>L+(W-L-R)*(t-x0)/(x1-x0||1),Y=v=>H-B-(H-T-B)*v/top;
  let s='';for(let v=0;v<=top+1e-9;v+=step)s+=`<line class="grid" x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L-8}" y="${Y(v)+4}" text-anchor="end">${format(v)}</text>`;
  s+=`<text x="${L}" y="${H-6}">${dateText(days[0])}</text><text x="${W-R}" y="${H-6}" text-anchor="end">${dateText(forecast?forecast.date:days.at(-1))}</text>`;
  for(const l of lines){let p='',last=null;for(const [d,v] of l.points){const t=time(d);p+=`${last!==null&&t-last<=gapDays*864e5?'L':'M'}${X(t).toFixed(1)} ${Y(v).toFixed(1)}`;last=t}
   s+=`<path d="${p}" fill="none" stroke="${l.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`}
  if(forecast){const x=X(time(forecast.date));s+=`<line x1="${x}" x2="${x}" y1="${Y(forecast.low)}" y2="${Y(forecast.high)}" stroke="var(--brand)" stroke-width="2" stroke-linecap="round"/><circle cx="${x}" cy="${Y(forecast.value)}" r="5" fill="var(--brand)" stroke="var(--card)" stroke-width="2"/>`}
  box.innerHTML=`<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="${esc(label)}">${s}<line class="hair" y1="${T}" y2="${H-B}" stroke="var(--mute)" hidden /></svg><div class="tip" hidden></div>`;
  const hair=box.querySelector('.hair'),tip=box.querySelector('.tip'),hide=()=>{tip.hidden=true;hair.style.display='none'};hide();
  box.onpointerleave=hide;box.onpointermove=e=>{const px=(e.clientX-box.getBoundingClientRect().left)*W/box.clientWidth,near=days.reduce((a,b)=>Math.abs(X(time(b))-px)<Math.abs(X(time(a))-px)?b:a);
   const f=forecast&&Math.abs(X(time(forecast.date))-px)<Math.abs(X(time(near))-px),d=f?forecast.date:near,x=X(time(d));
   tip.innerHTML=`${dateText(d)}<br>`+(f?`Estimate ${format(forecast.value)}`:lines.map(l=>{const p=l.points.find(p=>p[0]===d);return p?`${lines.length>1?esc(l.name)+' ':''}${format(p[1])}`:''}).filter(Boolean).join('<br>'));
   tip.hidden=false;hair.style.display='';hair.setAttribute('x1',x);hair.setAttribute('x2',x);tip.style.left=Math.max(0,Math.min(box.clientWidth-tip.offsetWidth,x*box.clientWidth/W-tip.offsetWidth/2))+'px'}};
 draw();let old=box.clientWidth;new ResizeObserver(()=>{if(box.clientWidth&&box.clientWidth!==old){old=box.clientWidth;draw()}}).observe(box)}
const legend=lines=>`<div class="legend">${lines.map(l=>`<span><i style="background:${l.color}"></i>${esc(l.name)}</span>`).join('')}</div>`;
