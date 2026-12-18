const $ = id => document.getElementById(id);
const pct = n => (100*n).toFixed(2)+'%';
const label = s => s.replaceAll('_',' ').replace(/^./, c=>c.toUpperCase());
let overview, lastMessage, statusFilter='pending', tab='desk';
function el(tag, text, cls=''){
  const node=document.createElement(tag); node.textContent=text; node.className=cls; return node;
}
function fail(e){$('error').hidden=false; $('error').textContent=e.message}
async function api(path, data){
  $('error').hidden=true;
  const r=await fetch('/api/'+path, data?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}:{});
  const result=await r.json();
  if(!r.ok) throw Error(Array.isArray(result.detail)?result.detail[0].msg:result.detail||'Request failed');
  return result;
}
function metric(title,value,detail){
  const box=el('div','','metric');box.append(el('span',title),el('b',value),el('small',detail));return box;
}
function bar(name,ratio,display){
  const row=el('div',''),head=el('div','','barlabel'),track=el('div','','track'),fill=el('i','');
  head.append(el('span',label(name)),el('b',display)); fill.style.width=100*ratio+'%';
  track.append(fill);row.append(head,track);return row;
}
async function refresh(){
  overview=await api('overview');
  const {stats:s,audit:a}=overview;
  $('state').textContent='MiniLM online'; $('badge').textContent=s.counts.pending||0;
  $('evaluation').replaceChildren(
    metric('Auto-routing coverage',pct(a.coverage),a.routed.toLocaleString('en-US')+' tickets routed automatically'),
    metric('Accuracy on routed tickets',pct(a.routed_accuracy),a.routed_errors+' incorrect automatic decisions'),
    metric('Off-topic review rate',pct(a.oos_review_rate),'Separate CLINC test · '+a.oos_size+' queries'));
  $('metrics').replaceChildren(metric('Tickets observed',s.window,'Current monitoring window'),
    metric('Sent to review',s.window?pct(s.escalations/s.window):'—',s.escalations+' escalations'),
    metric('Routing p95',s.p95==null?'—':s.p95.toFixed(1)+' ms','Includes inference queue time'));
  $('drift').replaceChildren(el('div',s.drift==null?'Collecting data':s.flagged?'Distribution shift':'Within reference range','pill'+(s.flagged?' warn':'')),
    el('p',s.drift==null?(50-s.window)+' more tickets needed for the first check.':'Distance '+s.drift.toFixed(3)+' · Alert above '+s.limit.toFixed(3)));
  $('popular').replaceChildren(...s.top.map(([n,v])=>bar(n,v/s.window,v)));
  if(!s.window) $('popular').append(el('p','No tickets yet. Route a message to get started.'));
  if(tab==='queue') await loadQueue();
}
async function loadQueue(){
  const requested=statusFilter, rows=await api('tickets?status='+requested);
  if(requested!==statusFilter)return;
  $('list').replaceChildren();
  if(!rows.length) $('list').append(el('div','No '+label(statusFilter).toLowerCase()+' tickets.','card'));
  for(const row of rows){
    const card=el('article','','card item');
    card.append(el('small','#'+row.id+' · '+row.created+' UTC · '+label(row.reason)));
    if(row.message)card.append(el('p',row.message));
    card.append(el('h2',label(row.intent)+' · '+pct(row.confidence)));
    if(row.resolution)card.append(el('p','Reviewed → '+label(row.resolution)));
    if(requested==='pending'){
      const actions=el('div','','row'),select=el('select',''),btn=el('button','Resolve ticket','primary');
      select.setAttribute('aria-label','Final intent for ticket '+row.id);
      select.add(new Option('Select final intent…',''));
      for(const name of ['out_of_scope',...overview.names])select.add(new Option(label(name),name));
      btn.disabled=true;select.onchange=()=>btn.disabled=!select.value;
      btn.onclick=async()=>{
        btn.disabled=true;
        try{await api('tickets/'+row.id+'/resolve',{intent:select.value});await refresh()}
        catch(e){fail(e);btn.disabled=false}
      };
      actions.append(select,btn);card.append(actions);
    }
    $('list').append(card);
  }
  if(rows.length===100)$('list').append(el('p','Showing up to 100 tickets. Pending tickets appear oldest first.'));
}
const examples=['My card payment was declined','How long for money transfer to show?','Can you recommend a good pizza recipe?'];
function reset(){
  $('length').textContent=$('message').value.length+' / 500';
  $('result').hidden=true;$('empty').hidden=false;lastMessage=null;
}
$('message').oninput=reset;
document.querySelectorAll('#samples button').forEach((b,i)=>b.onclick=()=>{$('message').value=examples[i];reset()});
$('intake').onsubmit=async e=>{
  e.preventDefault();const message=$('message').value.trim();$('submit').disabled=true;
  try{
    const r=await api('tickets',{message});
    if(message===$('message').value.trim()){
      lastMessage=message;$('empty').hidden=true;$('result').hidden=false;
      $('ticket').textContent='#'+r.id+' · '+r.latency+' ms';
      $('outcome').className=r.status==='pending'?'warn':'';
      $('outcome').textContent=r.status==='pending'?'Needs human review':'Auto-routed';
      $('why').textContent={accepted:'Assigned to '+label(r.intent)+'.',uncertain:'Confidence is below the routing threshold.',
        out_of_scope:'Possible off-topic request. The closest banking labels are shown below.',
        too_long:'Message exceeds 64 tokens. Scores cover the beginning only.'}[r.reason];
      $('rank').replaceChildren(...r.alternatives.map(a=>bar(a.intent,a.score,pct(a.score))));
      $('terms').replaceChildren();$('explain').hidden=r.reason==='too_long';
    }
    await refresh();
  }catch(err){fail(err)}finally{$('submit').disabled=false}
};
$('explain').onclick=async()=>{
  const message=lastMessage;$('explain').disabled=true;
  try{
    const r=await api('explain',{message});
    if(message!==lastMessage)return;
    $('terms').replaceChildren(el('p','LIME · Approximate word effects on the top score. Positive values support it.'),
      ...r.terms.map(t=>el('span',t.word+' '+(t.weight>=0?'+':'')+t.weight.toFixed(3),t.weight<0?'neg':'')),
      el('p','Local fit R² '+(r.fidelity==null?'unavailable':r.fidelity.toFixed(2))+'. Low values mean weak explanations.'));
  }catch(e){fail(e)}finally{$('explain').disabled=false}
};
document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>{
  tab=b.dataset.tab;document.querySelectorAll('[data-tab]').forEach(n=>n.classList.toggle('active',n===b));
  document.querySelectorAll('main>section').forEach(n=>n.hidden=n.id!==tab);
  $('title').textContent={desk:'Route a ticket',queue:'Review queue',monitor:'Monitoring'}[tab];
  refresh().catch(fail);
});
document.querySelectorAll('[data-status]').forEach(b=>b.onclick=()=>{
  statusFilter=b.dataset.status;document.querySelectorAll('[data-status]').forEach(n=>n.classList.toggle('active',n===b));
  loadQueue().catch(fail);
});
document.querySelectorAll('.refresh').forEach(b=>b.onclick=()=>refresh().catch(fail));
reset();refresh().catch(e=>{$('state').textContent='Unavailable';fail(e)});
