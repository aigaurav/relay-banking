// All ticket data is held in this tab's memory, never sent to a backend.
const browserApi = (() => {
  const tickets = [];
  let config, session, audit;
  const assets = Promise.all(['config.json','audit.json'].map(async name=>{
    const r=await fetch(name);
    if(!r.ok)throw Error('Could not load '+name+'. Refresh to retry.');
    return r.json();
  })).then(([c,a])=>{config=c; audit=a});
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL('./',document.baseURI).href;
  function model(){
    if (!session) session=ort.InferenceSession.create('relay.onnx',{executionProviders:['wasm']})
      .catch(e=>{session=null;throw e});
    return session;
  }
  function tokenize(text){
    const vocab=config.vocab, ids=[101];
    const clean=text.toLowerCase().normalize('NFD').replace(/\p{Mn}/gu,'');
    for(const word of clean.match(/[\p{L}\p{N}]+|[^\s]/gu)||[]){
      const parts=[];
      let i=0;
      while(i<word.length){
        let end=word.length, id;
        while(end>i){
          const term=(i?'##':'')+word.slice(i,end);
          if(Object.hasOwn(vocab,term)){id=vocab[term];break}
          end--;
        }
        if(id===undefined||word.length>100){parts.splice(0,parts.length,100);break}
        parts.push(id);i=end;
      }
      ids.push(...parts);
    }
    return {long:ids.length>63,ids:[...ids.slice(0,63),102]};
  }
  async function score(text){
    const {long,ids}=tokenize(text), dims=[1,ids.length],m=await model();
    const output=await m.run({
      ids:new ort.Tensor('int64',BigInt64Array.from(ids, BigInt),dims),
      mask:new ort.Tensor('int64',new BigInt64Array(ids.length).fill(1n),dims)
    });
    const logits=Array.from(output.scores.data),max=Math.max(...logits);
    const exp=logits.map(x=>Math.exp((x-max)/config.policy.temperature));
    const sum=exp.reduce((a,b)=>a+b,0);
    return {probs:exp.map(x=>x/sum),similarity:max/30,long};
  }
  async function submit(message){
    if(!/\p{L}/u.test(message))throw Error('Enter a message containing words.');
    const start=performance.now();
    const {probs,similarity,long}=await score(message);
    const alternatives=probs.map((score,i)=>({intent:config.names[i],score})).sort((a,b)=>b.score-a.score).slice(0,3);
    const {intent,score:confidence}=alternatives[0];
    const reason=long?'too_long':similarity<config.policy.similarity_floor?'out_of_scope':
      confidence<config.policy.confidence_floor?'uncertain':'accepted';
    const status=reason==='accepted'?'routed':'pending';
    const ticket={id:tickets.length+1,created:new Date().toISOString().slice(0,19).replace('T',' '),
      intent,confidence,similarity,reason,status,alternatives,latency:Math.round(performance.now()-start),
      message:status==='pending'?message:null};
    tickets.push(ticket);return ticket;
  }
  async function explain(text){
    const words=[...new Set(text.toLowerCase().match(/[\p{L}\p{N}']+/gu)||[])].slice(0,24);
    const {probs}=await score(text), top=probs.indexOf(Math.max(...probs)), terms=[];
    for(const word of words){
      const masked=text.replace(/[\p{L}\p{N}']+/gu,s=>s.toLowerCase()===word?'':s);
      terms.push({word,weight:probs[top]-(await score(masked)).probs[top]});
    }
    return {terms:terms.sort((a,b)=>Math.abs(b.weight)-Math.abs(a.weight)).slice(0,8)};
  }
  function stats(){
    const rows=tickets.slice(-200), n=rows.length, counts={}, labels=new Map();
    for(const row of tickets)counts[row.status]=(counts[row.status]||0)+1;
    for(const row of rows)labels.set(row.intent,(labels.get(row.intent)||0)+1);
    const times=rows.map(r=>r.latency).sort((a,b)=>a-b);
    let drift=null,limit=null;
    if(n>=50){
      const ref=config.policy.reference,total=ref.reduce((a,b)=>a+b);
      const kl=(x,m)=>x?x*Math.log2(x/m):0;
      drift=Math.sqrt(ref.reduce((sum,count,i)=>{
        const p=count/total,q=(labels.get(config.names[i])||0)/n,m=(p+q)/2;
        return sum+(kl(p,m)+kl(q,m))/2;
      },0));
      limit=config.limits[n];
    }
    return {counts,window:n,drift,limit,flagged:drift>limit,p95:n?times[Math.ceil(n*.95)-1]:null,
      escalations:rows.filter(r=>r.reason!=='accepted').length,top:[...labels].sort((a,b)=>b[1]-a[1]).slice(0,5)};
  }
  return async (path,data)=>{
    await assets;
    if(path==='overview')return {names:config.names,stats:stats(),audit};
    if(path.startsWith('tickets?')){
      const status=path.split('=')[1],list=tickets.filter(r=>r.status===status);
      return (status==='pending'?list:list.reverse()).slice(0,100);
    }
    if(path.endsWith('/resolve')){
      const row=tickets.find(r=>r.id===Number(path.split('/')[1]));
      if(row?.status!=='pending')throw Error('Ticket already resolved.');
      Object.assign(row,{resolution:data.intent,status:'resolved',message:null});return row;
    }
    if(path==='explain')return explain(data.message);
    if(path==='tickets'){
      const btn=document.getElementById('submit');
      btn.textContent=session?'Classifying…':'Loading MiniLM…';
      try{return await submit(data.message)}
      finally{btn.innerHTML='Route ticket <span>→</span>'}
    }
    throw Error('Unknown action');
  };
})();
