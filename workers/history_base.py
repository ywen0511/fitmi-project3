"""Frozen versus refreshed next-visit forecasts, matched A cases."""
from p3.study import *
from p3.control import checkpoint
job=json.loads(Path(sys.argv[1]).read_text());rec=Recovery(job);out=Path(os.environ['P3_EXPORT'])
qwen=job['twin']==8
start=time.monotonic()
torch.set_num_threads(16 if qwen else 2)
d=Data(False);repo='Qwen/Qwen3-8B' if qwen else 'amazon/chronos-2'
lock=Path('reports/bases.lock').read_text()
sha=next(r.split()[1] for r in lock.splitlines() if r.startswith(repo+' '))
base=Path(os.environ['P3_MODEL_CACHE'])/repo/sha
train=d.f[d.f.person.isin(d.train)&(d.f.episode>=0)]
bins=np.stack([g.rate.quantile(np.arange(.05,1,.1)).values for _,g in train.groupby('task')])
rows=[];queries={}
for axis,cuts in [('count',[0,5,10,20]),('weeks',[0,2,4,8])]:
 for cut in cuts:
  for person in d.cases:
   a=d.rows[person];p=prefix(a,axis,cut)
   if len(a)<=len(p):continue
   b=a[len(p):]
   for target in b[(b[:,2]==b[0,2])&(b[:,8]>=0)]:
    j=int(target[1])
    for mode in ('frozen','updated'):
     r=p[p[:,1]==j] if mode=='updated' else p[:0]
     if qwen:
      h=','.join(f'({day:.1f},{np.argmin(abs(bins[j]-rate))})' for day,rate in r[:,[3,5]]) or 'unknown'
      query=f'Task rate decile 0-9, higher is faster. History (day,decile) {h}. Predict 1 visits later. One digit:'
     else:
      s=np.full(64,np.nan,dtype=np.float32);s[0]=bins[j,4]
      for item in r:
       lag=int(p[-1,2]-item[2])
       if lag<63:s[-1-lag]=item[5]
      query=s.tobytes()
     k=queries.setdefault(query,len(queries))
     rows.append([axis,cut,int(person),j,mode,target[5],k])
print('Unique histories',len(queries),flush=True)
if qwen:
 from transformers import AutoTokenizer,AutoModelForCausalLM
 tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True,padding_side='left')
 model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,dtype=torch.bfloat16).eval()
 digits=[tokenizer.encode(str(i),add_special_tokens=False)[0] for i in range(10)]
else:
 from chronos import Chronos2Pipeline
 model=Chronos2Pipeline.from_pretrained(str(base),device_map='cpu',local_files_only=True)
last=rec.latest()
state=json.loads((last/'state.json').read_text()) if last else dict(preds=[],base=sha,signature=d.signature)
assert state['base']==sha and state['signature']==d.signature
for i in range(len(state['preds']),len(queries),48):
 b=list(queries)[i:i+48]
 with torch.inference_mode():
  if qwen:
   inputs=tokenizer(b,return_tensors='pt',padding=True)
   logits=model(**inputs,use_cache=False,logits_to_keep=1).logits[:,0,digits].float()
   assert torch.isfinite(logits).all()
   values=logits.argmax(1).tolist()
  else:
   x=torch.tensor(np.stack([np.frombuffer(q,np.float32) for q in b]))[:,None]
   values=[float(y.flatten()[0]) for y in model.predict_quantiles(x,prediction_length=1,quantile_levels=[.5])[0]]
 state['preds'].extend(values)
 rec.save(dict(n=len(state['preds'])),lambda f:(f/'state.json').write_text(json.dumps(state)))
 if rec.stopping():raise SystemExit(75)
for r in rows:
 val=state['preds'][r[-1]];r[-1]=bins[r[3],val] if qwen else val
f=pd.DataFrame(rows,columns='axis cut person task mode y pred'.split())
assert np.isfinite(f.pred).all()
f.to_csv(out/'history.csv',index=False)
finish(out,rec,dict(seconds=time.monotonic()-start,n=len(f),base=sha),repo)
