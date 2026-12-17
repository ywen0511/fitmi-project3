"""Offline forecast-only frozen bases on the common score mask."""
from p3.study import *
job=json.loads(Path(sys.argv[1]).read_text());rec=Recovery(job);out=Path(os.environ['P3_EXPORT'])
name=job['model'];qwen=name=='Qwen3-8B'
torch.set_num_threads(16 if qwen else 3)
d=Data(False)
root=Path(os.environ['P3_MODEL_CACHE'])
repo='Qwen/Qwen3-8B' if qwen else 'amazon/chronos-2'
lock=Path('reports/bases.lock').read_text()
sha=next(r.split()[1] for r in lock.splitlines() if r.startswith(repo+' '))
base=root/repo/sha
for f in base.iterdir():
 if f.is_file():assert digest(f)+' '+f.name in lock
train=d.f[d.f.person.isin(d.train)&(d.f.episode>=0)]
bins=np.stack([g.rate.quantile(np.arange(.05,1,.1)).values for _,g in train.groupby('task')])
# Keep target and task identifiers for paired scoring only.
frame=pd.read_csv('runs/fit-0-v1/restored/jobs/0/predictions.csv')[['person','h','task','y','actual_dose','gap','seconds','day']]
start=time.monotonic()
if qwen:
 from transformers import AutoTokenizer,AutoModelForCausalLM
 tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True,padding_side='left')
 model=AutoModelForCausalLM.from_pretrained(base,local_files_only=True,dtype=torch.bfloat16).eval()
 digits=[tokenizer.encode(str(i),add_special_tokens=False)[0] for i in range(10)]
 assert [tokenizer.decode([i]) for i in digits]==list('0123456789')
else:
 from chronos import Chronos2Pipeline
 model=Chronos2Pipeline.from_pretrained(str(base),device_map='cpu',local_files_only=True)
last=rec.latest()
state=json.loads((last/'state.json').read_text()) if last else dict(next=0,preds=[],signature=d.signature,base=sha,failures=0)
assert state['signature']==d.signature and state['base']==sha
template='Task rate decile 0-9, higher is faster. History (day,decile) {history}. Predict {horizon} later. One digit:'
for begin in range(state['next'],len(frame),48):
 batch=frame.iloc[begin:begin+48]
 prompts=[];series=[];indices=[]
 for row in batch.itertuples():
  a=prefix(d.rows[row.person]);r=a[a[:,1]==row.task];b=bins[row.task]
  if qwen:
   h=','.join(f'({day:.1f},{np.argmin(abs(b-rate))})' for day,rate in r[:,[3,5]]) or 'unknown'
   prompts.append(template.format(history=h,horizon=f"{row.h} {'visits' if row.h<10 else 'days'}"))
  else:
   s=np.full(64,np.nan,dtype=np.float32)
   s[0]=b[4]
   for item in r:
    lag=int(a[-1,2]-item[2]) if row.h<10 else int(a[-1,3]-item[3])
    if lag<63:s[-1-lag]=item[5]
   series.append(s);indices.append(row.h-1)
 with torch.inference_mode():
  if qwen:
   inputs=tokenizer(prompts,return_tensors='pt',padding=True)
   logits=model(**inputs,use_cache=False,logits_to_keep=1).logits[:,0,digits].float()
   probs=logits.softmax(-1).numpy()
   choices=probs.argmax(1)
   assert all(tokenizer.decode([digits[i]]).isdigit() for i in choices)
   values=bins[batch.task.to_numpy()]
   mu=values[np.arange(len(values)),choices]
   sigma=np.sqrt((probs*(values-mu[:,None])**2).sum(1))
  else:
   quant,_=model.predict_quantiles(torch.tensor(np.array(series))[:,None,:],prediction_length=30,quantile_levels=[.05,.5,.95])
   vals=np.stack([q.numpy().reshape(-1,30,3)[0,h] for q,h in zip(quant,indices)])
   mu=vals[:,1];sigma=(vals[:,2]-vals[:,0])/3.2897
 assert np.isfinite(mu).all() and np.isfinite(sigma).all()
 state['preds'].extend(np.stack([mu,np.maximum(.001,sigma)],1).tolist());state['next']=begin+len(batch)
 if rec.due() or state['next']==len(frame) or begin%480==0:
  print(name,state['next'],len(frame),time.monotonic()-start,flush=True)
  rec.save(dict(rows=state['next']),lambda f:(f/'state.json').write_text(json.dumps(state)))
 if rec.stopping():raise SystemExit(75)
frame[['pred','sigma']]=state['preds']
frame.to_csv(out/'predictions.csv',index=False)
torch.save(dict(base=sha,bins=bins.tolist(),template=template if qwen else 'masked daily or visit series',name=name,signature=d.signature),out/'state.pt')
(out/'bases.txt').write_text(lock)
finish(out,rec,dict(**metrics(frame),seconds=time.monotonic()-start,failures=state['failures'],eligible=False,reason='Forecast-only interface has no action transition'),name)
