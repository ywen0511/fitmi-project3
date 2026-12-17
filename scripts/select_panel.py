from pathlib import Path
import pandas as pd,json
root=Path('runs/pilot-environments-v1/restored')
assert json.loads((root/'status.json').read_text())['state']=='complete'
rows=[]
for i,job in enumerate(json.loads((root/'jobs.json').read_text())):
 v=json.loads((root/f'jobs/{i}/metrics.json').read_text())
 rows.append(dict(model=job['model'],eligible=v['eligible'],day30=v['horizons']['30']['rmse'],seconds=v['seconds'],**dict(zip(['visit','day','sd','calibration','strata'],v['components']))))
a=pd.DataFrame(rows)
a['rank']=a[a.eligible].iloc[:,4:].rank().mean(1)
a=a.sort_values(['rank','day30','seconds'])
assert a.eligible.any()
print(a.to_string(index=False))
a.to_json('plans/selection.json',orient='records',indent=2)
