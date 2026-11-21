from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()/'es_run38/src'))
from points import *
from stages import bank,runnet,ordered
from metrics import resample
d=pd.read_pickle(OUT/'external_base.pkl');d=d[d.panel=='X8'].reset_index(drop=True)
assert (HERE/'external_lock.json').is_file()
epoch=json.loads((LO/'state15_choice.json').read_text())['epoch']
v={s:[] for s in [17,42,97]};keys=[]
for c in d.cell.unique():
 b=bank([c]);keys.append(b[0][KEY])
 for s in v:v[s].append(runnet('state15',s,epoch,b))
keys=pd.concat(keys,ignore_index=True);arr=np.stack([ordered(d,keys,np.concatenate(z)) for z in v.values()]);d=pd.concat([d,simple(d)],axis=1);d['P1']=state(d,arr)[0];d['e12']=borrow(d,coords=fitcharge(d)[1])[0]
g=d[d.event];rows=[]
for c,grp in g.groupby('cell'):
 rows.append({'cell':c,**{m:abs(grp[m]-grp.target_s).mean() for m in ['P1','e12','xgb_residual__full','e06','e07']}})
c=pd.DataFrame(rows).set_index('cell');b=resample(c.index,'X8');res=[]
for ref in c.columns[1:]:
 delta=(c.P1-c[ref]).to_numpy();lo,hi=np.quantile(delta[b].mean(1),[.025,.975]);res.append([ref,c.P1.mean(),c[ref].mean(),delta.mean(),lo,hi,(delta<0).sum()])
pd.DataFrame(res,columns=['reference','P1','base','delta','lo','hi','wins']).to_csv(OUT/'tables/independent_primary.csv',index=False)
