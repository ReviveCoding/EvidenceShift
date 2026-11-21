from points import *
from metrics import resample
def primary():
 base=pd.read_pickle(OUT/'external_base.pkl');mask=(base.panel=='X8').to_numpy();d=base[mask].reset_index(drop=True);v=keynet('external','state15',base)[:,mask];d=pd.concat([d,simple(d)],axis=1);d['P1']=state(d,v)[0];d['e12']=borrow(d,coords=fitcharge(d)[1])[0]
 g=d[d.event].copy()
 rows=[]
 for model in ['P1','xgb_residual__full','e12','e06','e07']:
  vals=(g[model]-g.target_s).abs().groupby(g.cell).mean()
  rows.append(vals.rename(model))
 c=pd.concat(rows,axis=1);ix=resample(c.index,'X8')
 rec=[]
 for m in c.columns[1:]:
  v=(c.P1-c[m]).to_numpy();l,u=np.quantile(v[ix].mean(1),[.025,.975]);rec.append([m,len(c),len(d),len(g),c.P1.mean(),c[m].mean(),v.mean(),l,u,int((v<0).sum())])
 pd.DataFrame(rec,columns=['ref','cells','eligible','obs','P1','reference','delta','lo','hi','wins']).to_csv(OUT/'tables/locked_primary_first.csv',index=False)
if __name__=='__main__':primary()
