"""Apply the archived 900 s service rules and original first-load risk model."""
from basefit import *
from sklearn.ensemble import HistGradientBoostingClassifier
R=OUT/'tables';arch=BASE/'es_improve/results'
def lower(u):return np.minimum(u.aug_last__L_uncal,u.aug_last__U_uncal)
def upper(u):return np.maximum(u.aug_last__L_uncal,u.aug_last__U_uncal)
def regime(d):return (2*d.variable.astype(int)+(d.i300>=2.5).astype(int)).to_numpy()
def shifts(z):
 from battery_model import quant,equalw
 ev=z[z.event];return np.array([quant(lower(z)-z.target_s,equalw(z),.95),quant(ev.target_s-upper(ev),equalw(ev),.95)])
def fit():
 d=pd.read_csv(arch/'battery/predictions.csv.gz');cs=d[d.cell.isin(C)].reset_index(drop=True);base=shifts(cs);rows={}
 for k in range(4):
  g=cs[regime(cs)==k].reset_index(drop=True);m=g.cell.nunique();prop=m/(m+2);rows[k]=((1-prop)*base+prop*shifts(g)).tolist() if g.event.sum()>=15 else base.tolist()
 ss=json.loads((arch/'battery/service_lock.json').read_text())
 (LOCK/'legacy_service.json').write_text(json.dumps({'shifts':rows,'rules':ss},indent=2))
 o=pd.read_csv(arch/'onset/at_start.csv.gz');train=json.loads((BASE/'es_improve/config/onset_followup.json').read_text())['train'];ev=o[o.cell.isin(train)&(o.event|(o.target_s>=900))];weights=1/ev.groupby('cell').id.transform('size')
 cols=['v','i','temp','missing','capacity','aging','variable'];model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=1,random_state=349,early_stopping=False).fit(ev[cols],ev.event&(ev.target_s<900),sample_weight=weights/weights.mean());joblib.dump(model,LOCK/'historical_onset.joblib')
def run(tag):
 d=pd.read_pickle(OUT/(tag+'_base.pkl'));wh=joblib.load(ST/'inputs/es_aug_last.joblib');x,ph,pr,full=oldrich(d,wh);t=wh['trees'];route=np.where(d.variable.astype(bool),np.clip(t['progress'].predict(np.c_[x,full]),0,20000),np.clip(ph[:,0]+t['residual'].predict(np.c_[x,ph]),0,20000))
 cfg=json.loads((LOCK/'legacy_service.json').read_text());adj=np.array([cfg['shifts'][str(k)] for k in regime(d)]);lo=np.clip(np.minimum(d.oldLo,d.oldHi)-adj[:,0],0,20000);hi=np.clip(np.maximum(d.oldLo,d.oldHi)+adj[:,1],0,20000);lo=np.minimum(lo,hi).to_numpy(copy=True)
 if tag=='nasa':
  original=pd.read_csv(arch/'battery/predictions.csv.gz',usecols=KEY+['aug_last__route','aug_last__L_load_censor']).set_index(KEY).reindex(pd.MultiIndex.from_frame(d[KEY]));sel=original.aug_last__route.notna().to_numpy();route[sel]=original.aug_last__route.to_numpy()[sel];lo[sel]=original.aug_last__L_load_censor.to_numpy()[sel]
 from metrics import riskbounds
 rec=[]
 for k,(_,wt,off) in cfg['rules'].items():
  acc=(1-wt)*route+wt*lo>=900+off
  for (p,c),z in d.groupby(['panel','cell']):rec.append([p,c,k,*riskbounds(z,acc[z.index])])
 pd.DataFrame(rec,columns=['panel','cell','rule','assigned','accepted','fail_lo','fail_hi','complete_lo','complete_hi','unknown_accepted']).to_csv(R/(tag+'_historical_service.csv'),index=False)
 o=pd.read_csv(OUT/(tag+'_onset_rows.csv.gz'));o['missing']=o.temp.isna();o['capacity']=o.previous_cap;cols=['v','i','temp','missing','capacity','aging','variable'];mdl=joblib.load(LOCK/'historical_onset.joblib');prob=mdl.predict_proba(o[cols])[:,1];known=o.event|(o.target_s>=900);y=o.target_s<900;a=(o.v>3.2)&(prob<=.54)
 info=[]
 for (p,c),z in o.groupby(['panel','cell']):
  j=z.index[known[z.index]];ix=z.index;info.append([p,c,len(z),len(j),float(np.mean((prob[j]-y[j])**2)) if len(j) else np.nan,int(a[ix].sum()),int((a[ix]&y[ix]&known[ix]).sum()),int((a[ix]&y[ix]).sum())])
 pd.DataFrame(info,columns=['panel','cell','starts','known','brier','accepted','failure_lo','failure_hi']).to_csv(R/(tag+'_historical_onset.csv'),index=False)
if __name__=='__main__':
 for tag in sys.argv[1:]:fit() if tag=='fit' else run(tag)
