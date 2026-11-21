import sys,time,json,joblib
from data import *
sys.path.insert(0,str(BASE/'es_standard/src'));sys.path.insert(0,str(BASE/'es_standard/work/deps'))
import matched_features as mf,shared
import torch
from sklearn.ensemble import HistGradientBoostingRegressor as HGB,RandomForestRegressor
from xgboost import XGBRegressor
torch.set_num_threads(1)
OUT=HERE/'out';LOCK=HERE/'locks';ST=BASE/'es_standard';ORIG=ST/'results'; configs=json.loads((ST/'config/study.json').read_text())
def mat(d,med):
 x=d[FEAT].copy();x['temp']=x.temp.fillna(med);return x.to_numpy(float)
def mdl(q=.5,n=100):
 return HGB(loss='quantile',quantile=q,max_iter=n,max_leaf_nodes=15,min_samples_leaf=18,learning_rate=.1,l2_regularization=1,early_stopping=False,random_state=17)
def trainheads(d):
 m=d.event&(d.Q>0)&(d.Ibar>0);z=d[m];med=float(d.loc[d.event&~d.missing_temp,'temp'].median());x=mat(z,med)
 Y=[np.log(z.target_s),np.log(z.target_s),np.log(z.Q),np.log(z.Ibar),np.log(z.terminal)]
 return med,[mdl(n=200 if k==1 else 100).fit(x,target) for k,target in enumerate(Y)]
def heads(d,h):
 med,ms=h;x=mat(d,med);a,b,q,i,edge=[np.exp(m.predict(x)) for m in ms]
 past=(d.previous_cap-d.ah).clip(lower=0).to_numpy();load=np.maximum(.25,d.i300.to_numpy())
 return pd.DataFrame(dict(e01=a,e02=b,e03=3600*q/load,e04=3600*past/i,e05=3600*q/i,e05_endpoint=3600*np.maximum(0,edge-d.ah)/i,qhat=q,ihat=i,coulomb=np.clip(3600*past/load,0,14400)))
def oldrich(d,wt,trainrows=False):
 x=mat(d,wt['temp_median']); ph=mf.physics(d,x,wt);seq=shared.sequence(d,x[:,1:]);progress=mf.infer(seq,wt['lstm']);full=progress.copy()
 if trainrows:
    from sklearn.model_selection import LeaveOneGroupOut
    tr=np.flatnonzero(d.event.to_numpy())
    for f,k in LeaveOneGroupOut().split(tr,groups=d.cell.to_numpy()[tr]):
        progress[tr[k]]=mf.infer(seq[tr[k]],mf.learn_fold(seq,d,tr[f]))
 return x,ph,progress,full
def fit():
 d=load(F);h=trainheads(d);joblib.dump(h,LOCK/'heads.joblib')
 pieces=[]
 for c in F:
  sub=d[d.cell==c].reset_index(drop=True);pr=heads(sub,trainheads(d[d.cell!=c]))
  pieces.append(pd.concat([sub[KEY],pr],axis=1))
 pd.concat(pieces).to_pickle(OUT/'oof_heads.pkl')
 w=joblib.load(ST/'inputs/es_aug_last.joblib');ss=shared.panel();x,_=shared.matrices(ss)
 off=shared.read_table(ORIG/'matched_features.csv.gz');assert ss[KEY].equals(off[KEY])
 ph=off[mf.NAMES].to_numpy();sel=(ss.split=='train')&ss.event;y=ss.target_s.to_numpy();models={}
 for fam,cls in [('xgb',XGBRegressor),('rf',RandomForestRegressor)]:
  pars=json.loads((ORIG/(fam+'_lock.json')).read_text())['parameters']
  for name in ['physics','pht','residual']:
   inputs=np.column_stack([x,ph[:,:4] if name=='physics' else ph]);model=cls(n_jobs=1,random_state=42,**pars)
   model.fit(inputs[sel],(y-ph[:,0] if name=='residual' else y)[sel]);models[fam+'_'+name]=model
 joblib.dump(models,LOCK/'trees.joblib',compress=3)
 # Verify old baseline row-level predictions using its original precision.
 a=shared.read_table(ORIG/'xgb_matched_predictions.csv.gz');q=np.clip(models['xgb_residual'].predict(np.column_stack([x,ph]))+ph[:,0],0,20000)
 (OUT/'replay.json').write_text(json.dumps({'xgb_residual_max_abs_seconds':float(abs(a.xgb_residual-q).max()),'n':len(q),'reference':'original stored covariates and OOF PHT'}))
def old_lstm(d,x):
 from lstm_baseline import DirectLSTM,forecast
 conf=json.loads((ORIG/'lstm_lock.json').read_text());seq=shared.sequence(d,x);xt=torch.from_numpy(((seq-np.array(conf['x_mean']))/np.array(conf['x_scale'])).astype('f'));p={}
 for seed in conf['seeds']:
  model=DirectLSTM(48,14);model.load_state_dict(torch.load(ORIG/'lstm_weights'/f'seed{seed}.pt',weights_only=True))
  p['lstm'+str(seed)]=forecast(model,xt,'log1p',conf['target_center'],conf['target_scale'])
 p['lstm']=np.mean(list(p.values()),axis=0);return p
def allcells(external=False):
 if not external:return list(PANELS)
 return sorted([p.name for p in (HERE/'cache').iterdir() if p.name.startswith(('CS2-','SP2_')) and (p/'rows.pkl').exists()])
def predict(cells,label):
 d=load(cells).sort_values(KEY).reset_index(drop=True);h=joblib.load(LOCK/'heads.joblib');wh=joblib.load(ST/'inputs/es_aug_last.joblib');models=joblib.load(LOCK/'trees.joblib')
 if not len(d):return
 o=heads(d,h);oof=pd.read_pickle(OUT/'oof_heads.pkl').set_index(KEY)
 sel=d.cell.isin(F)
 if sel.any():o.loc[sel,:]=oof.loc[pd.MultiIndex.from_frame(d.loc[sel,KEY]),o.columns].to_numpy()
 x,ph,p,full=oldrich(d,wh);allp=np.column_stack([ph,p])
 w=wh['trees'];xp=np.column_stack([x,ph]);direct=w['direct'].predict(xp).clip(0,2e4);res=np.clip(ph[:,0]+w['residual'].predict(xp),0,2e4);prog=w['progress'].predict(np.column_stack([x,full])).clip(0,2e4);v=d.variable.astype(bool);route=np.where(v,prog,res);gw=np.array([wh['routing'][int(a)] for a in (2*v+(d.i300>=2.5))])
 o['es']=route*(1-gw)+direct*gw;o['oldprogress']=full;o['oldLo']=w['lo'].predict(x).clip(0,2e4);o['oldHi']=w['hi'].predict(x).clip(0,2e4)
 for k,m in models.items():o[k]=np.clip(m.predict(np.column_stack([x,ph if k.endswith('physics') else allp]))+(ph[:,0] if k.endswith('residual') else 0),0,2e4)
 rf=joblib.load(ORIG/'rf_selected.joblib');xmodel=XGBRegressor();xmodel.load_model(ORIG/'xgb_selected.ubj');o['rf']=rf.predict(x).clip(0,2e4);o['xgb']=xmodel.predict(x).clip(0,2e4)
 for k,value in old_lstm(d,x).items():o[k]=value
 if label=='nasa':
  # Archived comparators use the exact published input rounding, including split-specific historic extraction.
  for name in ['xgb','rf','lstm','electrochem','xgb_matched','rf_matched']:
   arch=shared.read_table(ORIG/(name+'_predictions.csv.gz')).set_index(KEY)
   for col in arch.columns:
    if col in o or col=='electrochem':
     re=arch[col].reindex(pd.MultiIndex.from_frame(d[KEY]));arr=re.to_numpy();keep=np.isfinite(arr);o.loc[keep,col]=arr[keep]
  origp=shared.read_table(ORIG/'matched_features.csv.gz').set_index(KEY)['progress_s'].reindex(pd.MultiIndex.from_frame(d[KEY])).to_numpy()
  o.loc[np.isfinite(origp),'oldprogress']=origp[np.isfinite(origp)]
  ref=shared.read_table(ST/'inputs/locked_references.csv.gz').set_index(KEY).es.reindex(pd.MultiIndex.from_frame(d[KEY])).to_numpy();o.loc[np.isfinite(ref),'es']=ref[np.isfinite(ref)]
 path=(OUT/(label+'_base.pkl')).resolve();tmp=path.with_suffix('.writing');pd.concat([d,o],axis=1).to_pickle(tmp);tmp.replace(path)
if __name__=='__main__':
 if 'fit' in sys.argv:fit()
 if 'nasa' in sys.argv:predict(allcells(),'nasa')
 if 'external' in sys.argv:predict(allcells(True),'external')
