"""Calibrate without FINAL, seal models and source hashes, then evaluate once."""
import argparse, json, pickle, time
import numpy as np
import pandas as pd
from scipy.stats import beta,norm
from sklearn.linear_model import LogisticRegression
from common import RESULT,WORK,ROOT,write_json,digest
from simulator import CFG,Prediction,make,visible,current,gbdt,evaluate_actions,voi
NAMES=CFG['reference_order']
def clopper(k,n):
    return 1. if k==n else float(beta.ppf(.95,k+1,n-k))
def wilson(p,n):
    z=norm.ppf(.95);den=1+z*z/n
    cent=(p+z*z/(2*n))/den; rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return cent-rad,cent+rad
def paired_bounds(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float);n=len(x);p=x.mean();q=y.mean()
    a,b=wilson(p,n);c,d=wilson(q,n)
    denom=np.sqrt(p*(1-p)*q*(1-q));rho=np.clip((np.mean(x*y)-p*q)/denom,-1,1) if denom>0 else 0.
    return [max(-1.,p-q-np.sqrt(max(0,(p-a)**2+(d-q)**2-2*rho*(p-a)*(d-q)))),
        min(1.,p-q+np.sqrt(max(0,(b-p)**2+(q-c)**2-2*rho*(b-p)*(q-c))))]
def bootstrap(v):
    rng=np.random.default_rng(CFG['bootstrap_seed']);n=len(v);out=[]
    for _ in range(100):out.append(np.mean(v[rng.integers(n,size=(100,n))],axis=1))
    x=np.concatenate(out);return np.quantile(x,[.025,.05,.95,.975]).tolist()
def pick(y,actions):
    return {k:np.take_along_axis(v,np.broadcast_to(actions[:,None,None],(*v.shape[:2],1)),axis=2)[...,0] for k,v in y.items()}
def basic_actions(c,system,ttl=30,allow=True):
    n=c['n'];ii=current(c,allow); diff=np.abs(ii-c['old_i'])/c['old_i'];margin=c['cache'][:,0]-c['work']
    return {'reuse':np.zeros(n,int),'physics':np.full(n,2),'measure':np.full(n,3),
        'TTL':np.where(c['age']>=ttl,2,0),'dependency':np.where((diff>.025)|(c['quality']>.095),2,0),
        'margin':np.where((diff+.006*c['age'])*c['cache'][:,0]>np.abs(margin),np.where(c['quality']>.09,3,2),0),
        'VoI':voi(c,system,allow)}
def collect(c,y,actions):
    rows=[]
    for policy,a in actions.items():
        r=pick(y,a); cost=r['cost']+(.05 if policy=='VoI' else 0)
        for j in range(c['k']):
            rows.append(pd.DataFrame(dict(episode=[f"{c['split']}-{i:04d}" for i in range(c['n'])],condition=c['cat'],policy=policy,
                future=j,action=a,plan=r['plan'][:,j],cost=cost[:,j],fail=r['fail'][:,j],complete=r['complete'][:,j],
                unserved=r['unserved'][:,j],work_done=r['work_done'][:,j],energy=r['energy'][:,j],doc_read=c['doc'])))
    return pd.concat(rows,ignore_index=True)
def metrics(frame):
    return frame.groupby('policy').agg(n=('fail','size'),cost=('cost','mean'),failures=('fail','sum'),
         failure_rate=('fail','mean'),completed=('complete','sum'),completion_rate=('complete','mean'),
         measure_rate=('action',lambda x:np.mean(x==3)),reuse_rate=('action',lambda x:np.mean(x==0)),
         mean_unserved=('unserved','mean')).reset_index()
class Learner:
    def fit(self,c,y):
        X=visible(c,True);self.models={}
        for target in ('cost','fail','complete'):
            self.models[target]=[gbdt(17+a).fit(X,y[target].mean(axis=1)[:,a]) for a in range(4)]
        self.cal=[];return self
    def predict(self,c,allow=True):
        x=visible(c,allow)
        return {name:np.stack([model.predict(x) for model in ls],axis=1) for name,ls in self.models.items()}
    def calibrate(self,c,y):
        p=self.predict(c)['fail'];self.cal=[]
        for a in range(4):
            yy=y['fail'][:,0,a].astype(int); f=np.clip(p[:,a],.001,.999); f=np.log(f/(1-f))[:,None]
            self.cal.append(LogisticRegression(C=1.,max_iter=1000).fit(f,yy) if len(np.unique(yy))>1 else (yy.sum()+.5)/(len(yy)+1))
    def select(self,c,penalty,allow=True):
        p=self.predict(c,allow);r=np.clip(p['fail'],.001,.999);logit=np.log(r/(1-r))
        calibrated=np.column_stack([m.predict_proba(logit[:,a:a+1])[:,1] if not isinstance(m,(float,np.floating)) else np.full(len(r),m) for a,m in enumerate(self.cal)])
        # Completion prediction breaks numerical ties. Service constraint is independently tested on paired outcomes.
        return np.argmin(p['cost']+penalty*calibrated-1e-5*p['complete'],axis=1)
def baseline_choice(frame):
    s=metrics(frame).set_index('policy');service=s.loc['measure','completion_rate']
    ok=[name for name in NAMES if clopper(int(s.loc[name,'failures']),int(s.loc[name,'n']))<=.02 and s.loc[name,'completion_rate']>=service-.01]
    return (min(ok,key=lambda a:s.loc[a,'cost']) if ok else 'measure'),ok
def compare(a,b):
    a=a.sort_values('episode');b=b.sort_values('episode');assert a.episode.tolist()==b.episode.tolist()
    n=len(a);v=a.cost.to_numpy()-b.cost.to_numpy();ci=bootstrap(v)
    fr=paired_bounds(a.fail,b.fail);sr=paired_bounds(a.complete,b.complete);abs_up=clopper(int(a.fail.sum()),n)
    gate={'absolute_risk':bool(abs_up<=.02),'relative_risk':bool(fr[1]<=.005),'completion':bool(sr[0]>=-.01),'lower_cost':bool(ci[2]<0)}
    return dict(n=n,mean_cost_difference=float(v.mean()),cost_bootstrap_q025_q05_q95_q975=ci,
       absolute_failure_upper95=abs_up,failure_difference=float(a.fail.mean()-b.fail.mean()),failure_paired_lower_upper=fr,
       completion_difference=float(a.complete.mean()-b.complete.mean()),completion_paired_lower_upper=sr,gate=gate,all_gates=all(gate.values()))
def corefiles():
    return [ROOT/'config/protocol.json',ROOT/'src/simulator.py',ROOT/'src/run_policy.py',ROOT/'src/grid.py',ROOT/'src/real_data.py',RESULT/'real_sources.json',WORK/'progpy_tables.npz']
def setup():
    tr=make('TRAIN');p=Prediction(tr);y,_,_=evaluate_actions(tr,p,True,True);l=Learner().fit(tr,y)
    dev=make('DEV');dy,_,_=evaluate_actions(dev,p)
    options={v:np.where(dev['age']>=v,2,0) for v in [10,25,40,60]}
    ttl=min(options,key=lambda t:pick(dy,options[t])['cost'][200:].mean())
    cal=make('CAL_A');cy,_,_=evaluate_actions(cal,p);l.calibrate(cal,cy)
    bas=basic_actions(cal,p,ttl);fr=collect(cal,cy,bas);ref,eligible=baseline_choice(fr);refdf=fr[fr.policy==ref]
    penalties=[];ref_completion=refdf.complete.mean()
    for amount in CFG['risk_penalty_grid']:
        a=l.select(cal,amount);v=pick(cy,a);n=cal['n'];fails=int(v['fail'].sum())
        penalties.append(dict(penalty=amount,cost=v['cost'].mean(),failure_upper=clopper(fails,n),completion=v['complete'].mean()))
    good=[v for v in penalties if v['failure_upper']<=.02 and v['completion']>=ref_completion-.01]
    chosen=min(good,key=lambda x:x['cost']) if good else min(penalties,key=lambda x:(x['failure_upper'],x['cost']))
    selection={'ttl_minutes':ttl,'reference':ref,'eligible_references':eligible,'penalty':chosen['penalty'],'penalty_candidates':penalties,'penalty_feasible':bool(good)}
    bas['learned']=l.select(cal,chosen['penalty']);metrics(collect(cal,cy,bas)).to_csv(RESULT/'cal_a_policy_metrics.csv',index=False)
    model=WORK/'policy.pkl'
    with model.open('wb') as f:pickle.dump((p,l,selection),f,protocol=5)
    hashes={path.name:digest(path) for path in corefiles()+[model]}
    write_json(RESULT/'calibration_lock.json',{'selection':selection,'sha256':hashes,'time_unix':time.time(),'unseen_splits':['CAL_B','FINAL']})
    print('locked',selection,flush=True)
def generate(split):
    model=WORK/'policy.pkl';frozen=json.loads((RESULT/'calibration_lock.json').read_text())
    for f in corefiles()+[model]:assert digest(f)==frozen['sha256'][f.name],f
    with model.open('rb') as fp:p,l,s=pickle.load(fp)
    c=make(split);y,m,sd=evaluate_actions(c,p);a=basic_actions(c,p,s['ttl_minutes']);a['learned']=l.select(c,s['penalty'])
    fr=collect(c,y,a);fr.to_csv(RESULT/f'{split.lower()}_episodes.csv.gz',index=False,float_format='%.9g')
    met=metrics(fr);met.to_csv(RESULT/f'{split.lower()}_metrics.csv',index=False)
    cand=fr[fr.policy=='learned'];ref=fr[fr.policy==s['reference']]
    evaluation=compare(cand,ref);evaluation['reference']=s['reference'];evaluation['eligible_comparator']=bool(s['eligible_references'])
    evaluation['adopt']=bool(evaluation['all_gates'] and s['eligible_references'] and s['penalty_feasible'])
    write_json(RESULT/f'{split.lower()}_decision.json',evaluation)
    if split=='FINAL':
        fr.groupby(['policy','condition']).agg(n=('episode','size'),cost=('cost','mean'),failure=('fail','mean'),completion=('complete','mean')).to_csv(RESULT/'final_slices.csv')
        alt,_,_=evaluate_actions(c,p,False);selected=l.select(c,s['penalty'],False);altfr=collect(c,alt,{'metadata_only':selected})
        altfr['doc_read']=False;altfr.to_csv(RESULT/'e7_numeric_scope_episodes.csv.gz',index=False,float_format='%.9g')
        scope=compare(cand,altfr);sub=c['doc']
        scope['document_required']=compare(cand[cand.doc_read],altfr[sub]);scope['no_document_required']=compare(cand[~cand.doc_read],altfr[~sub])
        write_json(RESULT/'e7_numeric_scope.json',scope)
        sensitivity=[]
        for ix in range(4):
            for mlt in [.5,2.]:
                weights=[1.,1.,1.];timing=1.
                if ix==3:timing=mlt
                else:weights[ix]=mlt
                yy,_,_=evaluate_actions(c,p,timing=timing,units=weights)
                for name in ['learned',s['reference']]:
                    vv=pick(yy,a[name]);sensitivity.append(dict(changed=['measurement','unserved','incident','delay'][ix],factor=mlt,policy=name,cost=vv['cost'].mean()+(.05 if name=='VoI' else 0),failure=vv['fail'].mean(),completion=vv['complete'].mean()))
        pd.DataFrame(sensitivity).to_csv(RESULT/'sensitivity.csv',index=False)
        action_rates=[]
        for idx,label in enumerate(CFG['actions']):
            msk=a['learned']==idx;count=int(msk.sum());x={k:v[:,0,:] for k,v in y.items()}
            if idx==0:diag=(~x['complete'][:,0]&x['complete'][:,3])|(x['fail'][:,0]&~x['fail'][:,3]);label2='failure_or_miss_avoided_by_measurement'
            else:diag=(x['complete'][:,0]==x['complete'][:,idx])&(x['fail'][:,0]==x['fail'][:,idx])&(x['cost'][:,0]<x['cost'][:,idx]);label2='same_binary_endpoints_cheaper_reuse'
            action_rates.append(dict(action=label,chosen=count,diagnosis=label2,observed=int((diag&msk).sum())))
        pd.DataFrame(action_rates).to_csv(RESULT/'action_diagnostics.csv',index=False)
    print(split,'done',evaluation,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['lock','CAL_B','FINAL']);arg=parser.parse_args().stage
    if arg=='lock':setup()
    else:generate(arg)
