from common_io import *
import time
from paths_es import predictor,scenario,num,sim
from voi_kernel import scorebatch,prepare,scores
from policy import paired
from scipy.special import ndtri
from sklearn.tree import DecisionTreeClassifier
ARMS=['Exact31','tree_old','tree_measure_protected','tree_loss_screened','certified','reuse']
def reference(c,p):return scores(c,prepare(c,p)).argmin(1) if c['n']<=450 else scorebatch(c,p).argmin(1)
def certificate(c,p):
    """Exact A0 score, and action lower bounds allowing free choice of any feasible running time."""
    n=c['n'];k=31;aa=sim.plans(sim.current(c,True));ctr=.45*c['z_now']+.55*p.soc.predict(p.estimator_input(c))
    z=np.clip(ctr[:,None]+(.026+.52*c['quality'][:,None])*ndtri((np.arange(k)+.5)/k),.04,1)
    amps=np.broadcast_to(aa[:,None,:],(n,k,2))
    q=p.tab('circuit',z[:,:,None],aa[:,None,:],c['temp_public'][:,None,None])*c['h_obs'][:,None,None]/60
    y=np.maximum(q+p.bias[2],.01);m=np.maximum(c['cache'][:,None,None,:]+p.bias[0],.01)
    sd=p.unc_factor({**c,'public_standard_i':sim.current(c,True)})[:,None,0:1,None]*p.sd[None,None,0:1,:]
    delays=sim.DELAY[None,:]+c['doc'][:,None];costs=sim.ACT_COST[None,:]+.05*c['doc'][:,None]
    terminal=sim.terminal(m,sd,c['work'],c['deadline'],delays[:,:1],sim.CFG['terminal_per_plan_risk'])
    plan=np.broadcast_to(terminal,(n,k,1))
    u=sim.outcomes(c,plan,costs[:,:1],delays[:,:1],truth=y,amps=amps)['cost'].mean(1)[:,0]
    need=c['work'][:,None,None]/np.array([1.,.75]);stop=np.minimum(need,np.maximum(0,c['deadline'][:,None,None]-delays[:,:,None]/60))
    best=20*(1-stop/need)+.2*aa[:,None,:]*stop/60
    lower=costs+np.minimum(20,best.min(2))
    return u,lower
def fit(p):
    tr=num.scenario('TRAIN');dv=num.scenario('DEV');a=reference(tr,p);b=reference(dv,p)
    tree=DecisionTreeClassifier(max_depth=9,min_samples_leaf=25,random_state=34).fit(num.X(tr,False),a)
    leaf=tree.apply(num.X(dv,False));lab=tree.classes_[tree.tree_.value[:,0].argmax(1)];base=lab[leaf]
    y=sim.evaluate_actions(dv,p)[0];d={m:y[m][np.arange(len(b)),0,base].astype(float)-y[m][np.arange(len(b)),0,b].astype(float) for m in ['cost','complete','fail']}
    old=np.zeros(len(lab),bool);guard=old.copy()
    for i in np.unique(leaf):
        k=leaf==i
        old[i]=k.sum()>=12 and (base[k]==b[k]).mean()>=.85 and d['cost'][k].mean()<=0 and d['complete'][k].mean()>=0 and d['fail'][k].mean()<=0
        guard[i]=old[i] and k.sum()>=25 and not any(d['fail'][k]>0) and not any(d['complete'][k]<0) and (b[k]==3).sum()==0 and np.quantile(d['cost'][k],.95)<=.02
    return tree,lab,old,guard
def choose(c,p,model,arm):
    n=c['n'];tree,lab,old,guard=model
    if arm=='Exact31':return reference(c,p),np.zeros(n,bool)
    if arm=='reuse':return np.zeros(n,int),np.ones(n,bool)
    if arm=='certified':
        upper,low=certificate(c,p);hit=upper+1e-10<low[:,1:].min(1);out=np.zeros(n,int)
    else:
        leaves=tree.apply(num.X(c,False));out=lab[leaves].copy()
        hit=(guard if arm=='tree_loss_screened' else old)[leaves].copy()
        if arm=='tree_measure_protected' and hit.any():
            sub=num.subset(c,np.flatnonzero(hit));upper,low=certificate(sub,p);hit[hit]=upper+1e-10<low[:,3]
    if (~hit).any():out[~hit]=reference(num.subset(c,np.flatnonzero(~hit)),p)
    return out,hit
def timing(c,p,model,count):
    rng=np.random.default_rng(16000+count);rows=[]
    for j in range(count):
        s=num.subset(c,[j])
        for arm in rng.permutation(ARMS+['VoI7']):
            t=time.process_time_ns();w=time.perf_counter_ns()
            if arm=='VoI7':a=num.value(s,p,7);h=[False]
            else:a,h=choose(s,p,model,arm)
            rows.append(dict(root=j,arm=arm,hit=h[0],action=a[0],cpu=(time.process_time_ns()-t)/1e6,wall=(time.perf_counter_ns()-w)/1e6))
    return pd.DataFrame(rows)
def panel(phase,c,p,model,fees):
    all_y=sim.evaluate_actions(c,p)[0];n=c['n'];jj=np.arange(n);outcomes={};rows=[];summary=[];ref=reference(c,p)
    for arm in ARMS:
        act,hit=choose(c,p,model,arm);res=num.action_results(all_y,act,fees[arm]);res['raw_cost']=num.action_results(all_y,act,0)['cost'];outcomes[arm]=res
        entry=pd.DataFrame(dict(phase=phase,root=jj,arm=arm,action=act,ref_action=ref,hit=hit,cost=res['cost'],raw_cost=res['raw_cost'],fail=res['fail'],complete=res['complete']))
        rows.append(entry)
        summary.append(dict(phase=phase,arm=arm,n=n,cost=res['cost'].mean(),raw_cost=res['raw_cost'].mean(),fee=fees[arm],fail=res['fail'].mean(),complete=res['complete'].mean(),fails=res['fail'].sum(),completed=res['complete'].sum(),changes=(ref!=act).sum(),hit=hit.sum(),measure_skipped=((ref==3)&(act!=3)).sum()))
        if arm=='certified':assert np.array_equal(act,ref)
    b=outcomes['Exact31'];diff=[]
    for arm in ARMS:
        diff.append(dict(phase=phase,arm=arm,**paired(outcomes[arm],b)))
    return pd.concat(rows),pd.DataFrame(summary),pd.DataFrame(diff)
def main():
    p,*_=predictor();model=fit(p);cal=scenario(1503911,5000)
    tim=timing(cal,p,model,192);rate=.05/tim[tim.arm=='VoI7'].cpu.median();fees=(tim.groupby('arm').cpu.mean()*rate).to_dict()
    rec,met,pa=panel('cal',cal,p,model,fees)
    valid=met.merge(pa[['arm','pass_all']],on='arm');valid=valid[valid.pass_all].sort_values('cost')
    lock=valid.arm.iloc[0] if len(valid) else 'Exact31'
    save(dict(selected=lock,price_rate=rate,fees=fees,old_leaves=np.flatnonzero(model[2]).tolist(),guard_leaves=np.flatnonzero(model[3]).tolist()),'results/selector/selection.json')
    print('calibration selected',lock,flush=True);test=scenario(1503912,24000);rr,mm,pp=panel('test',test,p,model,fees)
    live=timing(test,p,model,320)
    persist(pd.concat([tim.assign(phase='cal'),live.assign(phase='test')]),'selector/times.csv.gz')
    persist(pd.concat([rec,rr]),'selector/roots.csv.gz');persist(pd.concat([met,mm]),'selector/summary.csv');persist(pd.concat([pa,pp]),'selector/paired.csv')
    compare=rr[rr.root<320].merge(live,on=['root','arm'],suffixes=('_batch','_single'))
    assert np.array_equal(compare.action_batch,compare.action_single)
    print(mm.to_string(index=False),flush=True)
if __name__=='__main__':main()
