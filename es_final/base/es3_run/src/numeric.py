"""Core paired information acquisition policy and calibration, including matched ablations."""
import os,time,pickle
import numpy as np,pandas as pd
from scipy.special import ndtri
from scipy.stats import norm,binomtest
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold
from study import SPEC,V1,HOME,WORK,MODELS,OUT,write,sha
import simulator as sim
from run_policy import clopper,paired_bounds,bootstrap,pick
from simulator import current,plans,terminal,outcomes,visible,Prediction,evaluate_actions
NMS=['reuse','physics','measure','TTL','dependency','margin','VoI7','VoI31']
MET=['cost','fail','complete','energy','unserved','work_done','plan']
def scenario(split,n=None):
    s=SPEC['simulation'];sim.CFG['seeds'][split]=s['seeds'][split]
    sim.CFG['n'][split]=n or s['N'].get(split,s['N']['FINAL_min'])
    sim.CFG['futures'][split]=4 if split=='TRAIN' else 1
    return sim.make(split)
def subset(c,ids):
    ids=np.atleast_1d(ids);return {k:(v[ids] if isinstance(v,np.ndarray) and v.ndim and len(v)==c['n'] else len(ids) if k=='n' else v) for k,v in c.items()}
def value(c,p,k):
    n=c['n'];i=plans(current(c,True));nodes=ndtri((np.arange(k)+.5)/k)
    central=.45*c['z_now']+.55*p.soc.predict(p.estimator_input(c))
    z=np.clip(central[:,None]+(.026+.52*c['quality'][:,None])*nodes,.04,1)
    virtual=p.tab('circuit',z[:,:,None],i[:,None,:],c['temp_public'][:,None,None])*c['h_obs'][:,None,None]/60+p.bias[2]
    mock={**c,'k':k,'z_new':z,'h_new':np.broadcast_to(c['h_obs'][:,None],(n,k))}
    mm,ss=p.forecasts(mock,True);doc=c['doc'].astype(float)
    delay=sim.DELAY[None,:]+doc[:,None];cost=sim.ACT_COST[None,:]+.05*doc[:,None]
    b=terminal(mm,ss,c['work'],c['deadline'],delay,sim.CFG['terminal_per_plan_risk'])
    res=outcomes(c,b,cost,delay,truth=np.maximum(virtual,.01),amps=np.broadcast_to(i[:,None,:],(n,k,2)))
    return res['cost'].mean(1).argmin(1)
def base(c,p,name,ttl):
    n=c['n']
    if name in ['VoI7','VoI31']:
        k=7 if name=='VoI7' else 31
        if n>1000:return np.concatenate([value(subset(c,j),p,k) for j in np.array_split(np.arange(n),(n+999)//1000)])
        return value(c,p,k)
    if name in ['reuse','physics','measure']:return np.full(n,{'reuse':0,'physics':2,'measure':3}[name])
    if name=='TTL':return np.where(c['age']>=ttl,2,0)
    delta=np.abs(current(c,True)-c['old_i'])/c['old_i']
    if name=='dependency':return np.where((delta>.025)|(c['quality']>.095),2,0)
    return np.where((delta+.006*c['age'])*c['cache'][:,0]>np.abs(c['cache'][:,0]-c['work']),np.where(c['quality']>.09,3,2),0)
def X(c,rich):
    v=visible(c,True)
    if not rich:return v
    starts=c['deadline'][:,None]-sim.DELAY/60-c['doc'][:,None]/60
    need=c['work'][:,None]
    return np.column_stack([v,starts-need,starts-need/.75,np.minimum(1,starts/need),np.minimum(1,.75*starts/need)])
def extract(y):
    return np.stack([y[k].mean(1) for k in ['cost','fail','complete']],axis=1)
def forest(seed=991):
    return ExtraTreesRegressor(n_estimators=48,min_samples_leaf=13,max_depth=15,max_features=1.,random_state=seed,n_jobs=1)
def fit(c,targets,ref,relative,rich):
    if relative:targets=targets-np.take_along_axis(targets,ref[:,None,None],2)
    return forest().fit(X(c,rich),targets.reshape(len(ref),12))
def predicted(model,c,rich):
    return model.predict(X(c,rich)).reshape(c['n'],3,4)
def override(values,ra,rich,relative,lam,margin):
    row=np.arange(len(ra));q=values.copy()
    if relative:q[row,:,ra]=0.
    d=q-q[row,:,ra][:,:,None];score=d[:,0]+30*d[:,1]-lam*d[:,2]
    allowed=(d[:,1]<=.004)
    if rich:allowed&=(d[:,2]>=-.012)
    cand=np.where(allowed,score,np.inf).argmin(1)
    return np.where(score[row,cand]<-margin,cand,ra)
def region_keys(c):
    # Construct an episode-specific elapsed-time and drift certificate from the actual cached forecast.
    change=np.abs(current(c,True)-c['old_i'])/np.maximum(c['old_i'],.1)
    slack=c['deadline']-c['work'];margin=c['cache'][:,0]-c['work']
    return (((np.digitize(change,[.05,.22])*3+np.digitize(margin,[-4,6]))*2+(c['quality']>.08))*2+(slack<1))*2+(c['age']>35)
def region(c,targets,ra):
    s=region_keys(c);d=targets[:,:,0]-targets[np.arange(c['n']),:,ra];table=np.zeros(72,bool)
    for key in np.unique(s):
        g=d[s==key];n=len(g)
        if n<20:continue
        u=g.mean(0)+1.282*g.std(0,ddof=1)/np.sqrt(n)*np.array([1,1,-1])
        table[key]=(u[0]<=.03)&(u[1]<=.005)&(u[2]>=-.01)
    return table
def action_results(y,act,fee):
    v=pick(y,act)
    return {**{name:v[name][:,0] for name in MET},'action':act,'cost':v['cost'][:,0]+fee,'selector_fee':np.broadcast_to(fee,len(act))}
def frame_rec(r):
    return {'n':len(r['cost']),'cost':r['cost'].mean(),'fail':r['fail'].mean(),'complete':r['complete'].mean(),
            'fee':r['selector_fee'].mean(),'reuse':np.mean(r['action']==0),'measure':np.mean(r['action']==3),'energy':r['energy'].mean()}
def timing(c,functions):
    samples={k:[] for k in functions};rng=np.random.default_rng(1889)
    for f in functions.values():f(subset(c,[0]))
    prev=os.sched_getaffinity(0);os.sched_setaffinity(0,{max(prev)})
    try:
        for root in range(35):
            v=subset(c,[root])
            for key in rng.permutation(list(functions)):
                start=time.thread_time_ns();functions[key](v);s=time.thread_time_ns()-start
                samples[key].append(s)
    finally:os.sched_setaffinity(0,prev)
    return samples
def calculate(c,p,mods,tab,ref,ttl,fees,lam,margin):
    allbase={k:base(c,p,k,ttl) for k in NMS};ra=allbase[ref];hit=tab[region_keys(c)]
    acts={k:(v,fees[k]) for k,v in allbase.items()}
    for name,(model,rel,rich) in mods.items():
        v=predicted(model,c,rich)
        ac=override(v,ra,rich,rel,lam,margin)
        acts[name]=(ac,fees[ref]+fees['module_'+name])
        if name in ['residual_deadline','variance']:
            acts[name+'_cache']=(np.where(hit,0,ac),fees['region']+(~hit)*(fees[ref]+fees['module_'+name]))
    return acts,hit
def paired(a,b):
    v=a['cost']-b['cost'];ci=bootstrap(v);n=len(v);f=paired_bounds(a['fail'],b['fail']);s=paired_bounds(a['complete'],b['complete']);ab=clopper(int(a['fail'].sum()),n)
    gates=dict(absolute=ab<=.02,relative=f[1]<=.005,service=s[0]>=-.01,cost=ci[2]<0)
    detail={}
    for k in ['fail','complete']:
        A=a[k].astype(bool);B=b[k].astype(bool);x=int(sum(A&~B));z=int(sum(B&~A))
        detail[k]=dict(a_only=x,b_only=z,exact_p=binomtest(x,x+z).pvalue if x+z else 1.)
    return dict(n=n,cost_delta=v.mean(),cost_q025_q05_q95_q975=ci,fail_delta=(a['fail'].mean()-b['fail'].mean()),fail_bounds=f,completion_delta=(a['complete'].mean()-b['complete'].mean()),completion_bounds=s,absolute_upper=ab,gates=gates,discordance=detail,cost_quantiles=np.quantile(v,[0,.01,.5,.99,1]).tolist())
def power(a,b):
    mat=np.column_stack([a['cost']-b['cost'],a['fail'].astype(float)-b['fail'],a['complete'].astype(float)-b['complete'],a['fail'].astype(float)])
    cov=np.cov(mat,rowvar=False);std=np.sqrt(np.maximum(0,np.diag(cov)));std[3]=np.sqrt(.01*.99)
    s0=np.sqrt(np.maximum(np.diag(cov),1e-12));cor=cov/np.outer(s0,s0);np.fill_diagonal(cor,1.)
    rng=np.random.default_rng(5001);draw=rng.multivariate_normal(np.zeros(4),cor,30000)*std
    for n in range(11000,100001,250):
        vals=np.array([-.2,0,0,.01])+draw/np.sqrt(n);err=norm.ppf(.95)*std/np.sqrt(n)
        ok=(vals[:,0]+err[0]<0)&(vals[:,1]+err[1]<=.005)&(vals[:,2]-err[2]>=-.01)&(vals[:,3]+err[3]<=.02)
        if ok.mean()>=.8:break
    return dict(n_final=n,joint_design_power=ok.mean(),draws=len(draw),cal_sd=std.tolist(),assumed=[-.2,0,0,.01],correlation=cor.tolist())
def main():
    train=scenario('TRAIN');p=Prediction(train);yt=evaluate_actions(train,p,True,True)[0];target=extract(yt)
    dev=scenario('DEV');yd=evaluate_actions(dev,p)[0]
    ttl=min([10,25,40,60],key=lambda t:pick(yd,base(dev,p,'TTL',t))['cost'].mean())
    cal=scenario('CAL_A');ca=subset(cal,np.arange(1000));cb=subset(cal,np.arange(1000,2000));yA=evaluate_actions(ca,p)[0];yB=evaluate_actions(cb,p)[0]
    functions={k:(lambda one,s=k:base(one,p,s,ttl)) for k in NMS}
    clock=timing(dev,functions);refns=np.median(clock['VoI7']);fees={k:.05*np.median(v)/refns for k,v in clock.items()}
    eligible=[];refs={}
    for k in NMS:refs[k]=action_results(yA,base(ca,p,k,ttl),fees[k])
    for k,r in refs.items():
        if clopper(int(r['fail'].sum()),1000)<=.02 and r['complete'].mean()>=refs['measure']['complete'].mean()-.01:eligible.append(k)
    ref=min(eligible,key=lambda k:refs[k]['cost'].mean()) if eligible else 'measure'
    ra=base(train,p,ref,ttl);mods={}
    for relative in [False,True]:
        for rich in [False,True]:
            key=('residual' if relative else 'absolute')+('_deadline' if rich else '_standard')
            mods[key]=(fit(train,target,ra,relative,rich),relative,rich)
    # Equal-budget variance allocation. Out-of-fold difficulty estimates use only public inputs at assignment.
    noise=yt['cost'].std(1).mean(1);s=np.empty(train['n'])
    for tr,va in KFold(3,shuffle=True,random_state=982).split(s):
        m=forest(982).fit(X(train,True)[tr],noise[tr]);s[va]=m.predict(X(train,True)[va])
    high=np.zeros(len(s),bool);high[np.argsort(s)[-1000:]]=True
    rng=np.random.default_rng(95171);n=train['n'];k=4;i=plans(current(train,True))[:,None,:]*np.clip(1+rng.normal(0,.025+.025*np.isin(train['cat'],[1,3])[:,None],(n,k)),.8,1.2)[:,:,None]
    extra={**train,'z_new':np.clip(train['latent_z'][:,None]+rng.normal(0,.012,(n,k)),.04,1),'h_new':np.clip(train['h_true'][:,None]+rng.normal(0,.014,(n,k)),.41,1.18),'true_current':i}
    extra['truth']=p.tab('electrochem',train['latent_z'][:,None,None],i,train['latent_temp'][:,None,None])*train['h_true'][:,None,None]*np.clip(1+rng.normal(0,.021,(n,k,1)),.93,1.07)/60
    yextra=evaluate_actions(extra,p,True,True)[0];tvar=np.stack([np.where(high[:,None],(yt[k].mean(1)+yextra[k].mean(1))*.5,yt[k][:,:2].mean(1)) for k in ['cost','fail','complete']],1)
    mods['variance']=(fit(train,tvar,ra,True,True),True,True)
    tab=region(train,target,ra);rab=base(cb,p,ref,ttl);val=predicted(mods['residual_deadline'][0],cb,True);hit=tab[region_keys(cb)]
    funcs={'region':lambda one:tab[region_keys(one)]}
    for name,(model,rel,rich) in mods.items():
        funcs['module_'+name]=lambda one,m=model,r=rich,re=rel:override(predicted(m,one,r),np.zeros(one['n'],int),r,re,4,.2)
    more=timing(dev,funcs);clock.update(more);fees.update({k:.05*np.median(v)/refns for k,v in more.items()})
    write(OUT/'timing.json',dict(thread_cpu_nanoseconds=clock,fees=fees,VoI7_reference_ns=refns))
    grid=[];reference=action_results(yB,rab,fees[ref])
    for lam in [0,4,10,20]:
        for margin in [0,.2,.6]:
            act=np.where(hit,0,override(val,rab,True,True,lam,margin))
            rr=action_results(yB,act,fees['region']+(~hit)*(fees[ref]+fees['module_residual_deadline']))
            m=frame_rec(rr);m.update(lam=lam,margin=margin,eligible=bool(clopper(int(rr['fail'].sum()),1000)<=.02 and m['complete']>=reference['complete'].mean()-.01))
            grid.append(m)
    valid=[g for g in grid if g['eligible']];sel=min(valid or grid,key=lambda g:g['cost'])
    lam,margin=sel['lam'],sel['margin']
    bundle=(p,mods,tab,ref,ttl,fees,lam,margin)
    with (MODELS/'numeric.pkl').open('wb') as f:pickle.dump(bundle,f,protocol=5)
    calb=scenario('CAL_B');yy=evaluate_actions(calb,p)[0];acts,h=calculate(calb,*bundle)
    rr={k:action_results(yy,*a) for k,a in acts.items()}
    primary='residual_deadline_cache'
    pw=power(rr[primary],rr[ref]);decisionB=paired(rr[primary],rr[ref])
    write(OUT/'numeric_lock.json',dict(timestamp=time.time(),reference=ref,eligible_references=eligible,reference_summary={k:frame_rec(v) for k,v in refs.items()},selection=sel,all_calibration_settings=grid,cal_feasible=bool(valid),ttl=ttl,cache_bins=int(tab.sum()),candidate=primary,model_sha256=sha(MODELS/'numeric.pkl'),protocol_sha256=sha(HOME/'config/preregistered.json'),design_power=pw,cal_b=decisionB))
    final=scenario('FINAL',pw['n_final']);yy=evaluate_actions(final,p)[0];acts,hit=calculate(final,*bundle)
    rr={k:action_results(yy,*a) for k,a in acts.items()};decision=paired(rr[primary],rr[ref])
    decision.update(adopt=bool(eligible and valid and all(decision['gates'].values())),ref=ref,candidate=primary,cache_rate=hit.mean(),calibration_feasible=bool(valid and eligible))
    write(OUT/'numeric_decision.json',decision)
    pd.DataFrame([dict(policy=k,**frame_rec(v)) for k,v in rr.items()]).to_csv(OUT/'numeric_metrics.csv',index=False)
    pd.concat([pd.DataFrame(dict(root=np.arange(final['n']),condition=final['cat'],policy=k,cache_hit=hit,**v)) for k,v in rr.items()]).to_csv(OUT/'numeric_episodes.csv.gz',index=False,float_format='%.9g')
    sensitivity=[]
    for fee in [.5,1,2]:
        for lag in [0,15,60,120]:
            doc=final['doc'].astype(float);delays=sim.DELAY.copy();delays[3]=3+lag;delays=delays[None,:]+doc[:,None];charges=sim.ACT_COST.copy();charges[3]=.2+fee;charges=charges[None,:]+.05*doc[:,None]
            mm,ss=p.forecasts(final,True);b=terminal(mm,ss,final['work'],final['deadline'],delays,sim.CFG['terminal_per_plan_risk'])
            ys=outcomes(final,b,charges,delays)
            for arm in [primary,ref]:
                r=action_results(ys,*acts[arm]);sensitivity.append(dict(measurement_fee=fee,added_delay_seconds=lag,policy=arm,**frame_rec(r)))
    pd.DataFrame(sensitivity).to_csv(OUT/'numeric_sensitivity.csv',index=False)
    print('complete',pw['n_final'],ref,decision['adopt'],flush=True)
if __name__=='__main__':main()
