"""Qwen NF4 output adapters, crossed SFT controls, paired GRPO and terminal-policy replay."""
import json,pickle,time,copy
import numpy as np,pandas as pd,torch
from scipy.special import ndtr
from sklearn.isotonic import IsotonicRegression
from study import V1,MODELS,OUT,write,sha
from numeric import scenario,base
import simulator as sm,agent_state as st,posttrain as pt,risk_grammar as rg
Q=OUT/'qwen';Q.mkdir(exist_ok=True)
ORIG=st.termkeys
class Teacher:
    def __init__(self,p,ref,ttl):self.p=p;self.ref=ref;self.ttl=ttl
    def select(self,c,penalty,allow):
        if not allow:
            currents=sm.current(c,False);c={**c,'raw':currents,'scale':np.ones(c['n']),'public_standard_i':currents,'doc':np.zeros(c['n'],bool)}
        return base(c,self.p,self.ref,self.ttl)
def switch(refine):
    st.termkeys=rg.refined if refine else ORIG
    pt.KEYS=rg.KEYS if refine else st.KEYS;pt.MASK=rg.MASK if refine else st.MASK
    w=np.load((Q if refine else V1/'results')/'qwen_states.npz')
    return torch.from_numpy(w['hidden'].astype('float32')),torch.from_numpy(w['logits'].astype('float32'))
def numeric_risk(c,p,allow):
    means,sd=p.forecasts(c,allow,oof=(c['split']=='TRAIN' and allow));delay=sm.DELAY[None,:]+(allow*c['doc'])[:,None]
    need=c['work'][:,None,None,None]/np.array([1.,.75])
    stop=np.minimum(need,np.maximum(0,(c['deadline'][:,None,None]-delay[:,None,:]/60)[...,None]))
    z=(stop-means)/sd;r=ndtr(z);emt=np.clip(stop-((stop-means)*r+sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi)),0,stop)
    return r,emt,need,(c['truth'][:,:,None,:]<stop)
def calib(c,p):
    raw,_,_,y=numeric_risk(c,p,True)
    return [[IsotonicRegression(out_of_bounds='clip').fit(raw[:,:,a,b].ravel(),np.broadcast_to(y,raw.shape)[:,:,a,b].ravel()) for b in range(2)] for a in range(4)]
def iso_terminal(c,p,cal,allow):
    raw,emt,need,_=numeric_risk(c,p,allow);risk=raw.copy()
    for a in range(4):
        for b in range(2):risk[:,:,a,b]=cal[a][b].predict(raw[:,:,a,b].ravel()).reshape(risk.shape[:2])
    score=20*(1-emt/need)+100*risk+.008*emt;score=np.where(risk<=.065,score,1e6)
    return np.concatenate([score,np.full((*score.shape[:-1],1),20.)],-1).argmin(-1)
def demonstrations(panel,hard,unique,boundary):
    rng=np.random.default_rng(6406);rows=[]
    for flag,count in [(False,1400),(True,600)]:
        roots=np.flatnonzero(panel.c['doc']==flag);w=1+1.5*hard[roots] if boundary else np.ones(len(roots))
        chosen=rng.choice(roots,count,replace=not unique,p=w/w.sum())
        for root in chosen:
            f=int(rng.integers(4));rows.append(dict(root=int(root),future=f,trace=panel.teacher_trace(root,flag,f)))
    rng.shuffle(rows);assert sum(len(v['trace']) for v in rows)==4600
    return rows
def rec(panel,branch,a,plan):
    j=np.arange(len(a));return {k:arr[j,branch,0,a,plan] for k,arr in panel.rewards.items()}
def acting(panel,dist):
    j=np.arange(panel.c['n']);act=dist.argmax(1);first=act[panel.infos[:,0]];branch=(first==4).astype(int)
    a=np.where(branch,act[panel.infos[:,1]],first);assert np.max(a)<4
    terminal=act[panel.keys[j,branch,0,a]]-5
    r=rec(panel,branch,a,terminal);r['cost']=r['cost']+.00001*(2+branch)
    return branch,a,terminal,r
def makeframe(c,arm,seed,branch,a,plan,r):
    return pd.DataFrame(dict(root=np.arange(c['n']),arm=arm,seed=seed,read=branch,action=a,plan=plan,cost=r['cost'],fail=r['fail'],complete=r['complete'],category=c['cat']))
def main():
    with (MODELS/'numeric.pkl').open('rb') as f:p,_,_,ref,ttl,*_=pickle.load(f)
    c=scenario('TRAIN');teacher=Teacher(p,ref,ttl);cal=calib(scenario('DEV'),p)
    switch(True);tr=st.AgentPanel(c,p,teacher,0)
    risk=numeric_risk(c,p,True)[0];j=np.arange(c['n']);chosen=tr.info_teacher[:,1]
    chosenrisk=risk[j,:,chosen,:]
    near=np.min(np.abs(chosenrisk-.065),axis=(1,2))<.025
    models=[];train_info=[];rolls=[]
    for fine in [True,False]:
        H,Z=switch(fine);panel=tr if fine else st.AgentPanel(c,p,teacher,0)
        variants=[(False,False),(True,False),(False,True),(True,True)] if fine else [(True,True)]
        for seed in [17,29,43]:
            for clean,bound in variants:
                key=f"{'fine' if fine else 'coarse'}_U{int(clean)}B{int(bound)}"
                d=demonstrations(panel,near,clean,bound);actor=pt.Actor(H,Z,seed);loss,count=pt.sft(actor,d,seed)
                pt.save(actor,Q/f'{key}_{seed}.npz');models.append((key,seed,fine))
                train_info.append(dict(arm=key,seed=seed,demos=len(d),unique_roots=len(set(v['root'] for v in d)),near_fraction=float(np.mean([near[v['root']] for v in d])),tokens=count,loss=loss))
                if fine and clean and bound:
                    for fee in [False,True]:
                        gr='GRPO_fee' if fee else 'GRPO_no_fee';a=copy.deepcopy(actor)
                        rows,zero=pt.grpo(a,panel,seed,fee);pt.save(a,Q/f'{gr}_{seed}.npz');models.append((gr,seed,fine))
                        for x in rows:x.update(arm=gr,seed=seed)
                        rolls.extend(rows);train_info.append(dict(arm=gr,seed=seed,zero_variance_groups=zero,groups=128))
    pd.DataFrame(rolls).to_csv(Q/'rollouts.csv.gz',index=False)
    write(Q/'training_lock.json',dict(timestamp=time.time(),hashes={f.name:sha(f) for f in Q.glob('*.npz')},teacher=ref,demonstrations=train_info,near_risk_band=[.04,.09],rank=16,trainable_output_symbols=8))
    n=json.loads((OUT/'numeric_lock.json').read_text())['design_power']['n_final']
    final=scenario('FINAL',n);frames=[];crosses=[];stats=[]
    for fine in [False,True]:
        H,Z=switch(fine);panel=st.AgentPanel(final,p,teacher,0)
        for arm,seed,tag in models+[('untrained',17,True)]:
            if tag!=fine:continue
            actor=pt.Actor(H,Z,seed)
            if arm!='untrained':
                z=np.load(Q/f'{arm}_{seed}.npz');actor.A.data.copy_(torch.from_numpy(z['A']));actor.B.data.copy_(torch.from_numpy(z['B']))
            dist=pt.probs(actor);b,a,t,r=acting(panel,dist)
            # Verify vectorized inference against the actual original host for individual greedy traces.
            for root in [0,1,2,5,9]:
                _,row=pt.rollout(panel,dist,root,0,np.random.default_rng(5),greedy=True)
                assert abs(r['cost'][root]-row['cost'])<1.e-8 and t[root]==row['plan']
            frames.append(makeframe(final,arm,seed,b,a,t,r))
            if arm=='GRPO_fee' and seed==17:
                j=np.arange(n);iso=[iso_terminal(final,p,cal,allow) for allow in [False,True]]
                for selector in ['numeric','Qwen']:
                    branch=final['doc'].astype(int) if selector=='numeric' else b
                    action=panel.info_teacher[j,branch] if selector=='numeric' else a
                    for terminal in ['raw_numeric','calibrated_numeric','Qwen']:
                        if terminal=='Qwen':plan=dist.argmax(1)[panel.keys[j,branch,0,action]]-5
                        elif terminal=='raw_numeric':plan=panel.plan_teacher[j,branch,0,action]
                        else:plan=np.stack(iso,axis=1)[j,branch,0,action]
                        rr=rec(panel,branch,action,plan)
                        crosses.append(makeframe(final,selector+'_'+terminal,17,branch,action,plan,rr))
    fr=pd.concat(frames,ignore_index=True);cx=pd.concat(crosses,ignore_index=True)
    for name,z in [('agent',fr),('cross',cx)]:
        z.to_csv(Q/f'{name}_episodes.csv.gz',index=False,float_format='%.9g')
        z.groupby(['arm','seed']).agg(n=('cost','size'),cost=('cost','mean'),complete=('complete','mean'),EOD=('fail','mean'),read=('read','mean'),hold=('plan',lambda v:np.mean(v==2))).reset_index().to_csv(Q/f'{name}_metrics.csv',index=False)
    for seed,g in fr.groupby('seed'):
        piv=g.pivot(index='root',columns='arm',values='cost')
        for a,b in [('fine_U1B0','fine_U0B0'),('fine_U0B1','fine_U0B0'),('fine_U1B1','fine_U0B0'),('fine_U1B1','coarse_U1B1'),('GRPO_fee','GRPO_no_fee'),('GRPO_fee','fine_U1B1')]:
            d=(piv[a]-piv[b]).to_numpy();rng=np.random.default_rng(67)
            s=np.concatenate([rng.choice(d,(40,len(d))).mean(1) for _ in range(30)])
            stats.append(dict(seed=seed,a=a,b=b,delta=d.mean(),lo=np.quantile(s,.025),hi=np.quantile(s,.975)))
    pd.DataFrame(stats).to_csv(Q/'paired.csv',index=False);print('complete',len(rolls),len(fr),flush=True)
if __name__=='__main__':main()
