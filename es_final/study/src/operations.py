from paths_es import *
from voi_kernel import scorebatch
from validate_more import gates
from scipy.optimize import linprog
from functools import lru_cache
from itertools import product
dest=out('operations')
def fractions():
    p,*_=predictor();t,rich,lab,allowed=gates(p)['selected'];lock=json.loads((out('policy')/'lock.json').read_text());fees=lock['fees']
    weights=pd.read_csv(out('robustness')/'mixture_vertices.csv').iloc[:,:4].to_numpy()
    def grid(seed,n):
        c=scenario(seed,n);orig=scorebatch(c,p).argmin(1);leaf=t.apply(num.X(c,rich));used=allowed[leaf];cand=np.where(used,lab[leaf],orig)
        yr=sim.evaluate_actions(c,p)[0];j=np.arange(n)
        z=np.column_stack([yr[m][j,0,cand].astype(float)-yr[m][j,0,orig].astype(float) for m in ['cost','fail','complete']])
        z[:,0]+=fees['tree_rich' if rich else 'tree_plain']-used*fees['Exact31']
        g=2*c['doc'].astype(int)+(c['quality']>.08)
        arr=np.zeros((3,4,4));portion=np.zeros((4,4))
        for k,s in product(range(4),repeat=2):
            b=c['cat']==s;ix=(g==k)&b;arr[:,s,k]=z[ix].sum(0)/b.sum();portion[s,k]=ix.sum()/b.sum()
        return z,g,arr,portion,c['cat']
    z,g,C,portion,cat=grid(9288470,7500);z2,g2,E,part2,cat2=grid(9288471,10000);rng=np.random.default_rng(998173);u=rng.random(len(g2));rows=[];actual=[];locks=[]
    for cap in [.30,1.]:
        cost,risk,service=[weights@m for m in C];G=weights@portion
        def checked(q):
            return max(risk@q)<=.003+1e-9 and min(service@q)>=-.005-1e-9 and max(G@q)<=cap+1e-8
        possible=[np.array(a) for a in product([0.,1.],repeat=4) if checked(a)]
        best=min(possible,key=lambda a:max(cost@a))
        A=np.block([[cost,-np.ones((len(cost),1))],[risk,np.zeros((len(cost),1))],[-service,np.zeros((len(cost),1))],[G,np.zeros((len(cost),1))]])
        b=np.r_[np.zeros(len(cost)),np.full(len(cost),.003),np.full(len(cost),.005),np.full(len(cost),cap)]
        sol=linprog([0,0,0,0,1],A_ub=A,b_ub=b,bounds=[(0,1)]*4+[(None,None)],method='highs');assert sol.success
        for name,q in [('never',np.zeros(4)),('always',np.ones(4)),('deterministic',best),('fractional',sol.x[:4])]:
            locks.append(dict(cap=cap,arm=name,weights=q.tolist(),tuning_worst_cost=float(max(cost@q)),eligible_tuning=checked(q)))
            take=u<q[g2];v=z2*take[:,None];actual.append(pd.DataFrame(dict(root=np.arange(len(u)),cap=cap,arm=name,group=g2,shift=cat2,attempt=take,cost=v[:,0],fail=v[:,1],complete=v[:,2])))
            rows.append(dict(cap=cap,arm=name,attempt=take.mean(),delta_cost=v[:,0].mean(),delta_fail=v[:,1].mean(),delta_complete=v[:,2].mean(),worst_mix_expected_cost=max((weights@E[0])@q),worst_mix_attempt=max((weights@part2)@q)))
    write(dest/'mixture_rules.json',locks);output(pd.concat(actual),dest/'fractional_roots.csv.gz');output(pd.DataFrame(rows),dest/'fractional.csv')
def queue():
    p,*_=predictor();d=pd.read_csv(out('verification')/'direct_routing_times.csv.gz').pivot(index='root',columns='arm',values='wall_ms')
    c0=scenario(9288831,3200);rows=[];rng=np.random.default_rng(9288067)
    idx=rng.integers(len(d),size=len(c0['work']));arr=rng.exponential(d.VoI31.mean()/.85,len(idx)).reshape(40,80).cumsum(1)
    edge=rng.choice(sim.DELAY,len(idx))+c0['doc']+rng.uniform(-.05,.05,len(idx))
    for slice_ in ['natural','deadline_boundary']:
        c={**c0}
        if slice_=='deadline_boundary':c['deadline']=c['work']+edge/60
        for arm in ['VoI31','Exact31','VoI7']:
            ms=d[arm].to_numpy()[idx].reshape(40,80);end=np.zeros(40);lat=np.zeros_like(ms)
            for j in range(80):
                end=np.maximum(arr[:,j],end)+ms[:,j];lat[:,j]=end-arr[:,j]
            for debit in [False,True]:
                cx={**c,'deadline':np.maximum(0,c['deadline']-lat.ravel()/60000)} if debit else c
                a=scorebatch(cx,p,7 if arm=='VoI7' else 31).argmin(1);y=sim.evaluate_actions(cx,p)[0];res=num.action_results(y,a,0)
                rows.append(pd.DataFrame(dict(arm=arm,panel=slice_,debit=debit,stream=np.repeat(np.arange(40),80),root=np.arange(len(idx)),wait_service_ms=lat.ravel(),action=a,cost=res['cost'],fail=res['fail'],complete=res['complete'])))
    df=pd.concat(rows);output(df,dest/'clock_replay.csv.gz');output(df.groupby(['panel','debit','arm']).mean(numeric_only=True).drop(columns=['stream','root','action']).reset_index(),dest/'clock_summary.csv')
def slot():
    rng=np.random.default_rng(9288411);rows=[]
    for renew,high in product([0.,.5,1.],[.1,.5,.85]):
        n=3000;now=rng.choice([.4,1.,2.5],n);future=np.where(rng.random(n)<high,3.2,.3)
        fresh=rng.random(n)<renew;ex=np.mean([0])+(1-renew)*(high*2.7+(1-high)*0.)
        for name,use in [('immediate',now>.5),('opportunity',now-.5>ex),('oracle',(now>.5)&(fresh|((now-.5)>=np.maximum(0,future-.5))))]:
            later=(~use|fresh)&(future>.5);value=use*(now-.5)+later*(future-.5)
            rows.append(pd.DataFrame(dict(root=np.arange(n),renewal=renew,high_probability=high,arm=name,utility=value,used_now=use,used_later=later)))
    d=pd.concat(rows);output(d,dest/'two_period_slots.csv.gz');output(d.groupby(['renewal','high_probability','arm']).mean(numeric_only=True).drop(columns='root').reset_index(),dest/'slot_summary.csv')
def asset():
    rows=[];params=list(product([1,3,6],[.0,.12],[.0,.45]));rng=np.random.default_rng(9288937);states=np.array(list(product([0,1],[0,1])));good=states[:,0]
    for h,bias,reset in params:
        prior=np.array([( .82 if g else .18)*(bias if b else 1-bias) for g,b in states])
        L=np.column_stack([np.where((states[:,0]^states[:,1])==x,.97,.03) for x in [0,1]])
        base={0:np.array([.40,.96]),1:np.array([.18,.83])}
        trs={a:(1-reset)*v+reset*.82 for a,v in base.items()}
        matrices={}
        for a,v in trs.items():matrices[a]=np.array([[(v[g] if ng else 1-v[g])*int(nb==b) for ng,nb in states] for g,b in states])
        @lru_cache(None)
        def dp(bt,k):
            belief=np.array(bt);vals=[]
            def act(post):
                options={}
                for a in [0,1]:
                    risk=float(post@(1-good))
                    if a==1 and risk>.065:continue
                    immediate=100*risk if a else 20
                    nxt=post@matrices[a];options[a]=immediate+(dp(tuple(nxt.round(13)),k-1)[0] if k>1 else 0)
                aa=min(options,key=options.get)
                return options[aa],aa
            cost,a=act(belief);choices=[];meas=1.2
            for bit in [0,1]:
                v=belief*L[:,bit];pr=v.sum()
                if pr<1e-15:choices.append(0);continue
                value,policy=act(v/pr);meas+=pr*value;choices.append(policy)
            return (meas,True,tuple(choices)) if meas<cost else (cost,False,(a,a))
        # Common uniforms make the exogenous history comparable across policies after decisions diverge.
        assets=480;U=rng.random((assets,h,4));start=rng.random((assets,2))
        for policy in ['none','ttl0','ttl1','ttl3','myopic','lookahead']:
            for i in range(assets):
                actual=int(start[i,0]<.82);b=int(start[i,1]<bias);post=prior.copy();age=100;cost=fail=done=reads=0
                for j in range(h):
                    signal=actual^b^int(U[i,j,0]>.97)
                    if policy in ['myopic','lookahead']:
                        _,read,acts=dp(tuple(post.round(13)),1 if policy=='myopic' else h-j)
                        action=acts[signal] if read else acts[0]
                    else:
                        read=(policy!='none') and age>int(policy[-1])
                        bel=post*L[:,signal] if read else post;bel=bel/bel.sum()
                        action=int(bel@(1-good)<=.065)
                    if read:
                        post=post*L[:,signal];post/=post.sum();age=0
                    cost+=1.2*read+(100*(1-actual) if action else 20);reads+=read;fail+=action*(1-actual);done+=action*actual
                    actual=int(U[i,j,1]<trs[action][actual]);post=post@matrices[action];age+=1
                rows.append(dict(horizon=h,bias=bias,reset=reset,arm=policy,asset=i,cost=cost/h,fail=fail/h,completion=done/h,reads=reads))
    d=pd.DataFrame(rows);output(d,dest/'asset_expiry.csv.gz');output(d.groupby(['horizon','bias','reset','arm']).mean(numeric_only=True).drop(columns='asset').reset_index(),dest/'asset_summary.csv')
if __name__=='__main__':{'fraction':fractions,'queue':queue,'slot':slot,'asset':asset}[sys.argv[1]]()
