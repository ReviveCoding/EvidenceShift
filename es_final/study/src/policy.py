from paths_es import *
from voi_kernel import prepare,scores,exact,scorebatch
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import beta
import time,itertools
dest=out('policy')
def times(c,p,tree,rep):
    funcs={'VoI31':lambda t:num.value(t,p,31),'Exact31':lambda t:exact(t,p),'VoI7':lambda t:num.value(t,p,7),'Exact7':lambda t:exact(t,p,7),'tree_rich':lambda t:tree.predict(num.X(t,True)),'tree_plain':lambda t:tree.predict(num.X(t,True)),'rules':lambda t:num.base(t,p,'dependency',30),'fixed':lambda t:np.full(t['n'],3)}
    # plain tree does not need deadline feature construction
    dummy=DecisionTreeClassifier(max_depth=5,random_state=34).fit(num.X(c,False),np.arange(c['n'])%4)
    funcs['tree_plain']=lambda t:dummy.predict(num.X(t,False))
    for f in funcs.values():f(num.subset(c,[0]))
    rng=np.random.default_rng(615+rep);rows=[]
    for j in range(rep):
        t=num.subset(c,[j])
        for key in rng.permutation(list(funcs)):
            c0=time.process_time_ns();w=time.perf_counter_ns();funcs[key](t)
            rows.append(dict(root=j,method=key,wall_ns=time.perf_counter_ns()-w,cpu_ns=time.process_time_ns()-c0))
    return pd.DataFrame(rows)
def boot(v,r=10000,seed=113041):
    v=np.asarray(v,float);u,cnt=np.unique(v,return_counts=True)
    if len(u)==1:return np.repeat(u[0],4)
    rng=np.random.default_rng(seed);n=len(v)
    if len(u)<500:
        bs=rng.multinomial(n,cnt/n,size=r)@u/n
    else:
        bs=np.concatenate([v[rng.integers(n,size=(min(24,r-i),n))].mean(1) for i in range(0,r,24)])
    return np.quantile(bs,[.025,.05,.95,.975])
def paired(a,b):
    n=len(a['cost']);r={'n':n}
    for m in ['cost','raw_cost','fail','complete']:
        v=a[m].astype(float)-b[m].astype(float);r['delta_'+m]=v.mean()
        if m in ['cost','raw_cost']:ci=boot(v);lo,hi=ci[1:3];r[m+'_lo95'],r[m+'_hi95']=ci[0],ci[3]
        else:
            # Simultaneous 97.5%-one-sided CP limits for discordant rates, by union bound.
            pos=int((v>0).sum());neg=int((v<0).sum())
            low=lambda x:0 if x==0 else beta.ppf(.025,x,n-x+1)
            up=lambda x:1 if x==n else beta.ppf(.975,x+1,n-x)
            lo=low(pos)-up(neg);hi=up(pos)-low(neg)
            r[m+'_gain'],r[m+'_loss']=pos,neg
        r[m+'_lo'],r[m+'_hi']=lo,hi
    r['absolute_EOD_upper']=num.clopper(int(a['fail'].sum()),n)
    r['pass_all']=bool(r['absolute_EOD_upper']<=.02 and r['fail_hi']<=.005 and r['complete_lo']>=-.01 and r['cost_hi']<0)
    return r
def results(y,a,fee):return {**num.action_results(y,a,fee),'raw_cost':num.action_results(y,a,0.)['cost']}
def summ(r):return {**num.frame_rec(r),'raw_cost':r['raw_cost'].mean(),'fail_n':int(r['fail'].sum()),'complete_n':int(r['complete'].sum())}
def main():
    p,mods,rt,ref,ttl,*_=predictor()
    tr=num.scenario('TRAIN');dev=num.scenario('DEV');cal=scenario(9286401,4000)
    teacher=lambda c:num.base(c,p,'VoI31',ttl)
    at,ad,ac=[teacher(c) for c in [tr,dev,cal]]
    yd=sim.evaluate_actions(dev,p)[0];yc=sim.evaluate_actions(cal,p)[0]
    bcd=results(yd,ad,0);tree_models={}
    for rich,depth in itertools.product([False,True],[5,7,9]):
        x=lambda c:num.X(c,rich)
        t=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=25,random_state=34).fit(x(tr),at)
        ids=t.apply(x(dev));lab=t.classes_[t.tree_.value[:,0].argmax(1)];cand=results(yd,lab[ids],0)
        count=np.bincount(ids,minlength=len(lab))
        def stat(v):return np.bincount(ids,weights=v,minlength=len(lab))/np.maximum(count,1)
        tree_models[(rich,depth)]=(t,lab,count,stat(lab[ids]==ad),stat(cand['cost']-bcd['cost']),stat(cand['fail'].astype(int)-bcd['fail']),stat(cand['complete'].astype(int)-bcd['complete']))
    caltim=times(cal,p,tree_models[(True,7)][0],144)
    output(caltim,dest/'calibration_timing.csv')
    med=caltim.groupby('method').cpu_ns.median();fees=(.05*med/med.VoI7).to_dict()
    b=results(yc,ac,fees['Exact31']);designs={};selrows=[]
    def add(name,rich,depth,accept):
        t,lab,*_=tree_models[rich,depth];le=t.apply(num.X(cal,rich));use=accept[le]
        fee=fees['tree_rich' if rich else 'tree_plain']+(~use)*fees['Exact31'];res=results(yc,np.where(use,lab[le],ac),fee)
        m=summ(res);elig=m['fail']<=b['fail'].mean()+.003 and m['complete']>=b['complete'].mean()-.005 and num.clopper(m['fail_n'],m['n'])<=.02
        designs[name]=(rich,depth,accept);selrows.append(dict(name=name,rich=rich,depth=depth,hit=use.mean(),eligible=elig,**m))
    for (rich,depth),(t,lab,n,agree,dc,df,ds) in tree_models.items():
        if rich and depth==7:add('legacy',rich,depth,(n>=10)&(agree>=.98))
        for pur,cap in itertools.product([.85,.95,.99],[0.,.12]):
            add(f'r{int(rich)}d{depth}p{pur}c{cap}',rich,depth,(n>=12)&(agree>=pur)&(dc<=cap)&(df<=0)&(ds>=0))
    best=min([x for x in selrows if x['eligible']],key=lambda x:x['cost'])['name']
    chosen=best if min(x['cost'] for x in selrows if x['eligible'])<b['cost'].mean() else 'Exact31'
    output(pd.DataFrame(selrows),dest/'selection_grid.csv')
    write(dest/'lock.json',dict(conditional_challenger=best,selected=chosen,fees=fees,train=tr['n'],dev=dev['n'],cal=cal['n'],seed=9286471,n=24000,exact_reference='VoI31',locked_at=time.time()))
    # Only now generate the final policies and endpoint data.
    c=scenario(9286471,24000);y=sim.evaluate_actions(c,p)[0]
    base=teacher(c);scores31=scorebatch(c,p);eq=scores31.argmin(1)
    assert np.array_equal(base,eq),'algebraic equivalence failed'
    aa={};F={};hits={};leaf_idx={};frac_prob=None
    def assign(name,act,fee,h=None):
        aa[name]=act;F[name]=results(y,act,fee)
        if h is not None:hits[name]=h
    assign('VoI31',base,fees['VoI31']);assign('Exact31',eq,fees['Exact31'])
    for label in ['reuse','physics','measure','TTL','dependency','margin','VoI7']:
        fee=fees['VoI7' if label=='VoI7' else 'rules' if label in ('TTL','dependency','margin') else 'fixed']
        assign(label,num.base(c,p,label,ttl),fee)
    assign('fast_only',np.ones(c['n'],int),fees['fixed'])
    for name in ['legacy',best,*[u for u in designs if u!=best and u!='legacy']]:
        rich,depth,accept=designs[name];t,lab,*_=tree_models[rich,depth];le=t.apply(num.X(c,rich));use=accept[le]
        assign(name,np.where(use,lab[le],eq),fees['tree_rich' if rich else 'tree_plain']+(~use)*fees['Exact31'],use);leaf_idx[name]=le
    rich,depth,allow=designs[best];t,lab,*_=tree_models[rich,depth];l=t.apply(num.X(c,rich));head=fees['tree_rich' if rich else 'tree_plain']
    assign('unrestricted_tree',lab[l],head,np.ones(len(l),bool))
    # Pre-specified fractional fallback, not tuned on final. Couples selection via a root-level random uniform.
    u=np.random.default_rng(9286113).random(c['n'])
    accept=allow[l]
    for prob in [.25,.5,.75]:
        use=accept&(u<prob);assign('mix_'+str(prob),np.where(use,lab[l],eq),head+(~use)*fees['Exact31'],use)
    pr={}
    for k,r in F.items():pr[k]=dict(arm=k,hit=np.mean(hits.get(k,np.zeros(c['n']))),**summ(r))
    out_rows=pd.DataFrame(pr.values());output(out_rows,dest/'arms.csv')
    chosen_list=list(dict.fromkeys(['Exact31',best,'legacy','unrestricted_tree','VoI7','measure','mix_0.25','mix_0.5','mix_0.75']))
    contrasts=[]
    for a in chosen_list:
        for bn in (['VoI31'] if a=='Exact31' else ['Exact31','VoI31']):
            v=paired(F[a],F[bn]);contrasts.append(dict(arm=a,baseline=bn,**v))
    output(pd.DataFrame(contrasts),dest/'paired.csv')
    df=pd.DataFrame(dict(root=np.arange(c['n']),category=c['cat'],work=c['work'],deadline=c['deadline'],quality=c['quality'],age=c['age'],leaf_best=l,leaf_legacy=leaf_idx['legacy'],margin=np.sort(scores31,axis=1)[:,1]-scores31.min(1)))
    for a in range(4):
        for met in ['cost','fail','complete','plan','energy','unserved']:df[f'{met}_{a}']=y[met][:,0,a]
        df[f'score_{a}']=scores31[:,a]
    for k in aa:df[k]=aa[k]
    for k in list(dict.fromkeys([best,'legacy'])):df[k+'_hit']=hits[k]
    output(df,dest/'episode_choices_outcomes.csv.gz')
    ft=times(c,p,tree_models[(True,7)][0],384);output(ft,dest/'final_timing.csv')
    data=[]
    for k in chosen_list:
        for cat in range(4):
            mask=c['cat']==cat
            for m in ['cost','raw_cost','fail','complete']:
                d=F[k][m].astype(float)-F['VoI31'][m].astype(float);data.append(dict(arm=k,group=cat,metric=m,n=mask.sum(),delta=d[mask].mean()))
    output(pd.DataFrame(data),dest/'group_contrasts.csv')
    # Conditional oracle uses the actual post-action outcomes and cannot be deployed.
    oracle=np.argmin(y['cost'][:,0,:],axis=1);write(dest/'oracle_diagnostic.json',summ(results(y,oracle,0)))
    print('complete',chosen,best,24000,flush=True)
if __name__=='__main__':main()
