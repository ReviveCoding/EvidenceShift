from paths_es import *
from voi_kernel import scorebatch
from policy import boot
import itertools
def market():
    import game,followup_policy
    dest=out('market');p,*_=predictor();m=game.outcomes('TRAIN',p)
    lock=json.loads((BASE/'es3_run/results/game_lock.json').read_text())['strategies']
    top=json.loads((BASE/'es3_run/results/followup/policy_lock.json').read_text())['subsidy'];rows=[]
    for stream in range(32):
        num.SPEC['simulation']['seeds']['FINAL']=9287200+stream
        d=game.outcomes('FINAL',p,m,320)
        r=followup_policy.ledger(d,top['price'],[top['low'],top['high']])
        gs={'capped':r,**{k:game.allocate(d,*args) for k,args in lock.items()}}
        for name,a in gs.items():
            spend=2*np.cumsum(a['subsidy']);balance=.6*np.arange(1,161)-spend
            rows.append(pd.DataFrame(dict(stream=stream,pair=np.arange(160),arm=name,welfare=a['welfare_loss'],completion=a['completion'],EOD=a['EOD'],subsidy=a['subsidy'],measured=a['measured'],budget_balance=balance)))
    df=pd.concat(rows);output(df,dest/'pairs.csv.gz')
    streams=df.groupby(['arm','stream']).agg(cost=('welfare','mean'),completion=('completion','mean'),EOD=('EOD','mean'),subsidy=('subsidy','mean'),worst_balance=('budget_balance','min')).reset_index()
    output(streams,dest/'streams.csv');output(streams.groupby('arm').mean(numeric_only=True).drop(columns='stream').reset_index(),dest/'summary.csv')
    piv=streams.pivot(index='stream',columns='arm',values='cost');rs=[]
    for a in piv:
        for b in ['central','no_transfer']:
            v=(piv[a]-piv[b]).to_numpy();ci=boot(v);rs.append(dict(arm=a,ref=b,delta=v.mean(),lo=ci[0],hi=ci[3]))
    output(pd.DataFrame(rs),dest/'comparisons.csv')
def stress():
    p,*_=predictor();dest=out('sensitivity');c=scenario(9287413,3600)
    rows=[];choices=[];b0=scorebatch(c,p).argmin(1)
    for price,delay in itertools.product([.5,1.,2.],[.25,1.,2.,4.]):
        y=sim.evaluate_actions(c,p,timing=delay,units=(price,1.,1.))[0]
        for arm,a in [('retuned_31',scorebatch(c,p,31,price,delay).argmin(1)),('stale_31',b0),('retuned_7',scorebatch(c,p,7,price,delay).argmin(1)),('measure',np.full(c['n'],3)),('reuse',np.zeros(c['n'],int))]:
            r=num.action_results(y,a,0);data=pd.DataFrame(dict(root=np.arange(c['n']),price=price,delay=delay,arm=arm,action=a,cost=r['cost'],fail=r['fail'],complete=r['complete']))
            choices.append(data);rows.append(dict(price=price,delay=delay,arm=arm,**num.frame_rec(r),change=np.mean(a!=b0)))
    output(pd.concat(choices),dest/'price_delay_roots.csv.gz');output(pd.DataFrame(rows),dest/'price_delay.csv')
def audit():
    dest=out('robustness');source=out('policy');d=pd.read_csv(source/'episode_choices_outcomes.csv.gz');lock=json.loads((source/'lock.json').read_text())
    best=lock['conditional_challenger'];fees=lock['fees'];ref=d.Exact31.to_numpy();a=d[best].to_numpy();n=len(a);j=np.arange(n)
    feehead=fees['tree_rich' if best.startswith('r1') else 'tree_plain'];hf=d[best+'_hit'].to_numpy()
    def met(s,act):return d[[f'{s}_{a}' for a in range(4)]].to_numpy()[j,act].astype(float)
    delta={s:met(s,a)-met(s,ref) for s in ['cost','fail','complete']};delta['cost']+=feehead-hf*fees['Exact31']
    # Four groups x mixture vertices, weights restricted to +/- .10 from the nominal, sum=1
    nominal=np.asarray(sim.CFG['mixture']);vertices={tuple(nominal)}
    for free in range(4):
        others=np.delete(np.arange(4),free)
        for s in itertools.product([-1,1],repeat=3):
            w=nominal.copy();w[others]=np.clip(w[others]+.1*np.array(s),0,1);w[free]=1-w[others].sum()
            if w[free]>=-1e-9 and abs(w[free]-nominal[free])<=.10000001:vertices.add(tuple(np.round(w.clip(0,1),7)))
    groups=d.category.to_numpy();rows=[]
    for w in sorted(vertices):
        rec={f'w{i}':x for i,x in enumerate(w)}
        for name,x in delta.items():rec[name]=np.dot(w,[x[groups==g].mean() for g in range(4)])
        rows.append(rec)
    output(pd.DataFrame(rows),dest/'mixture_vertices.csv')
    # Known sampling probabilities in an independent DEV-like evaluation panel; never use final labels to choose sampling or predictors.
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import HistGradientBoostingRegressor
    p,*_=predictor();tr=num.scenario('TRAIN');dv=num.scenario('DEV');rich=best.startswith('r1');depth=int(best.split('d')[1].split('p')[0]);pur=float(best.split('p')[1].split('c')[0]);cap=float(best.split('c')[1])
    tree=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=25,random_state=34).fit(num.X(tr,rich),num.value(tr,p,31));labels=tree.classes_[tree.tree_.value[:,0].argmax(1)]
    def evalpool(c):
        le=tree.apply(num.X(c,rich));truth=scorebatch(c,p).argmin(1);ya=sim.evaluate_actions(c,p)[0];idx=np.arange(c['n'])
        get=lambda k,act:ya[k][idx,0,act].astype(float)
        return le,truth,labels[le],{k:get(k,labels[le])-get(k,truth) for k in ['cost','fail','complete']}
    le,refd,pred,z=evalpool(dv);allowed=np.zeros(len(labels),bool)
    for leaf in np.unique(le):
        ix=le==leaf;allowed[leaf]=ix.sum()>=12 and (refd[ix]==pred[ix]).mean()>=pur and z['cost'][ix].mean()<=cap and z['fail'][ix].mean()<=0 and z['complete'][ix].mean()>=0
    cal=scenario(9286890,4000);le,base,lab,z=evalpool(cal);h=allowed[le];X=num.X(cal,True)
    # Compare sampling estimators on full, independent diagnostic pool using known totals as evaluation truth.
    aux=scenario(9286891,3500);al,_,_,az=evalpool(aux)
    # Pre-computation of cheap scores/indicators independent of labels of target pool.
    auxh=allowed[al];target=az['cost']*auxh
    mu=HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=9,min_samples_leaf=35,random_state=517).fit(num.X(aux,True),target).predict(X)
    var=np.maximum(.05,HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=9,min_samples_leaf=35,random_state=618).fit(num.X(aux,True),target**2).predict(X))
    weight=np.sqrt(var);low,high=0.,20.
    for _ in range(50):
        mid=(low+high)/2;pinc=np.clip(mid*weight,.03,.9)
        if pinc.mean()<.2:low=mid
        else:high=mid
    actual=z['cost']*h;rows=[];rng=np.random.default_rng(703915)
    for rep in range(600):
        u=rng.random(len(actual))
        for design,pi in [('uniform',np.full(len(actual),.2)),('neyman_proxy',pinc)]:
            mask=u<pi
            for name,val in [('unweighted',actual[mask].mean()),('IPW',(mask*actual/pi).mean()),('AIPW',(mu+mask*(actual-mu)/pi).mean())]:
                rows.append(dict(rep=rep,sampling=design,arm=name,drawn=mask.sum(),estimated=val,true=actual.mean(),error=val-actual.mean()))
    df=pd.DataFrame(rows);output(df,dest/'sampling_repeats.csv.gz');output(df.groupby(['sampling','arm']).agg(bias=('error','mean'),rmse=('error',lambda x:np.sqrt((x*x).mean())),mean_n=('drawn','mean')).reset_index(),dest/'sampling_summary.csv')
    # Per-leaf historic repair and independent replication. All rows represent alternatives that keep the same terminal policy and clock.
    hist=pd.read_csv(BASE/'es3_run/results/followup/tree_rows.csv.gz')
    af=met('complete',d.legacy.to_numpy())-met('complete',ref);ff=met('fail',d.legacy.to_numpy())-met('fail',ref)
    b=pd.DataFrame(dict(leaf=d.leaf_legacy,hit=d.legacy_hit,gain=af>0,loss=af<0,fail_gain=ff<0,fail_loss=ff>0))
    output(b.groupby('leaf').sum(numeric_only=True).reset_index(),dest/'legacy_leaf_repair.csv')
    write(dest/'repair.json',dict(historical_gains=int((hist.complete.astype(int)>hist.ref_complete.astype(int)).sum()),historical_losses=int((hist.complete.astype(int)<hist.ref_complete.astype(int)).sum()),fresh_gains=int((af>0).sum()),fresh_losses=int((af<0).sum()),fresh_EOD_discordant=int((ff!=0).sum()),sampling_truth=float(actual.mean()),sampling_budget=float(pinc.mean())))
if __name__=='__main__':{'market':market,'stress':stress,'audit':audit}[sys.argv[1]]()
