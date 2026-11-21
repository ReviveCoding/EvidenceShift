from paths_es import *
from voi_kernel import prepare,scores,scorebatch
from policy import boot
import time,itertools
from scipy import stats
from sklearn.tree import DecisionTreeClassifier
dest=out('verification')
def original_scores(c,p):
    # Frozen original quadrature in numeric.value, with action argmin suppressed for score auditing.
    from scipy.special import ndtri
    k=31;n=c['n'];i=sim.plans(sim.current(c,True))
    central=.45*c['z_now']+.55*p.soc.predict(p.estimator_input(c))
    z=np.clip(central[:,None]+(.026+.52*c['quality'][:,None])*ndtri((np.arange(k)+.5)/k),.04,1)
    virtual=p.tab('circuit',z[:,:,None],i[:,None,:],c['temp_public'][:,None,None])*c['h_obs'][:,None,None]/60+p.bias[2]
    m,s=p.forecasts({**c,'k':k,'z_new':z,'h_new':np.broadcast_to(c['h_obs'][:,None],(n,k))})
    delay=sim.DELAY[None,:]+c['doc'][:,None]
    action=sim.terminal(m,s,c['work'],c['deadline'],delay,.065)
    return sim.outcomes(c,action,sim.ACT_COST[None,:]+.05*c['doc'][:,None],delay,truth=np.maximum(virtual,.01),amps=np.broadcast_to(i[:,None,:],(n,k,2)))['cost'].mean(1)
def gates(p):
    lock=json.loads((out('policy')/'lock.json').read_text());key=lock['conditional_challenger']
    tr=num.scenario('TRAIN');dv=num.scenario('DEV');rtr=scorebatch(tr,p).argmin(1);rd=scorebatch(dv,p).argmin(1)
    y=sim.evaluate_actions(dv,p)[0];g={}
    for name in ['legacy',key]:
        legacy=name=='legacy';rich=legacy or key.startswith('r1')
        depth=7 if legacy else int(name.split('d')[1].split('p')[0])
        t=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=25,random_state=34).fit(num.X(tr,rich),rtr)
        le=t.apply(num.X(dv,rich));lab=t.classes_[t.tree_.value[:,0].argmax(1)]
        accept=np.zeros(len(lab),bool)
        for k in np.unique(le):
            sel=le==k;act=lab[k];idx=np.flatnonzero(sel);agr=np.mean(rd[sel]==act)
            z={m:(y[m][idx,0,act].astype(float)-y[m][idx,0,rd[sel]].astype(float)).mean() for m in ['cost','fail','complete']}
            if legacy:accept[k]=sel.sum()>=10 and agr>=.98
            else:accept[k]=sel.sum()>=12 and agr>=float(name.split('p')[1].split('c')[0]) and z['cost']<=float(name.split('c')[1]) and z['fail']<=0 and z['complete']>=0
        g['legacy' if legacy else 'selected']=(t,rich,lab,accept)
    return g
def mathcheck():
    p,*_=predictor();c=scenario(9288247,768);q=prepare(c,p)
    r=original_scores(c,p);s=scores(c,q);err=np.abs(r-s);assert np.max(err)<1e-11
    # In a fully deadline-limited segment, each feasible terminal score and each fixed-plan outcome is affine in 1/work.
    dl=c['work']*.77;c={**c,'deadline':dl}
    low=c['work'];high=low*1.25;middle=2/(1/low+1/high)
    X=[];plans=[]
    for w in [low,middle,high]:
        u={**c,'work':w};sc=scores(u,q);X.append(sc)
        plans.append(sim.terminal(q[0],q[1],w,dl,sim.DELAY[None,:]+c['doc'][:,None],.065))
    same=(plans[0]==plans[2]).all(1);both=np.isclose((X[0]+X[2])/2,X[1],atol=1e-10,rtol=0)
    a=X[0].argmin(1);bv=X[2].argmin(1)
    cert=same.all(1)&(a==bv)
    for f in [.2,.4,.6,.8]:
        mid=1/((1-f)/low+f/high);v=scores({**c,'work':mid},q).argmin(1);assert np.all(v[cert]==a[cert])
    write(dest/'arithmetic.json',dict(roots=len(a),four_scores_checked=r.size,max_abs_error=err.max(),bit_identical=int((r==s).sum()),actions_equal=int((s.argmin(1)==r.argmin(1)).sum()),small_margin_lt_001=int((np.diff(np.sort(r,axis=1),axis=1)[:,0]<.01).sum()),workload_per_action_same_terminal=int(same.sum()),affine_correct=int((same&both).sum()),certified_whole_segment=int(cert.sum()),checked_four_interior_points=int(cert.sum()*4)))
def live():
    p,*_=predictor();g=gates(p);c=scenario(9288181,320);rng=np.random.default_rng(87794);data=[]
    for j in range(320):
        row=num.subset(c,[j])
        for name in rng.permutation(['VoI31','Exact31','legacy','selected','VoI7']):
            st=time.process_time_ns();wt=time.perf_counter_ns();hit=False
            if name in g:
                t,rich,lab,ok=g[name];le=t.apply(num.X(row,rich))[0];hit=bool(ok[le])
                a=int(lab[le]) if hit else int(scores(row,prepare(row,p)).argmin(1)[0])
            elif name=='Exact31':a=int(scores(row,prepare(row,p)).argmin(1)[0])
            else:a=int(num.value(row,p,7 if name=='VoI7' else 31)[0])
            wall=time.perf_counter_ns()-wt;cpu=time.process_time_ns()-st
            data.append(dict(root=j,arm=name,hit=hit,action=a,wall_ms=wall/1e6,cpu_ms=cpu/1e6))
    d=pd.DataFrame(data);output(d,dest/'direct_routing_times.csv.gz')
    summary=d.groupby('arm').agg(cpu_ms=('cpu_ms','mean'),cpu_median=('cpu_ms','median'),wall_ms=('wall_ms','mean'),p50=('wall_ms','median'),p95=('wall_ms',lambda x:x.quantile(.95)),hit=('hit','mean')).reset_index()
    wide=d.pivot(index='root',columns='arm',values='cpu_ms')
    for i,k in enumerate(summary.arm):
        ci=boot((wide[k]-wide.VoI31).to_numpy(),4000);summary.loc[i,['paired_lo_ms','paired_hi_ms']]=ci[[0,3]]
    output(summary,dest/'direct_times.csv')
def cells():
    destb=out('battery');d=pd.read_csv(destb/'new_predictions.csv.gz');m=pd.read_csv(destb/'cell_metrics.csv')
    p=m[m.protocol=='all'].pivot(index='cell',columns='arm',values='mae');res=[]
    for a in ['protocol_routed','physics_residual','clock_plus_PHT','direct_same_features']:
        for b in ['clock_only','clock_plus_PHT','direct_same_features']:
            v=(p[a]-p[b]).to_numpy();ci=boot(v);nz=v[v!=0]
            res.append(dict(arm=a,baseline=b,delta_seconds=v.mean(),relative_pct=100*v.mean()/p[b].mean(),better_cells=int((v<0).sum()),cells=len(v),lo=ci[0],hi=ci[3],sign_p=stats.binomtest(sum(nz<0),len(nz)).pvalue if len(nz) else 1))
    output(pd.DataFrame(res),destb/'cell_paired.csv')
    rows=[]
    for h in [300,600,900,1200,1800]:
        for cell,g in d.groupby('cell'):
            for name in ['clock_only','clock_plus_PHT','direct_same_features','physics_residual','protocol_routed']:
                a=(g[name]>=h).to_numpy();b=(g.clock_only>=h).to_numpy()
                # Explicit failure at threshold when observed T<h; at equality a job can finish.
                f=(g.event & (g.target_s<h)).to_numpy()
                ok=(g.target_s>=h).to_numpy();unknown=~(f|ok)
                diff=a.astype(int)-b.astype(int)
                for outcome,known in [('EOD',f),('completion',ok)]:
                    known_delta=np.mean(diff*known)
                    rows.append(dict(cell=cell,horizon=h,arm=name,outcome=outcome,n=len(g),unknown=int(unknown.sum()),accept=a.mean(),base_accept=b.mean(),lower=known_delta+np.mean(np.minimum(0,diff)*unknown),upper=known_delta+np.mean(np.maximum(0,diff)*unknown)))
    f=pd.DataFrame(rows);output(f,destb/'stop_policy_bounds.csv')
    output(f.groupby(['horizon','arm','outcome']).mean(numeric_only=True).reset_index(),destb/'stop_policy_cell_macro.csv')
if __name__=='__main__':{'math':mathcheck,'timing':live,'cells':cells}[sys.argv[1]]()
