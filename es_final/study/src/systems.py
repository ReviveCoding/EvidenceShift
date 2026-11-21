from paths_es import *
from voi_kernel import prepare,scores,exact
from policy import boot
from scipy.special import ndtri
import time
dest=out('systems')
def grouped(c,q):
    """Group virtual outcomes by selected plan, then use strict failure index and prefix sums."""
    mm,sd,truth,amps=q
    n,k=truth.shape[:2];delay=sim.DELAY[None,:]+c['doc'][:,None];cost=sim.ACT_COST[None,:]+.05*c['doc'][:,None]
    terminal=sim.terminal(mm,sd,c['work'],c['deadline'],delay,sim.CFG['terminal_per_plan_risk'])
    total=cost.copy()
    for i in range(n):
        for a in range(4):
            loss=20.*sum(terminal[i,:,a]==2)
            for b,rate in enumerate([1.,.75]):
                ix=terminal[i,:,a]==b
                if not ix.any():continue
                ts=np.sort(truth[i,ix,b]);needs=c['work'][i]/rate
                h=min(needs,max(0,c['deadline'][i]-delay[i,a]/60))
                j=np.searchsorted(ts,h,side='left');run=ts[:j].sum()+(len(ts)-j)*h
                loss+=(.2*amps[i,0,b]/60-20/needs)*run+20*len(ts)+100*j
            total[i,a]+=loss/k
    return total
def material_key(c):
    d=hashlib.blake2b(digest_size=12)
    for name in ['raw','scale','doc','version','z_now','v','h_obs','temp_public','quality','old_i','cache','age']:
        d.update(np.ascontiguousarray(c[name]).tobytes())
    return d.digest()
def plateau(c):return float(c['deadline'][0])>=float(c['work'][0])/.75+(sim.DELAY.max()+int(c['doc'][0]))/60
def edit_roots(roots):
    visits=[]
    for j in range(roots['n']):
        raw=num.subset(roots,[j]);w=float(raw['work'][0])
        for k in range(6):
            c=dict(raw);c['work']=np.array([w*(1. if k<3 else 1.06)])
            c['deadline']=np.array([w*(1.5+.03*k if j%3!=1 else 1.01+.008*k)])
            if (k>=4 and j%4==0):c['z_now']=np.maximum(.04,raw['z_now']-.07)
            if k==5 and j%4==1:c['version']=np.array(['next-release'])
            visits.append(c)
    return visits
def run():
    p,*_=predictor();roots=scenario(9286701,144);vs=edit_roots(roots)
    arms=['original','exact','exact_grouped','dependency','certificate','rent2','always_reuse_unsafe']
    rows=[];checks=[];rng=np.random.default_rng(377);mem={}
    for j,c in enumerate(vs):
        if j%6==0:mem={}
        for name in rng.permutation(arms):
            prev=mem.get(name);start=time.process_time_ns();wall=time.perf_counter_ns();path='cold';commit=None;entry=None;s=None;a=None
            if name=='original':a=int(num.value(c,p,31)[0])
            elif name in ['exact','exact_grouped']:
                q=prepare(c,p);s=grouped(c,q) if name=='exact_grouped' else scores(c,q);a=int(s.argmin(1)[0])
            else:
                key=material_key(c);compatible=prev is not None and prev['key']==key
                if name=='always_reuse_unsafe' and prev is not None:
                    a=prev['action'];path='blind_reuse';entry=prev
                elif compatible and name in ['certificate','rent2'] and prev['admit'] and prev['plateau'] and plateau(c) and prev['work']==c['work'][0]:
                    a=prev['action'];path='proved_plateau';s=prev['scores'];entry={**prev,'plateau':True}
                else:
                    count=prev['count']+1 if compatible else 1
                    if compatible and prev['admit']:
                        q=prev['q'];path='rescore'
                    else:
                        q=prepare(c,p);path='rebuild' if prev else 'cold'
                    s=scores(c,q);a=int(s.argmin(1)[0])
                    admit=name!='rent2' or count>=2
                    entry=dict(key=key,action=a,q=q if admit else None,count=count,admit=admit,plateau=plateau(c),work=float(c['work'][0]),scores=s)
                mem[name]=entry
            wn=time.perf_counter_ns()-wall;cn=time.process_time_ns()-start
            rows.append(dict(session=j//6,edit=j%6,arm=name,path=path,action=a,cpu_ns=cn,wall_ns=wn))
            if s is not None and name in ['exact','exact_grouped']:checks.append((j,name,s[0].copy()))
    d=pd.DataFrame(rows);ref=d[d.arm=='original'].set_index(['session','edit']).action
    d['disagree']=[int(a!=ref.loc[(s,e)]) for s,e,a in zip(d.session,d.edit,d.action)]
    output(d,dest/'cache_trace.csv.gz')
    output(d.groupby('arm').agg(calls=('cpu_ns','size'),mean_cpu_ms=('cpu_ns',lambda x:x.mean()/1e6),p50_ms=('wall_ns',lambda x:x.median()/1e6),p95_ms=('wall_ns',lambda x:x.quantile(.95)/1e6),disagree=('disagree','sum')).reset_index(),dest/'cache_metrics.csv')
    output(d.groupby(['arm','path']).size().rename('count').reset_index(),dest/'cache_paths.csv')
    tr={};[tr.setdefault(j,{}).update({name:s}) for j,name,s in checks]
    err=max(np.max(np.abs(v['exact']-v['exact_grouped'])) for v in tr.values())
    assert not d[(~d.arm.isin(['exact_grouped','always_reuse_unsafe']))].disagree.any()
    diffs=[]
    for arm in arms:
        gp=d.pivot_table(index='session',columns='arm',values='cpu_ns',aggfunc='mean')
        delta=(gp[arm]-gp.original).to_numpy()/1e6
        diffs.append(dict(arm=arm,paired_delta_ms=delta.mean(),lo95=boot(delta,4000)[0],hi95=boot(delta,4000)[3]))
    output(pd.DataFrame(diffs),dest/'cache_paired.csv')
    # Test common changes vs separate interval bounds on a finite, ordered nuisance grid.
    base=scenario(9286799,1600);list_s=[]
    from voi_kernel import scorebatch
    for shift in [-.04,-.02,0,.02,.04]:
        cx={**base,'z_now':np.clip(base['z_now']+shift,.04,1.)};list_s.append(scorebatch(cx,p))
    all_s=np.stack(list_s);s0=all_s[2];ai=s0.argmin(1);ix=np.arange(len(ai));delta=all_s-s0
    dmag=np.abs(delta).max(0);sep=(s0-s0[ix,ai,None])-(dmag+dmag[ix,ai,None]);joint=(all_s-all_s[:,ix,ai][:,:,None]).min(0)
    sep[ix,ai]=np.inf;joint[ix,ai]=np.inf;real=(all_s.argmin(-1)==ai).all(0)
    flags=pd.DataFrame(dict(root=ix,separate=sep.min(1)>1e-10,shared=joint.min(1)>1e-10,actually_same=real))
    output(flags,dest/'nuisance_certificates.csv.gz');write(dest/'arithmetic.json',dict(grouped_max_abs=float(err),grouped_mismatches=int(d[d.arm=='exact_grouped'].disagree.sum()),grid_only=True,finite_shared=int(flags.shared.sum()),finite_separate=int(flags.separate.sum()),same=int(real.sum()),incorrect_separate=int((flags.separate&~real).sum()),incorrect_shared=int((flags.shared&~real).sum())))
def queue():
    from scipy.stats import norm
    t=pd.read_csv(out('policy')/'final_timing.csv')
    w=t.pivot(index='root',columns='method',values='wall_ns')/1e6
    rows=[];rng=np.random.default_rng(9286054)
    for util in [.45,.78,1.02]:
        for s in range(64):
            ids=rng.integers(len(w),size=180);arr=np.cumsum(rng.exponential(w.VoI31.mean()/util,180));tol=rng.choice([5.,10.,20.],180)
            for idx,name in enumerate(['VoI31','Exact31','VoI7','Exact7']):
                durations=w[name].to_numpy()[ids];end=0.;response=[]
                for a,d in zip(arr,durations):
                    end=max(a,end)+d;response.append(end-a)
                v=np.array(response);rows.append(dict(util=util,stream=s,arm=name,mean_ms=v.mean(),p95_ms=np.quantile(v,.95),miss=(v>tol).mean(),service_ms=durations.mean()))
    df=pd.DataFrame(rows);output(df,dest/'queue_streams.csv.gz');output(df.groupby(['util','arm']).mean(numeric_only=True).drop(columns='stream').reset_index(),dest/'queue_metrics.csv')
if __name__=='__main__':{'cache':run,'queue':queue}[sys.argv[1]]()
