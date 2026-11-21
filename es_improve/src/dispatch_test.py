"""Paired finite resource dispatch with a capped noisy measurement and horizon-aware screening."""
from common_io import *
sys.path.insert(0,str(UP/'es3_run/src'))
import dispatch
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,RBF,WhiteKernel

CHOICES={'open':('no',None),'fixed':('no',1.64485362695),'always_read':('always',1.64485362695),'boundary_read':('boundary',1.64485362695)}
for ask in ['no','boundary']:
    for z in [.65,1.10,1.60,2.05,2.60]:
        CHOICES[f'adaptive_{ask}_{z:.2f}']=(ask,z)
def planner(jobs,draw,rc):
    n=len(jobs);ids=dispatch.OPTIONS[n];d,f=dispatch.arrays(jobs,draw);t=np.arange(n)
    demands=d[:,t,ids];peak=(demands.cumsum(2)-np.r_[0,np.cumsum(rc[:-1])][None,None,:]).max(2)
    cost=f[t,ids].sum(1)+4.2*demands.sum(2).mean(0)
    return lambda q: int(ids[np.argmin(cost+95*np.maximum(0,peak-q).mean(0)),0])
def collect(phase,seed,nasset,kernel,horizons=(1,3,6),choices=None,read_delay=1.05,idle_current=0.):
    active=CHOICES if choices is None else {a:CHOICES[a] for a in choices}
    rng=np.random.default_rng(seed);ans=[];direct=[];cov=.035*np.exp(-(np.subtract.outer(np.arange(6),np.arange(6))/2.8)**2/2)+np.eye(6)*.011
    for h in horizons:
        for root in range(nasset):
            cap=rng.uniform(1.45,2.1);q0=cap*rng.uniform(.45,.95);prior=np.clip(q0+rng.normal(0,.21),0,cap)
            work=rng.uniform(9,29,h);dl=work*rng.uniform(.94,1.62,h);nom=rng.uniform(1.1,2.35,h)
            jobs=np.column_stack([work,dl,nom]);real=rng.multivariate_normal(np.zeros(h),cov[:h,:h]);rc=cap*rng.uniform(.025,.14,h)
            noise=rng.normal(0,.033,h);draws=[];upp=[];solvers=[]
            for j in range(h):
                mu,L=dispatch.posterior(kernel,real[:j],h-j);dr=mu+rng.normal(size=(12,h-j))@L.T;draws.append(dr);upp.append(np.exp(mu[0]+norm.ppf(.98)*L[0,0]))
                w=jobs[j:].copy();normal=planner(w,dr,rc[j:]);w[0,1]=max(0,w[0,1]-read_delay)
                solvers.append([normal,planner(w,dr,rc[j:])])
                if root<2:direct.append(int(normal(prior)!=dispatch.objective(jobs[j:],dr,prior,rc[j:])[0]))
            for arm,(askrule,z) in active.items():
                q=q0;est=prior;unc=.21;cost=0;fail=done=reads=0;last=-99
                for j in range(h):
                    solver=solvers[j];init=solver[0](max(0,est-.65*unc));tar=nom[j]*min(work[j],dl[j])*upp[j]/60
                    can=reads<(1 if h<=3 else 2)
                    ask=can and (askrule=='always' or (askrule=='boundary' and j!=last+1 and (abs(est-tar)<2.1*unc or (init==2 and abs(est-.66*tar)<1.4*unc))))
                    wait_charge=idle_current*min(read_delay,dl[j])/60 if ask else 0.
                    idle_fail=wait_charge>q+1e-9
                    consumed=min(q,wait_charge);q-=consumed;cost+=.2*consumed
                    if ask:est=np.clip(q+noise[j],0,cap);unc=.033;cost+=1.2;reads+=1;last=j
                    avail=max(0,dl[j]-read_delay*ask);p=solver[int(ask)](max(0,est-.65*unc)) if ask else init
                    if z is not None and p!=2:
                        adapt=z if not arm.startswith('adaptive') else np.clip(z+.30*(h-j-1)/5+.35*(.5-est/cap),.1,3.5)
                        for choice in range(p,3):
                            frac=[1,.75,1][choice];demand=min(work[j]/frac,avail)*nom[j]*upp[j]*[1,.66,0][choice]/60
                            if demand<=max(0,est-adapt*unc):p=choice;break
                    dur=min(work[j]/[1,.75,1][p],avail);need=dur*[1,.66,0][p]*nom[j]*np.exp(real[j])/60
                    used=min(q,need);incident=idle_fail or need>q+1e-9
                    progress=min(1,used/need*dur*[1,.75,0][p]/work[j]) if need else 0
                    fail+=incident;done+=(not incident and progress>=1-1e-9);cost+=20*(1-progress)+100*incident+.2*used
                    q=min(cap,max(0,q-used)+rc[j]);est=np.clip(est-used+rc[j],0,cap);unc=min(.30,np.hypot(unc,.045))
                ans.append(dict(phase=phase,horizon=h,asset=root,arm=arm,cost=(cost+4*(q0-q))/h,eod=fail/h,complete=done/h,reads=reads))
        print(phase,h,'assets',nasset,flush=True)
    assert not any(direct)
    return pd.DataFrame(ans)
def make_kernel():
    x=np.arange(6)[:,None];cov=.035*np.exp(-((x-x.T)/2.8)**2/2)+np.eye(6)*.011
    tr=np.random.default_rng(428651).multivariate_normal(np.zeros(6),cov,256)
    gp=GaussianProcessRegressor(kernel=ConstantKernel(.03,(.001,.4))*RBF(2,(.3,8))+WhiteKernel(.01,(.001,.1)),alpha=1e-8,random_state=3).fit(x,tr.T)
    return gp.kernel_

def main():
    kernel=make_kernel()
    dev=collect('cal',1503970,240,kernel);metrics=['cost','eod','complete','reads'];g=dev.groupby(['horizon','arm'])[metrics].mean()
    locks={}
    for h in [1,3,6]:
        a=g.loc[h]
        for name,limit in [('match_fixed',a.loc['fixed','eod']),('risk_0.5pct',.005)]:
            feasible=a[a.eod<=limit+1e-12].sort_values(['complete','cost'],ascending=[False,True])
            locks[f'{h}_{name}']=feasible.index[0] if len(feasible) else 'fixed'
    save(locks,'results/dispatch/selection.json')
    test=collect('test',1503971,600,kernel);out=pd.concat([dev,test]);persist(out,'dispatch/assets.csv.gz')
    persist(out.groupby(['phase','horizon','arm'])[metrics].mean().reset_index(),'dispatch/summary.csv')
    pairs=[]
    for h in [1,3,6]:
        s=test[test.horizon==h]
        for arm in CHOICES:
            for metric in metrics:
                w=s.pivot(index='asset',columns='arm',values=metric);de=w[arm]-w.fixed;ci=bootstrap(de)
                pairs.append(dict(horizon=h,arm=arm,metric=metric,delta=de.mean(),lo=ci[0],hi=ci[3]))
    persist(pd.DataFrame(pairs),'dispatch/paired.csv')
if __name__=='__main__':main()
