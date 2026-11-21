"""Fresh asset test of a conservative first-action risk screen."""
import json
import numpy as np,pandas as pd
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,RBF,WhiteKernel
from study import OUT,HOME,write,sha
from dispatch import objective,posterior,PRICE
F=OUT/'followup';F.mkdir(exist_ok=True)
def main():
    plan=json.loads((HOME/'config/followup.json').read_text())['dispatch']
    assert sha(HOME/'config/followup.json')==json.loads((HOME/'config/followup_lock.json').read_text())['sha256']
    axis=np.arange(6)[:,None];cov=.035*np.exp(-((axis-axis.T)/2.8)**2/2)+np.eye(6)*.011
    tr=np.random.default_rng(428651).multivariate_normal(np.zeros(6),cov,256)
    gp=GaussianProcessRegressor(kernel=ConstantKernel(.03,(.001,.4))*RBF(2,(.3,8))+WhiteKernel(.01,(.001,.1)),alpha=1e-8,random_state=3).fit(axis,tr.T)
    rng=np.random.default_rng(plan['fresh_seed']);rows=[]
    for h in plan['horizons']:
        for root in range(plan['assets_per_horizon']):
            cap=rng.uniform(1.45,2.1);q0=cap*rng.uniform(.45,.95);prior=np.clip(q0+rng.normal(0,.21),0,cap)
            work=rng.uniform(9,29,h);dl=work*rng.uniform(.94,1.62,h);nom=rng.uniform(1.1,2.35,h)
            jobs=np.column_stack([work,dl,nom]);hist=rng.multivariate_normal(np.zeros(h),cov[:h,:h]);rc=cap*rng.uniform(.025,.14,h)
            draws=[];upper=[]
            for j in range(h):
                mu,L=posterior(gp.kernel_,hist[:j],h-j);draws.append(mu+rng.normal(size=(12,h-j))@L.T)
                upper.append(np.exp(mu[0]+norm.ppf(.98)*L[0,0]))
            for screen in [False,True]:
                q=q0;est=prior;unc=.21;cost=0.;fails=comp=changed=0
                for j in range(h):
                    initial=objective(jobs[j:],draws[j],max(0.,est-.65*unc),rc[j:])[0];planj=initial
                    if screen and planj!=2:
                        for candidate in ([0,1,2] if planj==0 else [1,2]):
                            duration=min(work[j]/[1.,.75,1.][candidate],dl[j])
                            want=duration*nom[j]*upper[j]*[1.,.66,0.][candidate]/60
                            if want<=max(0.,est-norm.ppf(.95)*unc):
                                planj=candidate;break
                    changed+=int(planj!=initial);dur=min(work[j]/[1.,.75,1.][planj],dl[j])
                    amp=nom[j]*np.exp(hist[j])*[1.,.66,0.][planj];need=dur*amp/60;use=min(q,need)
                    done=0 if need==0 else min(1.,(use/need)*dur*[1.,.75,0.][planj]/work[j]);fail=need>q+1e-9
                    cost+=20*(1-done)+100*fail+.2*use;comp+=done>=1-1e-9;fails+=fail
                    q=min(cap,max(0,q-use)+rc[j]);est=np.clip(est-use+rc[j],0,cap);unc=min(.30,np.hypot(unc,.045))
                rows.append(dict(asset=root,horizon=h,screen=screen,cost_per_job=(cost+PRICE*(q0-q))/h,complete=comp/h,EOD=fails/h,changed=changed/h))
    d=pd.DataFrame(rows);d.to_csv(F/'screen_assets.csv.gz',index=False)
    d.groupby(['horizon','screen']).agg(n=('asset','size'),cost=('cost_per_job','mean'),completion=('complete','mean'),EOD=('EOD','mean'),changed=('changed','mean')).to_csv(F/'screen_metrics.csv')
    comparisons=[]
    for h,g in d.groupby('horizon'):
        for m in ['cost_per_job','complete','EOD']:
            w=g.pivot(index='asset',columns='screen',values=m);delta=(w[True]-w[False]).to_numpy()
            bs=np.random.default_rng(645).choice(delta,(4000,len(delta))).mean(1)
            comparisons.append(dict(horizon=h,metric=m,delta=delta.mean(),low=np.quantile(bs,.025),high=np.quantile(bs,.975)))
    pd.DataFrame(comparisons).to_csv(F/'screen_contrasts.csv',index=False);print('complete',len(rows),flush=True)
if __name__=='__main__':main()
