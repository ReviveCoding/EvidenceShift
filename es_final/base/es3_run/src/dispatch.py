"""Connected-asset dispatch under correlated load, with finite integer and MILP solvers."""
from itertools import product
import numpy as np, pandas as pd
from scipy.optimize import milp,Bounds,LinearConstraint
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,RBF,WhiteKernel
from study import SPEC,OUT,write
PAR=SPEC['extra_panels']['G']; ARM=['greedy','rolling_mean','rolling_GP','cached_measure','VoI_lookahead']
PRICE=4.;PENALTY=95.; OPTIONS={h:np.array(list(product(range(3),repeat=h)),dtype=int) for h in range(1,7)}
def posterior(kernel,past,h):
    start=len(past);q=np.arange(start,start+h)[:,None]
    C=kernel(q);mu=np.zeros(h)
    if start:
        x=np.arange(start)[:,None];cross=kernel(q,x)
        w=np.linalg.solve(kernel(x)+np.eye(start)*1e-8,cross.T)
        mu=w.T@past;C=C-cross@w
    return mu,np.linalg.cholesky(C+np.eye(h)*1e-9)
def arrays(jobs,scenarios):
    work,deadline,nom=jobs.T
    rate=np.array([1.,.75,1.]);need=work[:,None]/rate
    duration=np.minimum(need,deadline[:,None]);duration[:,2]=0
    done=np.minimum(1,duration*rate/np.maximum(work[:,None],1e-10))
    demand=np.exp(scenarios)[:,:,None]*nom[None,:,None]*np.array([1.,.66,0.])*duration[None,:,:]/60
    fixed=20*(1-done)
    return demand,fixed
def objective(jobs,draws,charge,recharge):
    S,h=draws.shape;v=OPTIONS[h];d,f=arrays(jobs,draws);t=np.arange(h);dem=d[:,t,v];total=dem.sum(2)
    # The largest cumulative deficit is the reserve shortfall required to fund the entire schedule.
    peak=np.maximum(0,(dem.cumsum(2)-np.r_[0,np.cumsum(recharge[:-1])][None,None,:]-charge).max(2))
    costs=f[t,v].sum(1)+((PRICE+.2)*total+PENALTY*peak).mean(0)
    j=int(costs.argmin());return int(v[j,0]),float(costs[j]),v[j]
def crosscheck(jobs,draws,charge,recharge):
    S,h=draws.shape;d,f=arrays(jobs,draws);n=h*3;N=n+S
    coef=np.r_[(f+(PRICE+.2)*d.mean(0)).ravel(),np.full(S,PENALTY/S)]
    cons=[];low=[];high=[]
    for t in range(h):
        row=np.zeros(N);row[3*t:3*t+3]=1;cons.append(row);low.append(1);high.append(1)
    for s in range(S):
        for t in range(h):
            row=np.zeros(N);row[:3*(t+1)]=d[s,:t+1].ravel();row[n+s]=-1;cons.append(row);low.append(-np.inf);high.append(charge+sum(recharge[:t]))
    sol=milp(coef,integrality=np.r_[np.ones(n),np.zeros(S)],bounds=Bounds(np.zeros(N),np.r_[np.ones(n),np.full(S,np.inf)]),constraints=LinearConstraint(np.array(cons),low,high))
    assert sol.success
    return sol.fun
def main():
    rng=np.random.default_rng(PAR['seed']);times=np.arange(6)[:,None]
    def truth_cov():return .035*np.exp(-((times-times.T)/2.8)**2/2)+np.eye(6)*.011
    training=rng.multivariate_normal(np.zeros(6),truth_cov(),256)
    kernel=ConstantKernel(.03,(.001,.4))*RBF(2,(.3,8))+WhiteKernel(.01,(.001,.1))
    gp=GaussianProcessRegressor(kernel=kernel,alpha=1e-8,normalize_y=False,random_state=3).fit(times,training.T)
    rows=[];checks=[];gp_eval=[]
    for h in PAR['horizons']:
        for root in range(PAR['assets_per_horizon']):
            cap=rng.uniform(1.45,2.1);q0=cap*rng.uniform(.45,.95);prior=np.clip(q0+rng.normal(0,.21),0,cap)
            work=rng.uniform(9,29,h);dead=work*rng.uniform(.94,1.62,h);nom=rng.uniform(1.1,2.35,h)
            hist=rng.multivariate_normal(np.zeros(h),truth_cov()[:h,:h])
            recharge=cap*rng.uniform(.025,.14,h);sense=rng.normal(0,.033,h)
            stock=rng.normal(size=(h,12,6));std_stock=np.array([-.96,0,.96]);jobs=np.column_stack([work,dead,nom])
            GP=[];mu_hist=[]
            for j in range(h):
                mu,chol=posterior(gp.kernel_,hist[:j],h-j);sims=mu+stock[j,:,:h-j]@chol.T
                GP.append(sims);mu_hist.append(mu);gp_eval.append(dict(horizon=h,asset=root,step=j,actual=hist[j],mean=mu[0],sd=chol[0,0]))
            if root<4:
                obj=objective(jobs,GP[0],prior,recharge)[1];mip=crosscheck(jobs,GP[0],prior,recharge)
                checks.append(dict(horizon=h,asset=root,enumeration=obj,HiGHS=mip,abs_error=abs(obj-mip)));assert abs(obj-mip)<1e-5
            for arm in ARM:
                q=q0;est=prior;unc=.21;meas=0;loss=done_total=used=fail=0.;cap_meas=1 if h<=3 else 2;last_measure=-99
                for j in range(h):
                    stop=j+1 if arm=='greedy' else h
                    ds=mu_hist[j][None,:stop-j] if arm in ['greedy','rolling_mean'] else GP[j][:,:stop-j]
                    rest=jobs[j:stop];rc=recharge[j:stop];ask=False
                    safety=.65*unc
                    if arm in ['cached_measure','VoI_lookahead'] and meas<cap_meas:
                        target=nom[j]*min(work[j],dead[j])/60
                        if arm=='cached_measure':ask=abs(est-target)<1.8*unc and j-last_measure>=2
                        else:
                            # Expected savings from revising a fixed schedule after a possible measurement.
                            _,_,fixed=objective(rest,ds,max(0,est-safety),rc);savings=[]
                            dem,f=arrays(rest,ds);dd=dem[:,np.arange(len(rest)),fixed]
                            for z in std_stock:
                                caphat=max(0,est+unc*z);peak=np.maximum(0,(dd.cumsum(1)-np.r_[0,np.cumsum(rc[:-1])]-caphat).max(1))
                                fixed_loss=f[np.arange(len(rest)),fixed].sum()+((PRICE+.2)*dd.sum(1)+PENALTY*peak).mean()
                                savings.append(fixed_loss-objective(rest,ds,caphat,rc)[1])
                            ask=np.mean(savings)>1.2
                    if ask:meas+=1;est=np.clip(q+sense[j],0,cap);unc=.033;loss+=1.2;last_measure=j
                    plan=objective(rest,ds,max(0,est-.65*unc),rc)[0]
                    duration=min(work[j]/[1.,.75,1.][plan],max(0,dead[j]-(1.05 if ask else 0)))
                    rate=[1.,.75,0.][plan];amp=nom[j]*np.exp(hist[j])*[1.,.66,0.][plan]
                    demand=amp*duration/60;energy=min(q,demand);incident=demand>q+1e-9
                    time_actual=duration*energy/demand if demand>0 else 0
                    progress=min(1.,time_actual*rate/work[j]);done_total+=progress>=1-1e-9
                    loss+=20*(1-progress)+100*incident+.2*energy;used+=energy;fail+=incident
                    q=min(cap,max(0,q-energy)+recharge[j]);est=np.clip(est-energy+recharge[j],0,cap);unc=min(.30,np.hypot(unc,.045))
                total=loss+PRICE*(q0-q)
                rows.append(dict(horizon=h,asset=root,arm=arm,loss=total,per_job=total/h,completion=done_total/h,EOD=fail/h,measurements=meas,initial_Ah=q0,terminal_Ah=q,used_Ah=used,terminal_charge_value=PRICE*(q0-q)))
    df=pd.DataFrame(rows);df.to_csv(OUT/'dispatch_assets.csv.gz',index=False)
    met=df.groupby(['horizon','arm']).agg(assets=('asset','size'),cost_per_job=('per_job','mean'),completion=('completion','mean'),eod=('EOD','mean'),measurements=('measurements','mean'),terminal_Ah=('terminal_Ah','mean')).reset_index();met.to_csv(OUT/'dispatch_metrics.csv',index=False)
    diff=[]
    for h,group in df.groupby('horizon'):
        w=group.pivot(index='asset',columns='arm',values='per_job')
        for a,b in [('rolling_mean','greedy'),('rolling_GP','rolling_mean'),('cached_measure','rolling_GP'),('VoI_lookahead','cached_measure'),('VoI_lookahead','rolling_GP')]:
            delta=(w[a]-w[b]).to_numpy();s=np.random.default_rng(843).choice(delta,(3000,len(delta))).mean(1)
            diff.append(dict(horizon=h,arm=a,reference=b,delta=delta.mean(),low=np.quantile(s,.025),high=np.quantile(s,.975)))
    pd.DataFrame(diff).to_csv(OUT/'dispatch_pairs.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'dispatch_MILP_checks.csv',index=False)
    d=pd.DataFrame(gp_eval);write(OUT/'dispatch_fit.json',dict(kernel=str(gp.kernel_),independent_training_histories=256,test_assets=720,GP_draws=12,forecast_rmse=float(np.sqrt(((d.actual-d['mean'])**2).mean())),milp_crosschecks=len(checks),max_abs_difference=max(k['abs_error'] for k in checks)))
    print('complete',len(rows),flush=True)
if __name__=='__main__':main()
