"""Typed information acquisition. All posterior draws are independent of the held-out world."""
import numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import beta
import json,time,sys,concurrent.futures,os
HERE=Path(__file__).resolve().parents[1]; OUT=HERE/'out'/'policy';OUT.mkdir(exist_ok=True)
ARMS=['D01fixed','D01adaptive','D02','D03','D04','D05','D06','D07','D07enum']
def generate(h,n,seed,gamma):
 rng=np.random.default_rng(np.random.SeedSequence([seed,h]));axis=np.arange(h);K=.035*np.exp(-((axis[:,None]-axis[None,:])/2.8)**2/2)+np.eye(h)*.011
 cap=rng.uniform(1.45,2.1,n);q=cap*rng.uniform(.45,.95,n);prior=np.clip(q+rng.normal(0,.21,n),0,cap)
 work=rng.uniform(9,29,(n,h));deadline=work*rng.uniform(.94,1.62,(n,h));nom=rng.uniform(1.1,2.35,(n,h));rc=cap[:,None]*rng.uniform(.025,.14,(n,h))
 lin=np.linalg.cholesky(K);a=rng.normal(size=(n,h))@lin.T;b=rng.normal(size=(n,h))@lin.T
 # Orthogonal split preserves identical realized z for every gamma stress.
 z=a; s=gamma*z+np.sqrt(gamma*(1-gamma))*b
 return dict(cap=cap,q=q,prior=prior,work=work,deadline=deadline,nom=nom,rc=rc,z=z,s=s,epsQ=rng.normal(size=(n,h)),epsI=rng.normal(size=(n,h)),rand=rng.random((n,h)),lostQ=rng.random((n,h)),lostI=rng.random((n,h)),K=K)
def kal(mu,P,j,obs,var,take):
 if not take.any():return
 ix=np.where(take)[0];c=P[ix,:,j].copy(); gain=c/np.maximum(1e-12,P[ix,j,j]+var)[:,None]
 mu[ix]+=gain*(obs[ix]-mu[ix,j])[:,None];P[ix]-=gain[:,:,None]*c[:,None,:];P[ix]=(P[ix]+P[ix].transpose(0,2,1))*.5
def actionloss(q,z,work,deadline,amps):
 # last dimension contains posterior draws and likelihood of actual EOD.
 rates=np.array([1.,.75,1.]);util=np.array([1.,.66,0.]);speed=np.array([1.,.75,0.])
 dur=np.minimum(work[...,None]/rates,deadline[...,None]);need=dur*amps[...,None]*util*np.exp(z)[...,None]
 used=np.minimum(np.maximum(0,q)[...,None],need);frac=np.minimum(1,used/np.maximum(need,1e-10)*dur*speed/work[...,None])
 fail=need>np.maximum(0,q)[...,None]+1e-9
 return 20*(1-frac)+100*fail+4.2*used,frac,fail,used
def choice(qmu,qv,zmu,zv,work,dl,amp,draw,safe,kappa):
 # broadcast shape (asset, sample-measurement); a separate axis holds posterior uncertainty.
 e1,e2=draw; q=qmu[...,None]+np.sqrt(np.maximum(qv,0))[...,None]*e1;z=zmu[...,None]+np.sqrt(np.maximum(zv,0))[...,None]*e2
 co,_,_,_=actionloss(q,z,work[...,None],dl[...,None],amp[...,None]);c=co.mean(axis=-2)
 if safe:
  dur=np.minimum(work[...,None]/np.array([1,.75,1]),dl[...,None]);risk=dur*amp[...,None]*np.exp(zmu[...,None]+2.054*np.sqrt(np.maximum(0,zv))[...,None])*np.array([1,.66,0])/60
  # amp in this function is already Ah/min per unit intensity. Cancel the duplicated unit conversion.
  risk*=60
  c=np.where((risk<=np.maximum(0,qmu-kappa*np.sqrt(np.maximum(qv,0)))[...,None])|(np.arange(3)==2),c,1e5+c)
 a=np.argmin(c,axis=-1);return a,np.take_along_axis(c,a[...,None],axis=-1)[...,0]
def enumchoice(qmu,qv,zmu,zv,work,dl,amp,draw,safe,kappa):
 # Independent scalar-action enumeration of the continuous Monte Carlo decision.
 losses=[];q=qmu[...,None]+np.sqrt(np.maximum(qv,0))[...,None]*draw[0];z=zmu[...,None]+np.sqrt(np.maximum(zv,0))[...,None]*draw[1]
 for a,(rate,mult) in enumerate(((1.,1.),(.75,.66),(1.,0.))):
  dur=np.minimum(work/rate,dl);need=(dur*amp*mult)[...,None]*np.exp(z);use=np.minimum(np.maximum(q,0),need)
  progress=np.minimum(1,use/np.maximum(need,1e-10)*dur[...,None]*(rate if a<2 else 0)/work[...,None]);value=(20*(1-progress)+100*(need>np.maximum(q,0)+1e-9)+4.2*use).mean(-1)
  risk=dur*amp*mult*np.exp(zmu+2.054*np.sqrt(np.maximum(0,zv)));value+=1e5*((risk>np.maximum(0,qmu-kappa*np.sqrt(np.maximum(0,qv))))&(a!=2)&safe);losses.append(value)
 allv=np.stack(losses,-1);ix=np.argmin(allv,-1);return ix,np.take_along_axis(allv,ix[...,None],-1)[...,0]
def policy(h,n,seed,cfg,arms,phase,save_jobs=False,drawcount=32):
 ds=generate(h,n,seed,cfg['gamma']);K=ds['K'];g=cfg['gamma'];cov=np.block([[K,g*K],[g*K,g*K]])
 rg=np.random.default_rng(np.random.SeedSequence([seed,h,938]))
 S=drawcount;ez=rg.normal(size=(h,4,min(32,S)));ez=np.concatenate([ez,rg.normal(size=(h,4,S-32))],axis=-1) if S>32 else ez;outs=[];actions=[];shadow=None
 for arm in dict.fromkeys(['D01fixed',*arms]):
  choose=enumchoice if arm=='D07enum' else choice
  q=ds['q'].copy();est=ds['prior'].copy();var=np.full(n,.21**2);mu=np.zeros((n,2*h));P=np.broadcast_to(cov,(n,2*h,2*h)).copy()
  total=np.zeros(n);failed=np.zeros(n);done=np.zeros(n);tokens=np.zeros(n,int);qa=tokens.copy();ia=tokens.copy();prev=np.full(n,-9);slots=np.zeros((n,h),bool);count_bound=np.zeros(n,int)
  for j in range(h):
   w=ds['work'][:,j];dl=ds['deadline'][:,j];amp=ds['nom'][:,j]/60;rem=(1 if h<=3 else 2)-tokens
   typ=np.zeros(n,int);dt=cfg['delay'];idle=cfg['idle'];fee=cfg['fee'];sq=.033*cfg['noise'];si=.15*cfg['noise']
   zmu=mu[:,j].copy();zv=P[:,j,j].copy();sm=mu[:,h+j].copy();sv=P[:,h+j,h+j].copy();covzs=P[:,j,h+j].copy()
   k=np.full(n,1.64485362695) if arm=='D01fixed' else np.clip(.65+.30*(h-j-1)/5+.35*(.5-est/ds['cap']),.1,3.5)
   draw=ez[j,:2];init,cr=choose(est,var,zmu,zv,w,dl,amp,draw,True,k)
   if arm=='D01fixed':
    tar=amp*np.minimum(w,dl)*np.exp(zmu+2.054*np.sqrt(zv));cand=(prev!=j-1)&(count_bound<(1 if h<=3 else 2))&((abs(est-tar)<2.1*np.sqrt(var))|((init==2)&(abs(est-.66*tar)<1.4*np.sqrt(var))))
    prev[cand]=j;slots[:,j]=cand;count_bound+=cand
   else:slots[:,j]=shadow[:,j]
   eligible=slots[:,j]&(rem>0); active=eligible if arm not in ['D07','D07enum'] else rem>0
   if arm=='D02':typ[eligible]=1
   if arm=='D03':typ[eligible]=2
   if arm=='D04':typ[eligible]=np.where(ds['rand'][eligible,j]<.5,1,2)
   if arm=='D06':typ[eligible&(rem>=2)]=3
   if arm in ['D05','D07','D07enum']:
    ix=np.flatnonzero(active)
    if len(ix):
     values=[cr[ix]];types=[1,2] if arm=='D05' else [1,2,3]
     for t in types:
      nq=int(t in [1,3]);ni=int(t in [2,3]);nt=nq+ni
      av=np.maximum(0,dl[ix]-nt*dt);wait=idle*np.minimum(dl[ix],nt*dt)/60;qm=np.maximum(0,est[ix]-wait);qv=var[ix]
      pq=qv*sq**2/(qv+sq**2) if nq else qv
      pz=np.maximum(0,zv[ix]-covzs[ix]**2/np.maximum(1e-12,sv[ix]+si**2)) if ni else zv[ix]
      qpost=qm[:,None]+np.sqrt(np.maximum(0,qv-pq))[:,None]*ez[j,2];zpost=zmu[ix,None]+np.sqrt(np.maximum(0,zv[ix]-pz))[:,None]*ez[j,3]
      _,best=choose(qpost,pq[:,None],zpost,pz[:,None],w[ix,None],av[:,None],amp[ix,None],draw,True,k[ix,None])
      val=best.mean(axis=1)+nt*fee+4.2*wait
      if cfg['lost']:
       _,unseen=choose(qm,qv,zmu[ix],zv[ix],w[ix],av,amp[ix],draw,True,k[ix]);val=(1-cfg['lost'])*val+cfg['lost']*(unseen+nt*fee+4.2*wait)
      values.append(np.where(rem[ix]>=nt,val,np.inf))
     vals=np.stack(values,axis=1);typ[ix]=1+np.argmin(vals[:,1:],axis=1) if arm=='D05' else np.argmin(vals,axis=1)
   nq=np.isin(typ,[1,3]);ni=np.isin(typ,[2,3]);nt=nq.astype(int)+ni.astype(int);wait=idle*np.minimum(dl,nt*dt)/60
   lostq=nq&(ds['lostQ'][:,j]<cfg['lost']);losti=ni&(ds['lostI'][:,j]<cfg['lost'])
   q0=q.copy();cons=np.minimum(q,wait);stop=wait>q+1e-9;q-=cons;est=np.maximum(0,est-cons);total+=nt*fee+.2*cons
   # For a two-query slot Q is purchased first. Propagate that observation through the second wait.
   firstwait=idle*np.minimum(dl,dt)/60;obsq=np.minimum(ds['cap'],np.maximum(0,q0-firstwait+sq*ds['epsQ'][:,j]));obsq=np.maximum(0,obsq-np.maximum(0,wait-firstwait))
   upd=nq&~lostq;gain=var/(var+sq**2);est[upd]=np.clip(est[upd]+gain[upd]*(obsq[upd]-est[upd]),0,ds['cap'][upd]);var[upd]*=(1-gain[upd])
   kal(mu,P,j+h,ds['s'][:,j]+si*ds['epsI'][:,j],si**2,ni&~losti)
   avail=np.maximum(0,dl-nt*dt);act,_=choose(est,var,mu[:,j],P[:,j,j],w,avail,amp,draw,True,k)
   co,pr,fa,us=actionloss(q,ds['z'][:,j],w,avail,amp);ix=np.arange(n);used=us[ix,act];comp=(pr[ix,act]>=1-1e-9)&~stop&~fa[ix,act];incident=fa[ix,act]|stop
   total+=20*(1-pr[ix,act])+100*incident+.2*used;failed+=incident;done+=comp;tokens+=nt;qa+=nq;ia+=ni
   if save_jobs:
    actions.append(pd.DataFrame(dict(phase=phase,h=h,asset=ix,job=j,arm=arm,slot=slots[:,j],query=typ,action=act,wait=nt*dt,fee=nt*fee,complete=comp,eod=incident,available_Q_mean=est,available_Q_sd=np.sqrt(var),available_log_load_mean=mu[:,j],available_log_load_sd=np.sqrt(np.maximum(0,P[:,j,j])))))
   # A completed, positive-current execution reveals the just-served load. A skipped job gives no realized future load.
   kal(mu,P,j,ds['z'][:,j],1e-9,(act!=2)&(used>0))
   q=np.clip(q-used+ds['rc'][:,j],0,ds['cap']);est=np.clip(est-used+ds['rc'][:,j],0,ds['cap']);var=np.minimum(.30**2,var+.045**2)
  if arm=='D01fixed':shadow=slots.copy()
  assert (tokens<=(1 if h<=3 else 2)).all()
  if arm in arms:outs.append(pd.DataFrame(dict(phase=phase,h=h,asset=np.arange(n),arm=arm,cost=(total+4*(ds['q']-q))/h,complete=done/h,eod=failed/h,reads=tokens,Qreads=qa,Ireads=ia)))
 return pd.concat(outs,ignore_index=True),pd.concat(actions,ignore_index=True) if actions else None
DEFAULT=dict(gamma=.5,noise=1.,delay=1.05,idle=0.,fee=1.2,lost=0.)
def task(param):
 phase,h,n,seed,name,over=param;cfg={**DEFAULT,**over}
 arms=list(ARMS) if phase!='stress' else ['D01fixed','D02','D04','D05','D07']
 if h!=6 and 'D06' in arms:arms.remove('D06')
 a,j=policy(h,n,seed,cfg,arms,phase,phase=='test')
 if 'D07enum' in arms:
  a1=a[a.arm=='D07'].cost.to_numpy();a2=a[a.arm=='D07enum'].cost.to_numpy();assert np.array_equal(a1,a2)
 a.assign(condition=name).to_csv(OUT/f'assets_{phase}_{h}_{name}.csv.gz',index=False)
 if j is not None:j.to_csv(OUT/f'jobs_{h}.csv.gz',index=False)
 print(phase,h,name,flush=True)
def main():
 tasks=[(ph,h,n,s,'base',{}) for ph,n,s in [('dev',240,271001),('test',600,271002)] for h in [1,3,6]]
 stress=[(f'd{de}_i{cu}',dict(delay=de,idle=cu)) for de in [.5,1.05,3.] for cu in [0.,.3,1.]]
 for k,vs in [('noise',[.5,2.]),('fee',[.6,2.4]),('lost',[.3]),('gamma',[0.,.9])]:stress += [(k+str(v),{k:v}) for v in vs]
 stress += [('joint',dict(delay=3.,idle=1.,noise=2.,fee=2.4,lost=.3,gamma=0.))]
 tasks += [('stress',6,360,271003,n,o) for n,o in stress]
 with concurrent.futures.ProcessPoolExecutor(2) as ex:list(ex.map(task,tasks))
if __name__=='__main__':main()
