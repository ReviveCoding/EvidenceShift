"""Paired counterfactual battery operations with independent latent outcomes and public observations."""
import json
import numpy as np
from scipy.special import ndtr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from common import ROOT, RESULT
from grid import Tables
CFG=json.loads((ROOT/'config/protocol.json').read_text())
ACT_COST=np.array(CFG['cost_action'])
DELAY=np.array(CFG['delay_s'])
def gbdt(seed=17,loss='squared_error'):
    return HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=1.,
        early_stopping=False,random_state=seed,loss=loss)
def read_scales():
    return np.array(json.loads((RESULT/'real_sources.json').read_text())['train_capacity_ah_quantiles'])
def plans(i):return np.stack([i,.72*i],axis=-1)
def r3(x):return x[:,None,None]
def expand(x,k):return np.broadcast_to(x[:,None,:],(len(x),k,2))
def make(split):
    rng=np.random.default_rng(CFG['seeds'][split]);n=CFG['n'][split];k=CFG['futures'][split]
    cat=rng.choice(4,n,p=CFG['mixture']); numeric=np.isin(cat,[1,3]); needdoc=np.isin(cat,[2,3])
    latent_z=rng.uniform(.34,.98,n)
    h=np.interp(rng.random(n),[0,.25,.5,.75,1],read_scales())/2
    h=np.clip(h,.48,1.12)
    temp=rng.uniform(16,30,n)+numeric*rng.choice([-1,1],n)*rng.uniform(3,7,n)
    old_i=rng.uniform(1.25,2.3,n)
    change=rng.random(n)<.57
    new_i=np.clip(old_i+change*rng.normal(0,.38,n)+numeric*rng.uniform(.25,.75,n),.95,3.5)
    # The training stress recipe uses moderate individual shifts. Held-out combinations
    # combine larger shifts with high uncertainty; templates and random roots are disjoint.
    if split=='TRAIN':new_i=np.where(numeric,np.minimum(new_i,2.55),new_i)
    bad=(rng.random(n)<np.where(numeric,.55,.20))
    sig=np.where(bad,.12,.036)*(1.12 if split!='TRAIN' else 1)
    quality=np.clip(sig*rng.uniform(.85,1.15,n),.01,.20)
    age=rng.uniform(0,75,n)
    z_old=np.clip(latent_z+rng.normal(0,.045+.0011*age)+.0010*age,.04,1)
    z_now=np.clip(latent_z+rng.normal(0,sig),.04,1)
    h_obs=np.clip(h+rng.normal(0,.037,n),.42,1.18)
    work=rng.uniform(11,43,n)
    deadline=work*rng.uniform(.91,1.65,n)
    temp_obs=np.clip(temp+rng.normal(0,1.1,n),10,38)
    tables=Tables()
    volts=tables('electrochem_v60',latent_z,old_i,temp)+rng.normal(0,.016+bad*.045,n)
    old_h=np.clip(h_obs+rng.normal(0,.018,n),.4,1.2)
    cache=tables('circuit',z_old[:,None],plans(old_i),temp_obs[:,None])*old_h[:,None]/60
    # Public memo has a unique version and a units contract. Unknown units fall back to
    # last verified amperes in metadata-only mode. Only the contract reveals the scale.
    scale=np.where(needdoc,rng.choice([100.,1000.],n),1.)
    version=np.array([f"{split}-{('v'+str(j%11))}" for j in range(n)])
    stamp={'split':split,'n':n,'k':k,'cat':cat,'doc':needdoc,'raw':new_i*scale,'scale':scale,'version':version,
      'temp_public':temp_obs,'old_i':old_i,'quality':quality,'age':age,'z_now':z_now,'h_obs':h_obs,
      'v':volts,'cache':cache,'work':work,'deadline':deadline,'public_standard_i':new_i,
      'latent_z':latent_z,'latent_temp':temp,'h_true':h,
      'z_new':np.clip(latent_z[:,None]+rng.normal(0,.012,(n,k)),.04,1),
      'h_new':np.clip(h[:,None]+rng.normal(0,.014,(n,k)),.41,1.18)}
    i_true=plans(new_i)[:,None,:]*np.clip(1+rng.normal(0,.025+(numeric*.025)[:,None],(n,k)),.80,1.20)[:,:,None]
    future_scale=np.clip(1+rng.normal(0,.021,(n,k,1)),.93,1.07)
    truth=tables('electrochem',r3(latent_z),i_true,r3(temp))*(r3(h)*future_scale)/60
    stamp['truth']=truth; stamp['true_current']=i_true
    return stamp

def current(c,allow):
    if allow:return c['raw']/c['scale']
    return np.where(c['doc'],c['old_i'],c['raw'])

def fast_features(c,allow,idx=None):
    i=plans(current(c,allow));n=len(i)
    feats=np.stack([np.repeat(c[x][:,None],2,axis=1) for x in ['z_now','h_obs','temp_public','v','quality','old_i']]+[i],axis=-1)
    return feats if idx is None else feats[idx]

def visible(c,allow):
    i=current(c,allow);need=c['work']
    return np.column_stack([c['z_now'],c['h_obs'],c['v'],c['temp_public'],i,c['old_i'],(i-c['old_i'])/c['old_i'],
         c['quality'],c['age'],need,c['deadline'],c['cache'],c['cache'][:,0]-need,c['cache'][:,1]-need/.75,c['doc']])

class Prediction:
    def __init__(self,train):
        self.tab=Tables()
        target=train['truth'].mean(axis=1); feat=fast_features(train,True)
        n=len(feat); self.oof=np.empty((n,2))
        for tr,va in KFold(3,shuffle=True,random_state=53).split(feat):
            mdl=gbdt().fit(feat[tr].reshape(-1,feat.shape[-1]),target[tr].ravel())
            self.oof[va]=mdl.predict(feat[va].reshape(-1,feat.shape[-1])).reshape(-1,2)
        self.fast=gbdt().fit(feat.reshape(-1,feat.shape[-1]),target.ravel())
        # State estimator trained on simulator TRAIN only; maps the noisy voltage and charge estimate to SOC.
        self.soc=gbdt().fit(self.estimator_input(train),train['latent_z'])
        pred=self.raw(train,True,True)
        self.bias=np.mean(train['truth'][:,:,None,:]-pred,axis=(0,1))
        # Retain magnitude/age/quality-dependent uncertainty with a single TRAIN scale per action/plan.
        res=(train['truth'][:,:,None,:]-pred-self.bias)/self.unc_factor(train)[:,None,:,None]
        self.sd=np.maximum(np.sqrt(np.mean(res**2,axis=(0,1))),.6)
    @staticmethod
    def estimator_input(c):
        return np.column_stack([c[q] for q in ['z_now','v','temp_public','old_i','quality','h_obs']])
    @staticmethod
    def unc_factor(c):
        delta=np.abs(c['public_standard_i']-c['old_i'])/c['old_i']
        # Structured-only evaluation replaces public_standard_i before this helper is used.
        return np.column_stack([.65+c['age']/80+delta, .65+5*c['quality'],.67+4*c['quality'],np.ones(c['n'])])
    def raw(self,c,allow,oof=False):
        n,k=c['n'],c['k'];i=plans(current(c,allow));temp=c['temp_public'][:,None]
        f=fast_features(c,allow);fast=self.oof if oof else self.fast.predict(f.reshape(-1,f.shape[-1])).reshape(n,2)
        z=np.clip(.45*c['z_now']+.55*self.soc.predict(self.estimator_input(c)),.04,1)
        a2=self.tab('circuit',z[:,None],i,temp)*c['h_obs'][:,None]/60
        a3=self.tab('circuit',c['z_new'][:,:,None],i[:,None,:],temp[:,:,None])*c['h_new'][:,:,None]/60
        return np.stack([expand(c['cache'],k),expand(fast,k),expand(a2,k),a3],axis=2)
    def forecasts(self,c,allow=True,oof=False):
        m=self.raw(c,allow,oof)+self.bias
        cc={**c,'public_standard_i':current(c,allow)}
        sd=self.unc_factor(cc)[:,None,:,None]*self.sd[None,None,:,:]
        return np.maximum(m,.01),sd

def terminal(mean,sd,work,deadline,delay,risk_limit):
    # arrays [n, futures, information actions, terminal plans]
    need=work[:,None,None,None]/np.array([1.,.75])
    available=np.maximum(0,deadline[:,None,None,None]-delay[:,None,:,None]/60)
    stop=np.minimum(need,available);z=(stop-mean)/sd
    p=ndtr(z)
    emt=np.clip(stop-((stop-mean)*p+sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi)),0,stop)
    # Decision surrogate accounts for unserved work and discharge risk.
    # Small nominal operating cost breaks ties in favor of standard completion.
    estimated=20*(1-emt/need)+100*p+.008*emt
    estimated=np.where(p<=risk_limit,estimated,1e6)
    return np.argmin(np.concatenate([estimated,np.full((*estimated.shape[:-1],1),20.)],axis=-1),axis=-1)

def outcomes(c,plans_chosen,costs,delays,truth=None,amps=None,weights=(1,1,1)):
    truth=c['truth'] if truth is None else truth
    amps=c['true_current'] if amps is None else amps
    n,k,a=plans_chosen.shape;index=np.minimum(plans_chosen,1)[...,None]
    horizon=np.take_along_axis(np.broadcast_to(truth[:,:,None,:],(n,k,a,2)),index,-1)[...,0]
    amp=np.take_along_axis(np.broadcast_to(amps[:,:,None,:],(n,k,a,2)),index,-1)[...,0]
    hold=plans_chosen==2;rate=np.where(plans_chosen==1,.75,1.)
    need=c['work'][:,None,None]/rate
    avail=np.maximum(0,c['deadline'][:,None,None]-delays[:,None,:]/60)
    stop=np.minimum(need,avail);failure=(horizon<stop)&~hold
    actual=np.where(hold,0,np.minimum(horizon,stop))
    done=np.minimum(1,actual/need);ok=(done>=1-1e-9)&~hold
    energy=.2*amp*actual/60
    loss=costs[:,None,:]+energy+20*weights[1]*(1-done)+100*weights[2]*failure
    return dict(cost=loss,fail=failure,complete=ok,unserved=1-done,energy=energy,plan=plans_chosen,work_done=done*c['work'][:,None,None])
def evaluate_actions(c,system,allow=True,oof=False,timing=1.,units=(1.,1.,1.)):
    doc=c['doc'].astype(float)*allow
    costs=np.broadcast_to(ACT_COST,(c['n'],4)).copy();costs[:,3]+=(units[0]-1.)
    costs+=.05*doc[:,None]
    delays=(DELAY[None,:]+doc[:,None])*timing
    m,s=system.forecasts(c,allow,oof)
    b=terminal(m,s,c['work'],c['deadline'],delays,CFG['terminal_per_plan_risk'])
    return outcomes(c,b,costs,delays,weights=units),m,s
def voi(c,system,allow):
    # Seven virtual posterior states. The decision uses no observed post-measurement
    # value and has no access to the hidden outcome or to any unselected actual tool reply.
    from scipy.special import ndtri
    n=c['n'];k=7; i=plans(current(c,allow));t=c['temp_public'][:,None,None]
    nodes=ndtri((np.arange(k)+.5)/k)
    central=.45*c['z_now']+.55*system.soc.predict(system.estimator_input(c))
    z=np.clip(central[:,None]+(.026+.52*c['quality'][:,None])*nodes,.04,1)
    virtual=system.tab('circuit',z[:,:,None],i[:,None,:],t)*c['h_obs'][:,None,None]/60+system.bias[2]
    # Known before information acquisition: virtual futures and virtual measurement branches.
    mock={**c,'k':k,'z_new':z,'h_new':np.repeat(c['h_obs'][:,None],k,axis=1)}
    mm,ss=system.forecasts(mock,allow)
    doc=c['doc'].astype(float)*allow;delay=DELAY[None,:]+doc[:,None];cost=ACT_COST[None,:]+.05*doc[:,None]
    b=terminal(mm,ss,c['work'],c['deadline'],delay,CFG['terminal_per_plan_risk'])
    res=outcomes(c,b,cost,delay,truth=np.maximum(virtual,.01),amps=np.broadcast_to(i[:,None,:],(n,k,2)))
    return res['cost'].mean(axis=1).argmin(axis=1)
