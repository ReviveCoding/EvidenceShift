"""Algebraically shared VoI intermediates, still treating four actions as separate choices."""
from paths_es import *
from scipy.special import ndtri
def prepare(c,p,k=31):
    n=c['n'];amps=sim.plans(sim.current(c,True));nodes=ndtri((np.arange(k)+.5)/k)
    ctr=.45*c['z_now']+.55*p.soc.predict(p.estimator_input(c))
    z=np.clip(ctr[:,None]+(.026+.52*c['quality'][:,None])*nodes,.04,1.)
    temp=c['temp_public'][:,None];h=c['h_obs'][:,None]
    q3=p.tab('circuit',z[:,:,None],amps[:,None,:],temp[:,:,None])*h[:,:,None]/60
    q2=p.tab('circuit',np.clip(ctr,.04,1)[:,None],amps,temp)*h/60
    ft=sim.fast_features(c,True);q1=p.fast.predict(ft.reshape(-1,7)).reshape(n,2)
    means=np.maximum(np.stack([sim.expand(c['cache'],k),sim.expand(q1,k),sim.expand(q2,k),q3],2)+p.bias,.01)
    sd=p.unc_factor({**c,'public_standard_i':sim.current(c,True)})[:,None,:,None]*p.sd[None,None,:,:]
    return means,sd,np.maximum(q3+p.bias[2],.01),np.broadcast_to(amps[:,None,:],(n,k,2))
def scores(c,prepared,price=1.,timing=1.,limit=None):
    mean,sd,future,amps=prepared;doc=c['doc'][:,None]
    delays=(sim.DELAY[None,:]+doc)*timing;fees=sim.ACT_COST[None,:]+.05*doc
    fees=fees.copy();fees[:,3]+=price-1.
    b=sim.terminal(mean,sd,c['work'],c['deadline'],delays,sim.CFG['terminal_per_plan_risk'] if limit is None else limit)
    return sim.outcomes(c,b,fees,delays,truth=future,amps=amps)['cost'].mean(1)
def scorebatch(c,p,k=31,price=1.,timing=1.):
    return np.concatenate([scores(v,prepare(v,p,k),price,timing) for ids in np.array_split(np.arange(c['n']),max(1,(c['n']+449)//450)) for v in [num.subset(c,ids)]])
def exact(c,p,k=31):return scorebatch(c,p,k).argmin(1) if c['n']>450 else scores(c,prepare(c,p,k)).argmin(1)
