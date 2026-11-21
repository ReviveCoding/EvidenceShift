"""Finite tool grammar. A model chooses each action; the host validates it and executes it."""
from itertools import product
import numpy as np
from scipy.special import ndtr
from simulator import evaluate_actions, current, ACT_COST, DELAY, outcomes
TOKENS=list('ABCDEFGH')
IKEYS=list(product(range(3),range(4),range(2),range(2),range(2)))
TKEYS=list(product(range(3),range(3),range(3),range(4)))
KEYS=[('I',*k) for k in IKEYS]+[('T',*k) for k in TKEYS]
INDEX={k:i for i,k in enumerate(KEYS)}
MASK=np.zeros((len(KEYS),8),bool)
for j,k in enumerate(KEYS):
    if k[0]=='I':MASK[j,:4]=True;MASK[j,4]=k[2]==3
    else:MASK[j,5:]=True
SYSTEM=("You control a battery-powered job. Minimize measurement, compute, unfinished work, and discharge losses. "
        "A reuse forecast, B fast recompute, C physics recompute, D measure then recompute, E read current-unit contract. "
        "F run standard, G run low load, H hold. Output exactly one allowed letter.")
def prompt(key):
    if key[0]=='I':
        _,margin,load,noise,age,low=key
        return ("Choose an information action. Cached standard time margin "+('negative','near zero','ample')[margin]+
         ". Updated current "+('lower','unchanged','higher','unknown until contract is read')[load]+
         ". Sensor "+('reliable','noisy')[noise]+". Forecast age "+('recent','old')[age]+
         ". Low load meets deadline "+('no','yes')[low]+". Allowed "+('ABCDE' if load==3 else 'ABCD')+".")
    _,a,b,dl,action=key
    return ("Commit the job. Evidence from "+('cached forecast','fast model','physics model','new measurement and physics')[action]+
      ". Standard discharge risk "+('under 2 percent','2 to 10 percent','over 10 percent')[a]+
      ". Low-load risk "+('under 2 percent','2 to 10 percent','over 10 percent')[b]+
      ". Deadline achievable by "+('neither plan','standard only','both plans')[dl]+". Allowed FGH.")
def infokeys(c,allowed):
    ci=current(c,allowed);di=(ci-c['old_i'])/c['old_i']
    direction=np.where(di<-.06,0,np.where(di>.06,2,1))
    if not allowed:direction=np.where(c['doc'],3,direction)
    margin=np.digitize(c['cache'][:,0]-c['work'],[-2,5])
    flags=(c['quality']>.08,c['age']>=30,c['deadline']>=c['work']/.75)
    return np.array([INDEX[('I',int(a),int(b),int(k),int(l),int(m))] for a,b,k,l,m in zip(margin,direction,*flags)])
def termkeys(c,means,sd,delay):
    need=c['work'][:,None,None,None]/np.array([1.,.75]); available=(c['deadline'][:,None,None]-delay[:,None,:]/60)[...,None]
    risk=ndtr((np.minimum(need,np.maximum(0,available))-means)/sd)
    rb=np.digitize(risk,[.02,.10]);dl=np.sum(need<=available,axis=-1)
    n,k,a=means.shape[:3]
    keys=np.empty((n,k,a),np.int16)
    for action in range(a):
        base=np.broadcast_to(dl[...,action],(n,k))
        keys[...,action]=len(IKEYS)+(((rb[:,:,action,0]*3+rb[:,:,action,1])*3+base)*4+action)
    return keys
class AgentPanel:
    def __init__(self,c,forecast,teacher,penalty):
        self.c=c;self.infos=np.stack([infokeys(c,False),infokeys(c,True)],axis=1)
        self.keys=[];self.info_teacher=[];self.plan_teacher=[];self.rewards=[]
        for allow in [False,True]:
            y,m,sd=evaluate_actions(c,forecast,allow,oof=(c['split']=='TRAIN' and allow));doc=c['doc'].astype(float)*allow
            # Cache the outputs of all public action transitions and terminals on the same root.
            delay=DELAY[None,:]+doc[:,None];cost=ACT_COST[None,:]+.05*doc[:,None]
            self.keys.append(termkeys(c,m,sd,delay))
            self.info_teacher.append(teacher.select(c,penalty,allow));self.plan_teacher.append(y['plan'])
            branches=[]
            for choice in range(3):
                b=np.full((c['n'],c['k'],4),choice,int)
                branches.append(outcomes(c,b,cost,delay))
            self.rewards.append({s:np.stack([b[s] for b in branches],axis=-1) for s in branches[0]})
        self.keys=np.stack(self.keys,axis=1)
        self.info_teacher=np.stack(self.info_teacher,axis=1)
        self.plan_teacher=np.stack(self.plan_teacher,axis=1)
        self.rewards={z:np.stack([stage[z] for stage in self.rewards],axis=1) for z in self.rewards[0]}
    def teacher_trace(self,root,read,future=0):
        branch=int(read)
        source=int(self.infos[root,0]);log=[]
        if read:log.append((source,4));source=int(self.infos[root,1])
        a=self.info_teacher[root,branch];log.append((source,int(a)))
        t=self.keys[root,branch,future,a]
        b=self.plan_teacher[root,branch,future,a];log.append((int(t),int(b+5)))
        return log
