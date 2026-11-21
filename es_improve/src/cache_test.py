"""Reuse observations or final actions only under the corresponding dependencies."""
from common_io import *
import copy,time
from paths_es import predictor,scenario,num,sim
from voi_kernel import prepare,scores
from systems import material_key
ARMS=['full','blind','observation_action','complete_key','two_level']
def edits(c):
    w=float(c['work'][0]);dl=float(c['deadline'][0]);risk=sim.CFG['terminal_per_plan_risk']
    fact=[(w,dl,1,1,risk),(w,dl,1,1,risk),(1.08*w,dl,1,1,risk),(1.08*w,dl*.91,1,1,risk),(1.08*w,dl*.91,2,1,risk),(1.08*w,dl*.91,2,4,risk),(1.08*w,dl*.91,2,4,risk/3)]
    for j,(w1,d1,price,lag,r) in enumerate(fact+([fact[-1]]*3)+[(w,dl,.5,.25,risk*1.45),(w,dl,.5,.25,risk*1.45)]):
        s=dict(c);s['work']=np.array([w1]);s['deadline']=np.array([d1])
        if j>=7:s['z_now']=np.maximum(.04,c['z_now']-.06)
        yield s,float(price),float(lag),float(r),int(j>=8)
def main():
    p,*_=predictor();new=copy.copy(p);new.bias=p.bias.copy()+np.array([[.3,-.2],[-.4,.6],[.2,.4],[-.8,.45]])
    models=[p,new];c=scenario(1503950,220);rng=np.random.default_rng(92213);rows=[]
    for j in range(c['n']):
        mem={a:None for a in ARMS}
        for k,(s,price,lag,limit,ver) in enumerate(edits(num.subset(c,[j]))):
            block=[]
            for arm in rng.permutation(ARMS):
                t=time.process_time_ns();wall=time.perf_counter_ns();st=mem[arm];model=models[ver];action_key=None;state_key=None
                if arm=='full':
                    vals=scores(s,prepare(s,model),price,lag,limit)[0];path='full'
                else:
                    obs=material_key(s);state_key=(obs,ver);action_key=(state_key,float(s['work'][0]),float(s['deadline'][0]),price,lag,limit)
                    if arm=='observation_action':action_key=(obs,float(s['work'][0]),float(s['deadline'][0]))
                    if arm=='blind' and st is not None or st is not None and st[1]==action_key:
                        vals=st[3];path='hit'
                    else:
                        if arm=='two_level' and st is not None and st[0]==state_key:
                            pre=st[2];path='rescore'
                        else:
                            pre=prepare(s,model);path='build'
                        vals=scores(s,pre,price,lag,limit)[0];mem[arm]=(state_key,action_key,pre if arm=='two_level' else None,vals)
                block.append(dict(session=j,edit=k,arm=arm,path=path,action=int(vals.argmin()),scores=vals,cpu_ms=(time.process_time_ns()-t)/1e6,wall_ms=(time.perf_counter_ns()-wall)/1e6))
            ref=next(r for r in block if r['arm']=='full')
            for r in block:
                r['mismatch']=r['action']!=ref['action'];r['score_error']=max(abs(r['scores']-ref['scores']))
                r['regret']=float(ref['scores'][r['action']]-ref['scores'].min())
            for r in block:r.pop('scores');rows.append(r)
    d=pd.DataFrame(rows);persist(d,'cache/requests.csv.gz')
    assert not d[d.arm.isin(['two_level','complete_key'])].mismatch.any()
    assert d[d.arm.isin(['two_level','complete_key'])].score_error.max()<1e-12
    s=d.groupby('arm').agg(requests=('action','size'),action_errors=('mismatch','sum'),max_score_delta=('score_error','max'),cpu_ms=('cpu_ms','mean'),wall_p95=('wall_ms',lambda x:x.quantile(.95)),score_regret=('regret','mean')).reset_index()
    pivot=d.groupby(['session','arm']).cpu_ms.mean().unstack()
    for i,r in s.iterrows():
        de=pivot[r.arm]-pivot.full;ci=bootstrap(de);s.loc[i,['cpu_delta','lo','hi']]=[de.mean(),ci[0],ci[3]]
    persist(s,'cache/summary.csv');persist(d.groupby(['arm','edit','path']).agg(n=('action','size'),mismatches=('mismatch','sum'),avg_regret=('regret','mean')).reset_index(),'cache/edits.csv')
if __name__=='__main__':main()
