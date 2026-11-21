import numpy as np,pandas as pd,time,json
from common_io import ROOT,persist,save
from selector import fit,choose
from paths_es import predictor,scenario,num,sim
from policy import paired
def main():
    p,*_=predictor();m=fit(p);rate=json.loads((ROOT/'results/selector/selection.json').read_text())['price_rate']
    t=scenario(1503992,1000);rng=np.random.default_rng(71922);rows=[]
    for i in range(1000):
        c=num.subset(t,[i])
        for arm in rng.permutation(['Exact31','tree_measure_protected']):
            tc=time.process_time_ns();tw=time.perf_counter_ns();a,h=choose(c,p,m,arm)
            rows.append(dict(root=i,arm=arm,cpu_ms=(time.process_time_ns()-tc)/1e6,wall_ms=(time.perf_counter_ns()-tw)/1e6,hit=h[0],action=a[0]))
    d=pd.DataFrame(rows);persist(d,'selector/repeat_timing.csv.gz')
    c=scenario(1503991,24000);y=sim.evaluate_actions(c,p)[0];rr={};acts={};ss=[]
    for arm in ['Exact31','tree_measure_protected']:
        a,h=choose(c,p,m,arm);acts[arm]=a
        rr[arm]=num.action_results(y,a,0.)
        rr[arm]['raw_cost']=rr[arm]['cost'].copy()
        ss.append(pd.DataFrame(dict(root=np.arange(c['n']),arm=arm,action=a,hit=h,raw_cost=rr[arm]['cost'],complete=rr[arm]['complete'],fail=rr[arm]['fail'])))
    persist(pd.concat(ss),'selector/repeat_roots.csv.gz');a=rr['tree_measure_protected'];b=rr['Exact31'];z=paired(a,b)
    delta=a['cost']-b['cost'];dcpu=d.pivot(index='root',columns='arm',values='cpu_ms');dt=(dcpu.tree_measure_protected-dcpu.Exact31).to_numpy()
    rng=np.random.default_rng(134724);out=[]
    for j in range(0,6000,25):
        cost=delta[rng.integers(0,len(delta),(25,len(delta)))].mean(1);timing=dt[rng.integers(0,len(dt),(25,len(dt)))].mean(1)
        out.extend(cost+rate*timing)
    ci=np.quantile(out,[.025,.95,.975]);skip=int(((acts['Exact31']==3)&(acts['tree_measure_protected']!=3)).sum())
    save(dict(raw_delta=delta.mean(),cpu_ms_delta=dt.mean(),total_delta=delta.mean()+rate*dt.mean(),lo95=ci[0],one_sided_upper=ci[1],hi95=ci[2],price=rate,measurement_skips=skip,p95_wall=d.groupby('arm').wall_ms.quantile(.95).to_dict(),absolute_eod_upper=z['absolute_EOD_upper'],delta_eod=z['delta_fail'],delta_eod_upper=z['fail_hi'],delta_complete=z['delta_complete'],delta_complete_lower=z['complete_lo'],pass_all=bool(ci[1]<0 and z['absolute_EOD_upper']<=.02 and z['fail_hi']<=.005 and z['complete_lo']>=-.01 and skip==0)),'results/selector/replication.json')
if __name__=='__main__':main()
