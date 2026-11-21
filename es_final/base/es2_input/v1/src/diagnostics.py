import time,pickle,json
import numpy as np,pandas as pd
from common import RESULT,WORK,write_json
from simulator import make,voi
from run_policy import Learner
def main():
    with (WORK/'policy.pkl').open('rb') as f:p,l,s=pickle.load(f)
    c=make('DEV');timings={}
    for name,fn in [('VoI',lambda:voi(c,p,True)),('learned',lambda:l.select(c,s['penalty'],True))]:
        fn();t=[]
        for _ in range(7):
            start=time.perf_counter();fn();t.append(1000*(time.perf_counter()-start)/len(c['work']))
        timings[name]=dict(ms_per_root_median=np.median(t),ms_per_root_samples=t)
    d=json.loads((RESULT/'final_decision.json').read_text());delta=d['mean_cost_difference'];q95=d['cost_bootstrap_q025_q05_q95_q975'][2]
    write_json(RESULT/'voi_compute_sensitivity.json',dict(current_fee=.05,break_even_total_voi_fee=.05+delta,required_fee_for_one_sided_cost_superiority=.05+q95,
        runtime_dev=timings,fixed_actions_only=True,completion_gate_unchanged=d['gate']['completion']))
    f=pd.read_csv(RESULT/'final_episodes.csv.gz')
    w=f[f.policy=='learned'].merge(f[f.policy=='VoI'],on='episode',suffixes=('_candidate','_reference'))
    w['cost_delta']=w.cost_candidate-w.cost_reference;w['completion_delta']=w.complete_candidate.astype(int)-w.complete_reference.astype(int)
    w.groupby('condition_candidate').agg(n=('episode','size'),delta_cost=('cost_delta','mean'),delta_completion=('completion_delta','mean')).to_csv(RESULT/'paired_by_condition.csv')
    w.groupby(['action_candidate','action_reference']).agg(n=('episode','size'),mean_delta_cost=('cost_delta','mean'),total_delta_cost=('cost_delta','sum')).to_csv(RESULT/'paired_by_action.csv')
if __name__=='__main__':main()
