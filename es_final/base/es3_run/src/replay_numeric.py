"""Verify the locked primary decision by executing it again on all 11,000 roots."""
import json,pickle
import numpy as np,pandas as pd
from study import OUT,MODELS,sha
from numeric import scenario,calculate,evaluate_actions,action_results
def main():
    lock=json.loads((OUT/'numeric_lock.json').read_text());fpath=MODELS/'numeric.pkl'
    assert sha(fpath)==lock['model_sha256']
    with fpath.open('rb') as f:bundle=pickle.load(f)
    n=lock['design_power']['n_final'];c=scenario('FINAL',n)
    yy=evaluate_actions(c,bundle[0])[0];actions,hit=calculate(c,*bundle)
    raw=pd.read_csv(OUT/'numeric_episodes.csv.gz')
    stats={}
    for name,args in actions.items():
        a=action_results(yy,*args);observed=raw[raw.policy==name].sort_values('root')
        assert np.array_equal(observed.root,np.arange(n))
        assert all(np.array_equal(observed[col],a[col]) for col in ['action','fail','complete','plan'])
        assert np.array_equal(observed.cache_hit,hit)
        error=float(np.max(np.abs(a['cost']-observed.cost)));assert error<2e-6
        stats[name]=error
    print(json.dumps(dict(all_rows=n*len(stats),policies=len(stats),max_serialized_cost_residual=max(stats.values()),all_actions_and_outcomes_match=True)))
if __name__=='__main__':main()
