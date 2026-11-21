"""Run boundary examples directly against the original simulator outcome implementation."""
import ast,json,os
from pathlib import Path
import numpy as np,pandas as pd
here=Path(__file__).resolve().parents[1];base=Path(os.environ.get('ES_BASE',here.parent/'base'))
src=base/'es2_input/v1/src/simulator.py'
node=next(n for n in ast.parse(src.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='outcomes')
scope={'np':np};exec(compile(ast.Module([node],type_ignores=[]),str(src),'exec'),scope)
outcome=scope['outcomes'];records=[];h=12.
for T in [0.,np.nextafter(h,-np.inf),h,np.nextafter(h,np.inf),15.]:
    truth=np.full((1,1,2),T);amps=np.ones((1,1,2))
    c=dict(work=np.array([h]),deadline=np.array([h]),truth=truth,true_current=amps)
    plan=np.zeros((1,1,4),int);fees=np.zeros((1,4));delay=fees.copy()
    r=outcome(c,plan,fees,delay);one=r['cost'][0,0]
    equal_action=int(one.argmin());grouped_fail=int(np.searchsorted(np.array([T]),h,side='left'))
    assert equal_action==0 and np.array_equal(one,np.full(4,one[0])) and grouped_fail==r['fail'][0,0,0]
    records.append(dict(time_s=T*60,horizon_s=h*60,offset_minutes=float(T-h),fail=bool(r['fail'][0,0,0]),complete=bool(r['complete'][0,0,0]),strict_completion=bool(r['complete'][0,0,0] and not r['fail'][0,0,0]),tie_action=equal_action,four_scores_equal=True))
d=pd.read_csv(here/'results/policy/episode_choices_outcomes.csv.gz')
n=sum((d[f'fail_{a}']&d[f'complete_{a}']).sum() for a in range(4))
dest=here/'results/verification';pd.DataFrame(records).to_csv(dest/'endpoint_ties.csv',index=False)
(dest/'endpoint_ties.json').write_text(json.dumps(dict(paired_action_outcomes=len(d)*4,both_EOD_and_complete_observed=int(n),example_both=int(sum(x['fail'] and x['complete'] for x in records)),all_ties_select_A0=True),indent=2)+'\n')
