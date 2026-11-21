"""Measure terminal teacher disagreement among indistinguishable frozen Qwen prompts."""
import argparse
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr


def summarize(frame, keys):
    counts=frame.groupby(keys+['numeric_plan']).size().unstack(fill_value=0)
    size=counts.sum(axis=1)
    bound=size-counts.max(axis=1)
    return dict(occupied=len(size),mixed=int((bound>0).sum()),n_in_mixed=int(size[bound>0].sum()),
                n=int(size.sum()),min_empirical_mismatches=int(bound.sum()))


def measure(root,out):
    os.environ['ES_WORK']=str(root/'models')
    sys.path.insert(0,str(root/'src'))
    from agent_state import AgentPanel
    from run_policy import Learner
    from simulator import CFG, DELAY, make
    # The archived sklearn checkpoint was written by run_policy.py as the main program.
    globals()['Learner']=Learner
    path=root/'models/policy.pkl'
    original=json.loads((root/'results/calibration_lock.json').read_text())['sha256']['policy.pkl']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==original
    with path.open('rb') as fp:
        forecast,teacher,selection=pickle.load(fp)
    c=make('FINAL');panel=AgentPanel(c,forecast,teacher,selection['penalty'])
    z=pd.read_csv(root/'results/posttraining/final_agent_episodes.csv.gz')
    z=z[(z.seed==17)&(z.policy=='R1')].sort_values('episode').reset_index(drop=True)
    old=pd.read_csv(root/'results/agent_terminal_replay.csv.gz').sort_values('episode').reset_index(drop=True)
    assert np.array_equal(z.episode,old.episode)
    ds=z.doc_read.astype(int).to_numpy();ac=z.action.to_numpy();n=len(z)
    idx=np.arange(n)
    key=panel.keys[idx,ds,0,ac]
    gold=panel.plan_teacher[idx,ds,0,ac]
    assert np.array_equal(gold,old.rule)
    risks=np.empty((n,2))
    for access in [False,True]:
        subset=ds==int(access)
        mean,sd=forecast.forecasts(c,access)
        ii=idx[subset]; aa=ac[subset]
        need=c['work'][ii,None]/np.array([1.,.75])
        delay=DELAY[aa]+c['doc'][ii].astype(float)*int(access)
        time=np.maximum(0,c['deadline'][ii]-delay/60)
        risks[ii]=ndtr((np.minimum(need,time[:,None])-mean[ii,0,aa])/sd[ii,0,aa])
    frame=pd.DataFrame(dict(episode=z.episode,original_terminal_key=key,numeric_plan=gold,
          qwen_plan=z.plan,standard_under_threshold=risks[:,0]<=CFG['terminal_per_plan_risk'],
          low_under_threshold=risks[:,1]<=CFG['terminal_per_plan_risk']))
    coarse=['original_terminal_key'];refined=coarse+['standard_under_threshold','low_under_threshold']
    stats=dict(reference='numeric terminal rule, same R1 information acquisition, seed 17',
               actual_disagreements=int((frame.numeric_plan!=frame.qwen_plan).sum()),
               fixed_threshold=CFG['terminal_per_plan_risk'],
               coarse=summarize(frame,coarse),refined=summarize(frame,refined))
    (out/'terminal_resolution.json').write_text(json.dumps(stats,indent=2)+'\n')
    frame.to_csv(out/'terminal_resolution_rows.csv.gz',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('release',type=Path);p.add_argument('outputs',type=Path)
    args=p.parse_args();args.outputs.mkdir(parents=True,exist_ok=True)
    measure(args.release.resolve(),args.outputs.resolve())
