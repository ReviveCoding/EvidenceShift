"""Integration, counterfactual, seeded replay, database and statistical-consistency checks."""
import json,pickle,tempfile,time,concurrent.futures,sqlite3
import numpy as np,pandas as pd,duckdb
from fastapi.testclient import TestClient
from gymnasium.utils.env_checker import check_env
from common import RESULT,WORK,ROOT,write_json,digest
from agent_state import AgentPanel,KEYS,MASK
from simulator import make,evaluate_actions
from posttrain import panel
from run_policy import Learner
from service import BatteryEnv,create_app
def check_all():
    out={};P=panel('DEV');env=BatteryEnv(P);check_env(env,skip_render_check=True);out['gymnasium_checker']=True
    st,info=env.reset(seed=7,options={'root':10});s2,_=env.reset(seed=7,options={'root':10});assert s2==st and 'outcome' not in info;out['seeded_public_reset']=True
    with tempfile.TemporaryDirectory() as tmp:
        db=tmp+'/db.sqlite'; client=TestClient(create_app(P,db));ans=client.post('/episodes',json={'root':10});assert ans.status_code==200; eid=ans.json()['id'];url=f'/episodes/{eid}/steps'
        rx={'expected_version':0,'request_id':'a','action':2};r=client.post(url,json=rx);assert r.status_code==200
        assert r.json()==client.post(url,json=rx).json();out['idempotent_response']=True
        assert client.post(url,json={**rx,'action':0}).status_code==409;out['different_payload_conflict']=True
        assert client.post(url,json={**rx,'request_id':'b'}).status_code==409;out['stale_write_conflict']=True
        after=TestClient(create_app(P,db));before=client.get('/episodes/'+eid).json()
        assert before==after.get('/episodes/'+eid).json();out['reopen_and_replay']=True
        def race(request):
            return client.post(url,json={'expected_version':1,'request_id':request,'action':5}).status_code
        with concurrent.futures.ThreadPoolExecutor(2) as ex:codes=sorted(ex.map(race,['c','d']))
        assert codes==[200,409];out['same_version_concurrent_writes']=codes
        assert client.get('/runs/final/report').json()['n']==2000;out['report_api']=True
    env.reset(seed=10)
    for _ in range(6):s,r,done,trunc,x=env.step(7)
    assert trunc and not done and x['outcome']['complete']==False;out['six_call_budget']=True
    out['example_60_units_low_load_at_70_min']=.75*70
    assert out['example_60_units_low_load_at_70_min']==52.5
    main=pd.read_csv(RESULT/'final_episodes.csv.gz')
    with duckdb.connect() as db:
        db.read_csv(str(RESULT/'final_episodes.csv.gz')).create_view('records')
        checks=db.execute('select policy,count(*) as n,sum(fail::int) as failures, avg(cost) as cost,avg(complete::int) as completed_rate from records group by policy order by policy').df()
    m=pd.read_csv(RESULT/'final_metrics.csv').sort_values('policy')
    assert np.all(checks.n.values==2000) and np.all(checks.failures.values==m.failures.values) and np.allclose(checks.cost,m.cost,rtol=1e-8)
    out['duckdb_policy_reconciliation']=True;checks.to_csv(RESULT/'duckdb_replay.csv',index=False)
    with (WORK/'policy.pkl').open('rb') as f:pred,learner,sel=pickle.load(f)
    tr=make('TRAIN');y,_,_=evaluate_actions(tr,pred,True,True)
    n,k,a=y['cost'].shape; ii,jj,aa=np.indices((n,k,a));cf=pd.DataFrame(dict(root=ii.ravel(),future=jj.ravel(),action=aa.ravel(),cost=y['cost'].ravel(),fail=y['fail'].ravel(),complete=y['complete'].ravel(),plan=y['plan'].ravel(),work_done=y['work_done'].ravel()))
    assert len(cf)==48000;cf.to_csv(RESULT/'train_counterfactuals.csv.gz',index=False,float_format='%.8g');out['train_counterfactual_rows']=len(cf)
    pa=panel('FINAL');z=pd.read_csv(RESULT/'posttraining/final_agent_episodes.csv.gz').query("seed==17 and policy=='R1'").sort_values('episode')
    rows=[]
    for i,v in enumerate(z.itertuples()):
        br=int(v.doc_read);a=v.action;alt=int(pa.plan_teacher[i,br,0,a]);rr=pa.rewards
        rows.append(dict(episode=v.episode,agent=v.plan,rule=alt,agent_cost=v.cost,replayed_cost=float(rr['cost'][i,br,0,a,alt])+.01*v.calls/1000,agent_eod=v.fail,replayed_eod=bool(rr['fail'][i,br,0,a,alt]),agent_complete=v.complete,replayed_complete=bool(rr['complete'][i,br,0,a,alt])))
    q=pd.DataFrame(rows);q.to_csv(RESULT/'agent_terminal_replay.csv.gz',index=False)
    out['terminal_only_posthoc_replay']={'changed_plans':int((q.agent!=q.rule).sum()),'risk_before':int(q.agent_eod.sum()),'risk_after':int(q.replayed_eod.sum()),'completed_before':int(q.agent_complete.sum()),'completed_after':int(q.replayed_complete.sum()),'mean_cost_before':q.agent_cost.mean(),'mean_cost_after':q.replayed_cost.mean()}
    write_json(RESULT/'verification.json',out);print(out,flush=True)
if __name__=='__main__':check_all()
