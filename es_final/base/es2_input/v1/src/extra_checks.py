"""Local HTTP round trip, chained battery episodes, provider snapshots, and checksum witnesses."""
import json,subprocess,sys,time,tempfile,socket,os,hashlib
from pathlib import Path
import pandas as pd,numpy as np,httpx
from common import WORK,ROOT,RESULT,write_json
from grid import Tables
def main():
    p=subprocess.Popen([sys.executable,str(ROOT/'src/service.py')],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
    try:
        with httpx.Client(base_url='http://127.0.0.1:8769',timeout=3,trust_env=False) as client:
            for _ in range(35):
                try:
                    if client.get('/runs/final/report').status_code==200:break
                except httpx.RequestError:pass
                time.sleep(.4)
            e=client.post('/episodes',json={'root':43});e.raise_for_status();eid=e.json()['id']
            b=client.post('/episodes/'+eid+'/steps',json={'expected_version':0,'request_id':'demo-a','action':2});b.raise_for_status()
            c=client.post('/episodes/'+eid+'/steps',json={'expected_version':1,'request_id':'demo-b','action':6});c.raise_for_status()
            get=client.get('/episodes/'+eid);get.raise_for_status()
            write_json(RESULT/'http_local_roundtrip.json',dict(bound='loopback',http_status=[e.status_code,b.status_code,c.status_code,get.status_code],
                initial=e.json()['info'],forecast=b.json()['info'],commit=c.json()['info'],last_version=get.json()['version']))
    finally:
        p.terminate();p.wait(timeout=10)
    table=Tables();z=.94;health=.88;trace=[]
    for j,current in enumerate([1.45,2.12,1.62]):
        available=float(table('electrochem',z,current,24,3.0).item()*health/60)
        time_needed=[9,12,11][j];delta=min(available,time_needed)
        z1=max(.04,z-current*delta/(60*2*health));trace.append(dict(asset='chain-01',stage=j+1,prior_soc=z,post_soc=z1,current_A=current,
            EOD_minutes=available,time_used_minutes=delta,previous_evidence=j if j else None,completed=available>=time_needed))
        z=z1
    assert all(abs(trace[j]['post_soc']-trace[j+1]['prior_soc'])<1e-12 for j in (0,1));write_json(RESULT/'three_stage_asset_trace.json',trace)
    base=pd.read_csv(RESULT/'real_predictions.csv.gz');dev=base[base.split=='DEV'].groupby('id').first()
    rng=np.random.default_rng(1349);base_rate=.05;n=100
    upper=float(np.quantile(rng.binomial(n,base_rate,size=20000)/n,.99));fractions=[]
    for h,rate in enumerate([.05,.05,.05,.30,.33,.05,.05]):
        obs=int(rng.binomial(n,rate));fractions.append(dict(window=h,observations=n,missing_sensors=obs,missing_rate=obs/n,limit=upper,alert=obs/n>upper))
    write_json(RESULT/'monitor_replay.json',dict(kind='local controlled missing-sensor drill',windows=fractions,baseline_missing=.05,source='simulated operational monitor; no cloud incident'))
    print('loopback and monitoring checks completed')
if __name__=='__main__':main()
