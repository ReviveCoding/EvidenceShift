import json,hashlib,tarfile
from pathlib import Path
import numpy as np,pandas as pd,duckdb
from common import RAW,RESULT,WORK,ROOT,write_json,digest
from documents import D,CACHE,norm,REPOS
def main():
    rng=np.random.default_rng(822129);raw=pd.read_csv(RESULT/'real_predictions.csv.gz');g=raw[(raw.split=='TEST')&raw.event]
    pairs=[]
    for name,sub in g.groupby('protocol'):
        for k in ['quantile_GBDT','ProgPy_circuit']:
            diff=np.abs(sub[k]-sub.target_s)-np.abs(sub.coulomb_prior-sub.target_s)
            by=pd.DataFrame({'id':sub.id,'d':diff}).groupby('id').d.agg(['sum','size']);num=by['sum'].to_numpy();den=by['size'].to_numpy();res=[]
            for _ in range(50):
                ii=rng.integers(len(num),size=(100,len(num)));res.extend(num[ii].sum(axis=1)/den[ii].sum(axis=1))
            pairs.append(dict(protocol=name,cell=sub.cell.iloc[0],candidate=k,reference='coulomb_prior',landmarks=len(sub),cycles=len(num),delta_mae_s=diff.mean(),lower95=np.quantile(res,.025),upper95=np.quantile(res,.975)))
    pd.DataFrame(pairs).to_csv(RESULT/'within_cell_forecast_intervals.csv',index=False)
    manifest=pd.read_csv(D/'manifest.csv');gold=pd.read_csv(D/'gold.csv');scores=pd.read_csv(D/'fact_scores.csv.gz')
    audit=[]; rawcost=[]
    for d in manifest.itertuples(index=False):
        for p in ['http','jina','firecrawl']:
            path=CACHE/f'{p}_{d.doc}.txt';body=path.read_text();meta=json.loads(path.with_suffix('.json').read_text())
            assert hashlib.sha256(body.encode()).hexdigest()==meta['sha256']
            rawcost.append({k:meta.get(k) for k in ('doc','provider','status','http_status','latency_s','size','sha256','credits')})
            for f in gold[gold.doc==d.doc].itertuples(index=False):
                key=norm(f.signature);offset=norm(body).find(key);obs=scores[(scores.doc==d.doc)&(scores.provider==p)&(scores.fact==f.fact)]
                assert len(obs)==1 and int(offset>=0)==obs.hit.iloc[0]
                audit.append(dict(doc=d.doc,fact=f.fact,provider=p,normalized_match_offset=offset,fact_digest=hashlib.sha256(key.encode()).hexdigest()))
    pd.DataFrame(audit).to_csv(D/'exact_match_evidence.csv.gz',index=False)
    pd.DataFrame(rawcost).to_csv(D/'request_receipts.csv',index=False)
    with duckdb.connect() as db:
        for name in ['final_episodes','train_counterfactuals']:
            path=RESULT/(name+'.csv.gz');dest=RESULT/(name+'.parquet')
            db.read_csv(str(path)).to_parquet(str(dest),compression='zstd')
            n=db.read_parquet(str(dest)).count('*').fetchone()[0]
            assert n=={'final_episodes':16000,'train_counterfactuals':48000}[name]
    print('paired within-cell bootstrap and',len(audit),'fact witnesses verified',flush=True)
if __name__=='__main__':main()
