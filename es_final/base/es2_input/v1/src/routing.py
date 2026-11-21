"""Fit provider routing on development, select shrinkage on calibration, apply to held-out families."""
import json
import numpy as np
import pandas as pd
from common import RESULT,write_json
D=RESULT/'documents';PROVIDERS=['http','firecrawl','jina']
def rank(train,group,strength):
    out=[]
    for p in PROVIDERS:
        obs=train[train.provider==p];q=obs if group is None else obs[obs.format==group]
        prior=obs.hit.mean(); score=(q.hit.sum()+strength*prior)/(len(q)+strength)
        # Every pathway incurs one request. Minimize client latency when accuracy ties.
        latency=(q if len(q) else obs).drop_duplicates('doc').latency_s.median()
        out.append((float(score),-float(latency),-PROVIDERS.index(p),p))
    return max(out)[-1]
def choose_routes(train,calib):
    single=rank(train,None,8)
    candidates=[]
    for strength in [4,12,36]:
        fmt={f:rank(train,f,strength) for f in ['raw','html']}
        selected=calib[calib.provider==calib.format.map(fmt)]
        candidates.append((float(selected.hit.mean()),-float(selected.drop_duplicates('doc').latency_s.median()),-strength,fmt))
    best=max(candidates,key=lambda x:x[:3])
    return single,best[3],-best[2]
def main():
    facts=pd.read_csv(D/'fact_scores.csv.gz');manifest=pd.read_csv(D/'manifest.csv')
    n_attempt=facts.groupby('doc').provider.nunique()
    matched=facts[facts.doc.isin(n_attempt[n_attempt==3].index)]
    train=matched[matched.split=='DEV'];cal=matched[matched.split=='CAL'];test=matched[matched.split=='TEST']
    assert train.doc.nunique() and cal.doc.nunique() and test.doc.nunique()
    single,fmt,s=choose_routes(train,cal)
    rng=np.random.default_rng(7341);ids=sorted(test.doc.unique())
    randommap=dict(zip(ids,rng.choice(PROVIDERS,len(ids))))
    policies={'global_best':{doc:single for doc in ids},'format_router':{d:fmt[f] for d,f in test[['doc','format']].drop_duplicates().itertuples(index=False,name=None)},'uniform':randommap}
    per=[];summ=[]
    for name,pick in policies.items():
        subset=test[test.provider==test.doc.map(pick)].copy();subset['route']=name
        per.append(subset)
        p=subset.drop_duplicates('doc')
        summ.append(dict(route=name,docs=len(p),facts=len(subset),correct=int(subset.hit.sum()),accuracy=subset.hit.mean(),requests=len(p),
         verified_facts_per_request=subset.hit.sum()/len(p),p50_request_s=p.latency_s.median(),p95_request_s=p.latency_s.quantile(.95),
         total_firecrawl_credits=p.loc[p.provider=='firecrawl','credits'].sum()))
    pd.concat(per).to_csv(D/'routing_test_facts.csv.gz',index=False);pd.DataFrame(summ).to_csv(D/'routing_metrics.csv',index=False)
    write_json(D/'routing_rule.json',dict(global_best=single,by_format=fmt,prior_strength=s,paired_docs=len(ids),family_overlap=bool(set(manifest[manifest.split=='DEV'].family)&set(manifest[manifest.split=='TEST'].family)),cost_unit='one attempted retrieval; no imputed US dollar price'))
    # End-to-end transfer: held-out factual retrieval controls whether a synthetically
    # versioned operations contract is visible. It does not make a source-code fact a battery units label.
    base=pd.read_csv(RESULT/'final_episodes.csv.gz').query("policy=='learned'").sort_values('episode').reset_index(drop=True)
    nodoc=pd.read_csv(RESULT/'e7_numeric_scope_episodes.csv.gz').sort_values('episode').reset_index(drop=True)
    docneeded=base['doc_read'].to_numpy(dtype=bool)
    rng=np.random.default_rng(78719)
    canonical=test[['doc','fact']].drop_duplicates().sort_values(['doc','fact']).reset_index(drop=True)
    assigned=canonical.iloc[rng.integers(len(canonical),size=len(base))];pairs=list(assigned.itertuples(index=False,name=None))
    stats=[];details=[]
    for name,rows in zip(policies,per):
        good=dict(zip(zip(rows.doc,rows.fact),rows.hit));found=np.array([bool(good[x]) for x in pairs]);miss=docneeded&~found
        # Failed lookup consumes a request even though fallback uses the metadata-only action.
        # Fallback adds the lookup charge; timing interaction on rare failed requests is not replayed.
        cost=np.where(miss,nodoc.cost+.05,base.cost);fail=np.where(miss,nodoc.fail,base.fail);comp=np.where(miss,nodoc.complete,base.complete)
        stats.append(dict(route=name,episodes=len(base),lookups=int(docneeded.sum()),failed_lookups=int(miss.sum()),cost=cost.mean(),failure=fail.mean(),completion=comp.mean()))
        details.append(pd.DataFrame(dict(route=name,episode=base.episode,doc=assigned.doc.to_numpy(),fact=assigned.fact.to_numpy(),lookup=docneeded,found=found,cost=cost,fail=fail,complete=comp)))
    pd.DataFrame(stats).to_csv(D/'downstream_simulated.csv',index=False);pd.concat(details).to_csv(D/'downstream_episodes.csv.gz',index=False)
    print(pd.DataFrame(summ).to_string(index=False),flush=True)
if __name__=='__main__':main()
