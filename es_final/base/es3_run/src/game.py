"""Backward induction for two competing jobs and one shared measurement slot."""
import pickle,json
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from study import SPEC,MODELS,OUT,write
from numeric import scenario,X
from simulator import evaluate_actions,ACT_COST
PG=SPEC['extra_panels']['S'];P=np.array(PG['prices']);SUB=PG['subsidies']
def outcomes(split,p,m=None,n=None):
    c=scenario(split,n);y=evaluate_actions(c,p,True,split=='TRAIN')[0]
    # Posted prices replace the information-action fee. Real resource expenditure is charged to welfare separately.
    unpriced=y['cost'].mean(1)-ACT_COST[None,:]
    target=unpriced[:,1]-unpriced[:,3]
    if m is None:
        m=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=12,l2_regularization=3,min_samples_leaf=40,random_state=699,early_stopping=False).fit(X(c,True),target)
    if split=='TRAIN':return m
    return dict(value=m.predict(X(c,True)).reshape(-1,2),type=(c['quality']>.08).astype(int).reshape(-1,2),
                truthful=target.reshape(-1,2),cost=unpriced.reshape(-1,2,4),fail=y['fail'][:,0].reshape(-1,2,4),complete=y['complete'][:,0].reshape(-1,2,4))
def allocate(d,price,subs,rule):
    sub=np.asarray(subs)[d['type']];v=d['value'];bid=v+sub
    if rule=='central':bid=v;price=PG['provider_resource_cost']
    candidate=bid.argmax(1);win=np.zeros_like(v,bool)
    win[np.arange(len(v)),candidate]=bid[np.arange(len(v)),candidate]>price
    if rule=='none':win[:]=False
    rate=win.sum()/len(win)
    revenue=win*price;spend=win*sub;provider=(price-PG['provider_resource_cost'])*rate if rule=='market' else 0.
    idx=np.where(win,3,1)[...,None]
    loss=np.take_along_axis(d['cost'],idx,axis=-1)[...,0]+win*PG['provider_resource_cost']
    return dict(welfare_loss=loss.mean(1),EOD=np.take_along_axis(d['fail'],idx,-1)[...,0].mean(1),completion=np.take_along_axis(d['complete'],idx,-1)[...,0].mean(1),subsidy=spend.mean(1),measured=win.mean(1),provider_margin_per_pair=provider,net_user_surplus=((d['truthful']-price+sub)*win).sum(1),transfer_paid=revenue.mean(1),high_type_measured=(win*d['type']).sum(1),slot_used=win.sum(1))
def play(d,subs):
    profits=[allocate(d,p,subs,'market')['provider_margin_per_pair'] for p in P]
    return float(P[np.argmax(profits)])
def summary(r):return {key:float(np.mean(val)) for key,val in r.items()}
def main():
    with (MODELS/'numeric.pkl').open('rb') as f:p=pickle.load(f)[0]
    model=outcomes('TRAIN',p);dev=outcomes('CAL_A',p,model)
    opt=[];frozen={}
    for regime in ['uniform','type_specific']:
        optgroup=[]
        for a in SUB:
            for b in SUB:
                if regime=='uniform' and a!=b:continue
                sub=[a,b];price=play(dev,sub);row=dict(arm=regime,low=a,high=b,price=price,**summary(allocate(dev,price,sub,'market')))
                opt.append(row)
                if row['subsidy']<=PG['subsidy_budget_per_job']:optgroup.append(row)
        best=min(optgroup,key=lambda d:(d['welfare_loss'],d['subsidy'],d['low'],d['high']))
        frozen[regime]=(best['price'],[best['low'],best['high']],'market')
    frozen.update(no_transfer=(play(dev,[0,0]),[0,0],'market'),central=(.5,[0,0],'central'),fast_only=(0,[0,0],'none'))
    write(OUT/'game_lock.json',dict(strategies=frozen,price_train='CAL_A only',tie='first job / lower price / lower subsidy',budget=PG['subsidy_budget_per_job']))
    n=json.loads((OUT/'numeric_lock.json').read_text())['design_power']['n_final'];test=outcomes('FINAL',p,model,n)
    frames=[]
    for k,(price,subs,rule) in frozen.items():
        v=allocate(test,price,subs,rule);assert np.max(v['slot_used'])<=1
        frames.append(pd.DataFrame(dict(pair=np.arange(n//2),arm=k,price=price,**v)))
    frame=pd.concat(frames);frame.to_csv(OUT/'game_pairs.csv.gz',index=False)
    g=frame.groupby('arm').mean(numeric_only=True).drop(columns='pair');g.to_csv(OUT/'game_metrics.csv')
    pd.DataFrame(opt).to_csv(OUT/'game_CAL_candidates.csv',index=False)
    w=frame.pivot(index='pair',columns='arm',values='welfare_loss');rr=[]
    for a,b in [('uniform','no_transfer'),('type_specific','uniform'),('central','no_transfer'),('central','fast_only')]:
        delta=(w[a]-w[b]).to_numpy();rng=np.random.default_rng(3971);bs=np.concatenate([rng.choice(delta,(50,len(delta))).mean(1) for _ in range(50)])
        rr.append(dict(candidate=a,ref=b,delta=delta.mean(),low=np.quantile(bs,.025),high=np.quantile(bs,.975)))
    pd.DataFrame(rr).to_csv(OUT/'game_contrasts.csv',index=False);print('complete',n//2,flush=True)
if __name__=='__main__':main()
