"""Independent fresh-root tests for selective distillation and an enforceable subsidy budget."""
import json,time,pickle
import numpy as np,pandas as pd
from sklearn.tree import DecisionTreeClassifier
from study import HOME,OUT,MODELS,write,sha
import numeric as num
import game as market
from simulator import evaluate_actions
F=OUT/'followup';F.mkdir(exist_ok=True)
plan=json.loads((HOME/'config/followup.json').read_text());assert sha(HOME/'config/followup.json')==json.loads((HOME/'config/followup_lock.json').read_text())['sha256']
def leaves(c,tree):return tree.apply(num.X(c,True))
def ledger(d,price,sub):
    values=d['value'];promises=np.array(sub)[d['type']];n=len(values);w=np.zeros((n,2),bool);paid=np.zeros((n,2));acc=0.;balance=[]
    for i,(v,s) in enumerate(zip(values,promises)):
        available=.60*(i+1)-acc;offer=np.minimum(s,max(0,available));top=int(np.argmax(v+offer))
        if v[top]+offer[top]>price:
            w[i,top]=True;paid[i,top]=offer[top];acc+=offer[top]
        balance.append(.60*(i+1)-acc)
    assert min(balance)>=-1.e-8
    idx=np.where(w,3,1)[...,None]
    return dict(welfare_loss=(np.take_along_axis(d['cost'],idx,-1)[...,0]+.5*w).mean(1),subsidy=paid.mean(1),measured=w.mean(1),completion=np.take_along_axis(d['complete'],idx,-1)[...,0].mean(1),EOD=np.take_along_axis(d['fail'],idx,-1)[...,0].mean(1),remaining_budget=balance,profit=(price-.5)*w.sum(1))
def main():
    with (MODELS/'numeric.pkl').open('rb') as f:p,_,_,ref,ttl,*_=pickle.load(f)
    tr=num.scenario('TRAIN');dv=num.scenario('DEV');ca=num.scenario('CAL_A')
    rtr=num.base(tr,p,ref,ttl);tree=DecisionTreeClassifier(max_depth=7,min_samples_leaf=25,random_state=34).fit(num.X(tr,True),rtr)
    labels=tree.classes_[tree.tree_.value[:,0].argmax(1)]
    rdev=num.base(dv,p,ref,ttl);ld=leaves(dv,tree);nleaf=tree.tree_.node_count
    count=np.bincount(ld,minlength=nleaf);match=np.bincount(ld,weights=labels[ld]==rdev,minlength=nleaf);purity=match/np.maximum(1,count)
    clock=num.timing(dv,{'VoI7':lambda c:num.base(c,p,'VoI7',ttl),ref:lambda c:num.base(c,p,ref,ttl),'tree':lambda c:labels[leaves(c,tree)]})
    fees={k:.05*np.median(v)/np.median(clock['VoI7']) for k,v in clock.items()}
    RA=num.base(ca,p,ref,ttl);yc=evaluate_actions(ca,p)[0];ra=num.action_results(yc,RA,fees[ref]);li=leaves(ca,tree);candidates=[]
    for support in [10,20,35]:
        for threshold in [.95,.98,1.]:
            accept=(count>=support)&(purity>=threshold);use=accept[li];act=np.where(use,labels[li],RA)
            r=num.action_results(yc,act,fees['tree']+(~use)*fees[ref]);m=num.frame_rec(r)
            valid=bool(num.clopper(int(sum(r['fail'])),len(act))<=.02 and m['complete']>=ra['complete'].mean()-.01)
            candidates.append(dict(support=support,purity=threshold,feasible=valid,hit=use.mean(),**m))
    picked=min([r for r in candidates if r['feasible']] or candidates,key=lambda r:r['cost'])
    accepted=(count>=picked['support'])&(purity>=picked['purity'])
    mg=market.outcomes('TRAIN',p);cal=market.outcomes('CAL_A',p,mg);solutions=[]
    for a in market.SUB:
        for b in market.SUB:
            branches=[ledger(cal,price,[a,b]) for price in market.P]
            ip=int(np.argmax([z['profit'].mean() for z in branches]));branch=branches[ip]
            solutions.append(dict(low=a,high=b,price=float(market.P[ip]),welfare_loss=branch['welfare_loss'].mean(),subsidy=branch['subsidy'].mean()))
    top=min(solutions,key=lambda s:(s['welfare_loss'],s['subsidy'],s['low'],s['high']))
    write(F/'policy_lock.json',dict(time=time.time(),tree=picked,candidates=candidates,fees=fees,subsidy=top,seed=plan['numeric']['fresh_seed'],n=11000))
    num.SPEC['simulation']['seeds']['FINAL']=plan['numeric']['fresh_seed'];c=num.scenario('FINAL',11000);y=evaluate_actions(c,p)[0]
    rb=num.base(c,p,ref,ttl);le=leaves(c,tree);ok=accepted[le];act=np.where(ok,labels[le],rb)
    r=num.action_results(y,act,fees['tree']+(~ok)*fees[ref]);b=num.action_results(y,rb,fees[ref]);test=num.paired(r,b)
    write(F/'tree_results.json',dict(reference=ref,hit=ok.mean(),agreement_on_hits=float(np.mean(act[ok]==rb[ok])) if np.any(ok) else None,candidate=num.frame_rec(r),baseline=num.frame_rec(b),comparison=test))
    pd.DataFrame(dict(root=np.arange(len(ok)),fast_path=ok,ref_action=rb,candidate_action=act,ref_loss=b['cost'],cost=r['cost'],ref_EOD=b['fail'],EOD=r['fail'],ref_complete=b['complete'],complete=r['complete'])).to_csv(F/'tree_rows.csv.gz',index=False)
    d=market.outcomes('FINAL',p,mg,11000);original=json.loads((OUT/'game_lock.json').read_text())['strategies'];frames=[]
    fresh=ledger(d,top['price'],[top['low'],top['high']])
    def add(k,g):
        frames.append(pd.DataFrame({key:g[key] for key in ['welfare_loss','subsidy','measured','completion','EOD']}).assign(arm=k,pair=np.arange(len(d['type']))))
    add('capped',fresh)
    for name in ['type_specific','uniform','central','no_transfer']:
        price,sub,rule=original[name];add(name,market.allocate(d,price,sub,rule))
    z=pd.concat(frames);z.to_csv(F/'budget_rows.csv.gz',index=False)
    z.groupby('arm').mean(numeric_only=True).drop(columns='pair').to_csv(F/'budget_metrics.csv')
    w=z.pivot(index='pair',columns='arm',values='welfare_loss');delta=(w.capped-w.no_transfer).to_numpy()
    write(F/'budget_checks.json',dict(min_balance=min(fresh['remaining_budget']),total_allowed=.6*len(d['type']),actual_spend=2*sum(fresh['subsidy']),fresh_pairs=len(d['type']),mean_difference_vs_no_transfer=delta.mean(),dependence='A single chronological ledger links pairs. Per-pair iid confidence intervals would be invalid.'))
    print('complete',flush=True)
if __name__=='__main__':main()
