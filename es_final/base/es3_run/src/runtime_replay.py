"""Time the entire distilled routing path with fallback on the same held-out requests."""
import os,time,pickle,json
import numpy as np,pandas as pd
from sklearn.tree import DecisionTreeClassifier
from study import OUT,MODELS,write
import numeric as num
F=OUT/'followup'
def main():
    with (MODELS/'numeric.pkl').open('rb') as f:p,_,_,ref,ttl,*_=pickle.load(f)
    saved=json.loads((F/'policy_lock.json').read_text());tr=num.scenario('TRAIN');dv=num.scenario('DEV')
    tree=DecisionTreeClassifier(max_depth=7,min_samples_leaf=25,random_state=34).fit(num.X(tr,True),num.base(tr,p,ref,ttl))
    labels=tree.classes_[tree.tree_.value[:,0].argmax(1)];le=tree.apply(num.X(dv,True));length=tree.tree_.node_count
    count=np.bincount(le,minlength=length);hit=np.bincount(le,weights=labels[le]==num.base(dv,p,ref,ttl),minlength=length)
    valid=(count>=saved['tree']['support'])&(hit/np.maximum(count,1)>=saved['tree']['purity'])
    num.SPEC['simulation']['seeds']['FINAL']=saved['seed'];final=num.scenario('FINAL',saved['n'])
    def fast(v):
        leaf=tree.apply(num.X(v,True))[0]
        if valid[leaf]:return int(labels[leaf])
        return int(num.base(v,p,ref,ttl)[0])
    def reference(v):return int(num.base(v,p,ref,ttl)[0])
    rng=np.random.default_rng(6971);indices=rng.choice(final['n'],1024,replace=False)
    true=pd.read_csv(F/'tree_rows.csv.gz').set_index('root');rows=[];anchors=[]
    prev=os.sched_getaffinity(0);os.sched_setaffinity(0,{max(prev)})
    try:
        for idx in indices[:10]:v=num.subset(final,[idx]);fast(v);reference(v)
        for t in range(3):
            for idx in rng.permutation(indices):
                v=num.subset(final,[idx])
                if t==0 and len(anchors)<100:
                    start=time.thread_time_ns();num.base(v,p,'VoI7',ttl);anchors.append(time.thread_time_ns()-start)
                order=['candidate','reference'] if rng.random()<.5 else ['reference','candidate']
                for name in order:
                    fn=fast if name=='candidate' else reference
                    w=time.perf_counter_ns();s=time.thread_time_ns();a=fn(v);cpu=time.thread_time_ns()-s;wall=time.perf_counter_ns()-w
                    benchmark=true.at[idx,'candidate_action' if name=='candidate' else 'ref_action']
                    assert a==benchmark
                    rows.append(dict(root=idx,trial=t,arm=name,hit=bool(true.at[idx,'fast_path']),thread_ns=cpu,wall_ns=wall))
    finally:os.sched_setaffinity(0,prev)
    d=pd.DataFrame(rows);d.to_csv(F/'runtime_requests.csv.gz',index=False)
    report={}
    for metric in ['thread_ns','wall_ns']:
        w=d.groupby(['root','arm'])[metric].median().unstack()
        delta=(w.candidate-w.reference).to_numpy();bs=rng.choice(delta,(3000,len(delta))).mean(1)
        report[metric]=dict(mean_reference=w.reference.mean(),mean_candidate=w.candidate.mean(),percent_change=100*(w.candidate.mean()/w.reference.mean()-1),median_reference=w.reference.median(),median_candidate=w.candidate.median(),delta_ci95=np.quantile(bs,[.025,.975]).tolist())
    write(F/'runtime.json',dict(roots=len(indices),repeats=3,hit_rate=true.loc[indices,'fast_path'].mean(),VoI7_thread_ns=np.median(anchors),results=report))
if __name__=='__main__':main()
