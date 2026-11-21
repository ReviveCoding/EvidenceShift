"""Rank-16 Qwen output LoRA on a restricted, multi-call battery tool grammar."""
import copy,json,pickle,time,argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from common import RESULT,WORK,ROOT,digest,write_json
from agent_state import AgentPanel,KEYS,TOKENS,MASK
from simulator import CFG,make,evaluate_actions,Prediction
from run_policy import Learner,metrics,compare
torch.set_num_threads(1)
SEEDS=[17,29,43]; OUT=RESULT/'posttraining';OUT.mkdir(exist_ok=True)
class Actor(nn.Module):
    def __init__(self,H,Z,seed):
        super().__init__(); self.register_buffer('H',H);self.register_buffer('Z',Z);self.register_buffer('mask',torch.from_numpy(MASK.copy()),persistent=False)
        gen=torch.Generator().manual_seed(seed)
        self.A=nn.Parameter(torch.randn(H.shape[1],16,generator=gen)/np.sqrt(H.shape[1]))
        self.B=nn.Parameter(torch.zeros(16,8))
    def forward(self,s):
        return (self.Z[s]+(self.H[s]@self.A)@self.B).masked_fill(~self.mask[s],-1e8)
def arrays():
    v=np.load(RESULT/'qwen_states.npz');return torch.from_numpy(v['hidden'].astype('float32')),torch.from_numpy(v['logits'].astype('float32'))
def save(actor,path):np.savez_compressed(path,A=actor.A.detach().numpy(),B=actor.B.detach().numpy())
def loadactor(H,Z,seed,arm):
    pol=Actor(H,Z,seed)
    if arm!='B0':
        z=np.load(OUT/f'{arm}_{seed}.npz');pol.A.data.copy_(torch.from_numpy(z['A']));pol.B.data.copy_(torch.from_numpy(z['B']))
    return pol
def panel(split):
    with (WORK/'policy.pkl').open('rb') as f:pred,learner,sel=pickle.load(f)
    return AgentPanel(make(split),pred,learner,sel['penalty'])
def demos(train,clean):
    rng=np.random.default_rng(698031 if clean else 698029);c=train.c;rows=[]
    for flag,count in [(False,1400),(True,600)]:
        idx=np.where(c['doc']==flag)[0]; weight=None
        if clean:
            difficult=(c['quality'][idx]>.09)|(np.abs(c['cache'][idx,0]-c['work'][idx])<5)
            weight=1+.7*difficult;weight=weight/weight.sum()
        chosen=rng.choice(idx,count,replace=not clean,p=weight)
        for r in chosen:
            fut=int(rng.integers(4));trace=train.teacher_trace(int(r),flag,fut)
            rows.append({'root':int(r),'future':fut,'contract':flag,'trace':trace})
    rng.shuffle(rows);return rows
def sft(actor,dem,seed):
    states,targets=map(np.array,zip(*[pair for row in dem for pair in row['trace']]))
    x=torch.from_numpy(states);y=torch.from_numpy(targets);opt=torch.optim.AdamW([actor.A,actor.B],lr=.0015,weight_decay=.002)
    rng=np.random.default_rng(seed);losses=[]
    for epoch in range(4):
        inds=rng.permutation(len(x));s=0.
        for start in range(0,len(inds),128):
            ids=inds[start:start+128];loss=nn.functional.cross_entropy(actor(x[ids]),y[ids])
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(actor.parameters(),1.);opt.step();s+=float(loss.detach())*len(ids)
        losses.append(s/len(x))
    return losses,len(x)*4
def probs(actor):
    with torch.no_grad():return actor(torch.arange(len(KEYS))).softmax(-1).numpy()
def select(probsrow,rng,greedy):
    return int(np.argmax(probsrow)) if greedy else int(rng.choice(8,p=probsrow.astype(np.float64)/probsrow.sum(dtype=np.float64)))
def rollout(panel,dist,root,future,rng,greedy=False,allow=True):
    c=panel.c;s=int(panel.infos[root,0]);trace=[];p=dist[s].copy()
    if not allow:
        p[4]=0;p/=p.sum()
    a=select(p,rng,greedy);trace.append((s,a))
    read=(a==4)
    if read:
        s=int(panel.infos[root,1]);a=select(dist[s],rng,greedy);trace.append((s,a))
    assert 0<=a<4
    s=int(panel.keys[root,int(read),future,a]);term=select(dist[s],rng,greedy);trace.append((s,term));b=term-5
    res={k:v[root,int(read),future,a,b].item() for k,v in panel.rewards.items()}
    res.update(action=a,plan=b,doc_read=bool(read),calls=len(trace),cost=float(res['cost'])+.01*len(trace)/1000)
    return trace,res
def grpo(actor,train,seed,fee):
    # Local on-policy GRPO. Each prompt group shares its independently drawn future.
    # Both reward arms receive the same 128 roots/futures, sampling seeds and S1 checkpoint.
    rng=np.random.default_rng(18409+seed); roots=rng.choice(train.c['n'],128,replace=False);futs=rng.integers(4,size=128)
    ref=probs(actor).clip(1e-30,1);opt=torch.optim.AdamW([actor.A,actor.B],lr=.00018,weight_decay=.002);log=[];zeros=0
    for start in range(0,128,8):
        before=probs(actor);xx=[];aa=[];adv=[];old=[];weights=[]
        for j in range(start,start+8):
            paths=[];rewards=[]
            for g in range(4):
                trace,rec=rollout(train,before,roots[j],futs[j],rng);paths.append(trace)
                reward=-(rec['cost'] if fee else rec['energy']+20*rec['unserved']+100*rec['fail'])
                rewards.append(reward);log.append(dict(group=j,rollout=g,root=int(roots[j]),future=int(futs[j]),reward=reward,
                    cost=rec['cost'],action=rec['action'],plan=rec['plan'],calls=rec['calls'],fee=fee))
            std=np.std(rewards);zeros+=int(std<1e-9);arr=(rewards-np.mean(rewards))/max(std,1e-8)
            for trace,val in zip(paths,arr):
                for state,act in trace:
                    xx.append(state);aa.append(act);adv.append(val);old.append(np.log(max(before[state,act],1e-30)));weights.append(1/len(trace))
        X=torch.tensor(xx);A=torch.tensor(aa);V=torch.tensor(adv,dtype=torch.float32);O=torch.tensor(old,dtype=torch.float32)
        W=torch.tensor(weights,dtype=torch.float32);R=torch.tensor(np.log(ref[xx,aa]),dtype=torch.float32)
        for _ in range(2):
            lp=actor(X).log_softmax(-1)[torch.arange(len(X)),A];ratio=(lp-O).exp()
            clipped=torch.minimum(ratio*V,ratio.clamp(.8,1.2)*V)
            delta=(R-lp).clamp(-15,15);kl=delta.exp()-delta-1
            loss=((-clipped+.02*kl)*W).sum()/32
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(actor.parameters(),1.);opt.step()
    return log,zeros
def train_all():
    start=time.time();H,Z=arrays();tr=panel('TRAIN')
    ds=[demos(tr,False),demos(tr,True)]
    for j,d in enumerate(ds):
        with (OUT/f'D{j}.jsonl').open('w') as fp:
            for row in d:fp.write(json.dumps(row)+'\n')
    assert [sum(len(row['trace']) for row in d) for d in ds]==[4600,4600]
    logs=[];roll=[]
    for seed in SEEDS:
        s1=None
        for arm,d in zip(['S0','S1'],ds):
            a=Actor(H,Z,seed);loss,count=sft(a,d,seed);save(a,OUT/f'{arm}_{seed}.npz')
            logs.append(dict(arm=arm,seed=seed,n_examples=len(d),unique_roots=len(set(r['root'] for r in d)),supervised_action_tokens=count,loss_by_epoch=loss))
            if arm=='S1':s1=a
        for arm,fee in [('R0',False),('R1',True)]:
            a=copy.deepcopy(s1);rr,zeros=grpo(a,tr,seed,fee);save(a,OUT/f'{arm}_{seed}.npz')
            for row in rr:row.update(seed=seed,arm=arm)
            roll+=rr;logs.append(dict(arm=arm,seed=seed,groups=128,group_size=4,zero_variance_groups=zeros,optimizer_steps=32))
    pd.DataFrame(roll).to_csv(OUT/'grpo_rollouts.csv.gz',index=False)
    hashes={p.name:digest(p) for p in list(OUT.glob('*.npz'))+[RESULT/'qwen_states.npz',ROOT/'src/posttrain.py',ROOT/'src/agent_state.py',ROOT/'src/embeddings.py']}
    write_json(OUT/'checkpoint_lock.json',dict(seeds=SEEDS,rank=16,target='eight selected output-head rows',SFT_epochs=4,actions_per_SFT_epoch=4600,GRPO_beta=.02,GRPO_clip=.2,
       training=logs,sha256=hashes,elapsed_seconds=time.time()-start,time_unix=time.time(),base='Qwen3-1.7B NF4 linear layers, frozen embeddings and trunk'))
    print('posttraining locked',len(roll),'rollouts',round(time.time()-start,1),'s',flush=True)
def eval_rows(P,actor,arm,seed,allow=True):
    dist=probs(actor);rng=np.random.default_rng(447);out=[]
    for r in range(P.c['n']):
        trace,rec=rollout(P,dist,r,0,rng,greedy=True,allow=allow)
        rec.update(episode=f"{P.c['split']}-{r:04d}",condition=int(P.c['cat'][r]),doc_required=bool(P.c['doc'][r]),policy=arm,seed=seed,trace=''.join(TOKENS[a] for s,a in trace))
        out.append(rec)
    return pd.DataFrame(out)
def ppaired(v):
    rng=np.random.default_rng(1919);n=len(v);count=0;obs=abs(v.mean())
    for j in range(100):
        signs=rng.choice([1.,-1.],size=(100,n));count+=int((np.abs(np.mean(signs*v,axis=1))>=obs-1e-12).sum())
    return (count+1)/10001
def evaluate(split):
    H,Z=arrays();count=CFG['n'][split];P=panel(split);bundles=[];no_docs=None
    lock=json.loads((OUT/'checkpoint_lock.json').read_text())
    for path in OUT.glob('*.npz'):assert digest(path)==lock['sha256'][path.name]
    for seed in SEEDS:
        for arm in (['B0','S0','S1','R0','R1'] if seed==17 else ['S0','S1','R0','R1']):
            actor=loadactor(H,Z,seed,arm);z=eval_rows(P,actor,arm,seed);bundles.append(z)
            if seed==17 and arm=='R1':no_docs=eval_rows(P,actor,'R1_no_doc',seed,False)
    full=pd.concat(bundles+[no_docs],ignore_index=True);full.to_csv(OUT/f'{split.lower()}_agent_episodes.csv.gz',index=False,float_format='%.9g')
    mm=[]
    for seed,g in full.groupby('seed'):
        s=metrics(g);s['seed']=seed;mm.append(s)
    pd.concat(mm).to_csv(OUT/f'{split.lower()}_agent_metrics.csv',index=False)
    focus=full[full.seed==17];diff=[];ps=[]
    for exp,a,b in [('E4','R1','B0'),('E5','S1','S0'),('E6','R1','R0'),('E7','R1','R1_no_doc')]:
        ca=focus[focus.policy==a];co=focus[focus.policy==b];res=compare(ca,co);v=ca.cost.to_numpy()-co.cost.to_numpy()
        p=ppaired(v);ps.append(p);res.update(experiment=exp,candidate=a,comparison=b,paired_randomization_p=p);diff.append(res)
    order=np.argsort(ps);bound=0.
    for pos,j in enumerate(order):bound=max(bound,(len(ps)-pos)*ps[j]);diff[j]['holm_p']=min(1.,bound)
    write_json(OUT/f'{split.lower()}_agent_contrasts.json',diff)
    if split=='FINAL':
        numeric=pd.read_csv(RESULT/'final_episodes.csv.gz')
        ref=json.loads((RESULT/'calibration_lock.json').read_text())['selection']['reference']
        out={k:compare(focus[focus.policy=='R1'],numeric[numeric.policy==k]) for k in [ref,'learned']}
        write_json(OUT/'agent_numeric_comparison.json',out)
        focus.groupby(['policy','doc_required']).agg(n=('episode','size'),completion=('complete','mean'),failure=('fail','mean'),cost=('cost','mean'),doc_read=('doc_read','mean')).to_csv(OUT/'agent_scope_slices.csv')
    print(split,'Qwen assessments',len(full),flush=True)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='train':train_all()
    else:evaluate(sys.argv[1])
