"""Common physical and learned features for conventional tree regressors and archived model replay."""
import joblib
import torch
from torch import nn
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import gamma
from sklearn.model_selection import LeaveOneGroupOut
from shared import *
NAMES=['circuit_s','gamma_p95_load_s','gamma_p50_load_s','gamma_p05_load_s','progress_s']
def physics(d,x,weights):
    grid=(np.linspace(.04,1.,33),np.linspace(.5,4.5,17),np.array([10.,22.,38.]),np.array([2.2,2.5,2.7,3.,3.2]))
    with np.load(INPUT/'progpy_tables.npz') as curves: interpolate=RegularGridInterpolator(grid,curves['circuit'])
    soc=np.clip(1-d.ah/d.previous_cap,.04,1);i=d.i300.clip(.5,4.5)
    def circuit(z):
        return interpolate(np.column_stack([z,i,np.clip(x[:,5],10,38),d.cutoff.clip(2.2,3.2)]))
    cn=np.clip(circuit(soc)*d.previous_cap/(np.maximum(circuit(np.ones(len(d))),3)*i/3600),0,14400)
    moments=weights['gamma'];pop,spread=np.transpose(np.asarray(moments)[d.variable.to_numpy().astype(int)])
    a=d.i300.to_numpy();mean=.7*np.maximum(.15,a)+.3*pop
    cv=np.clip((.65*spread+.35*np.abs(d.i60.to_numpy()-a))/mean,.06,1.2);shape=1/cv**2
    charge=np.maximum(.01,d.previous_cap-d.ah)*3600
    return np.column_stack([cn]+[np.clip(charge/gamma.ppf(q,shape,scale=mean/shape),0,20000) for q in [.95,.5,.05]])
def architecture(cols):
    return nn.LSTM(cols,16,batch_first=True),nn.Linear(16,1)
def forward(s,enc,head):return head(enc(s)[0][:,-1]).flatten().sigmoid()
def learn_fold(s,d,train):
    torch.manual_seed(407)
    trainx=s[train];mu=trainx.mean((0,1));sd=trainx.std((0,1)).clip(1.e-6)
    encoder,head=architecture(s.shape[-1]);opt=torch.optim.Adam([*encoder.parameters(),*head.parameters()],lr=.005)
    t=d.t.to_numpy();y=d.target_s.to_numpy()
    duration=np.median((t+y)[train[d.variable.to_numpy()[train]==0]])
    progress=torch.from_numpy((t/(t+y)).astype('float32'))
    xs=torch.from_numpy((s-mu)/sd);rng=np.random.default_rng(407)
    for epoch in range(12):
        for idx in np.array_split(rng.permutation(train),max(1,len(train)//192)):
            opt.zero_grad();err=(forward(xs[idx],encoder,head)-progress[idx]).square().mean()
            err.backward();opt.step()
    return dict(mu=mu,scale=sd,encoder=encoder.state_dict(),head=head.state_dict(),reference_seconds=duration)
@torch.no_grad()
def infer(seq,w):
    enc,head=architecture(seq.shape[-1]);enc.load_state_dict(w['encoder']);head.load_state_dict(w['head'])
    seq=torch.from_numpy((seq-w['mu'])/w['scale'])
    return np.concatenate([forward(part,enc,head).numpy() for part in seq.split(768)])*w['reference_seconds']
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    w=joblib.load(INPUT/'es_aug_last.joblib');d=panel();x,tm=matrices(d)
    assert abs(w['temp_median']-tm)<1e-6
    physical=physics(d,x,w); seq=sequence(d,x[:,1:])
    idx=np.flatnonzero((d.split=='train')&d.event)
    full=infer(seq,w['lstm']);out=full.copy()
    for tr,va in LeaveOneGroupOut().split(idx,groups=d.cell.to_numpy()[idx]):
        out[idx[va]]=infer(seq[idx[va]],learn_fold(seq,d,idx[tr]))
    rich=d[KEY].copy();rich[NAMES]=np.column_stack([physical,out]);write_table(rich,RESULT/'matched_features.csv.gz')
    # The deployed weights and information available at the landmark determine predictions.
    models=w['trees'];xp=np.column_stack([x,physical]);v=d.variable.to_numpy().astype(bool)
    direct=models['direct'].predict(xp).clip(0,20000)
    residual=(physical[:,0]+models['residual'].predict(xp)).clip(0,20000)
    progress=models['progress'].predict(np.column_stack([x,full])).clip(0,20000)
    route=np.where(v,progress,residual);gatew=np.array([w['routing'][int(a)] for a in (2*v+(d.i300>=2.5).to_numpy())])
    pred=route*(1-gatew)+direct*gatew
    ref=read_table(INPUT/'locked_references.csv.gz');assert d[KEY].equals(ref[KEY])
    diff=pd.Series(np.abs(ref.es.to_numpy()-pred)).groupby(d.split).agg(['size','mean','max']).reset_index()
    write_table(diff,RESULT/'frozen_weight_replay.csv')
    print(diff.to_string(index=False),flush=True)
if __name__=='__main__':main()
