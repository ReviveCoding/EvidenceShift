from itertools import product
import shutil
import torch
from torch import nn
from shared import *
class DirectLSTM(nn.Module):
    def __init__(self,width,inputs):
        super().__init__()
        self.recurrent=nn.LSTM(inputs,width,batch_first=True)
        self.head=nn.Linear(width,1)
    def forward(self,x):
        states,_=self.recurrent(x)
        return self.head(states[:,-1,:]).squeeze(-1)
def response(a,kind,center,scale):
    y=a*scale+center
    if kind=='log1p':return np.expm1(np.clip(y,0,np.log1p(20000)))
    return np.clip(y,0,20000)
@torch.no_grad()
def forecast(model,X,kind,center,scale):
    model.eval()
    y=np.concatenate([model(X[idx:idx+1024]).numpy() for idx in range(0,len(X),1024)])
    return response(y,kind,center,scale)
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    d=panel();X,tm=matrices(d);seq=sequence(d,X)
    train=((d.split=='train')&d.event).to_numpy(copy=True);dev=((d.split=='dev')&d.event).to_numpy(copy=True)
    mu=seq[train].mean(axis=(0,1));sd=seq[train].std(axis=(0,1)).clip(1e-6)
    scaled=torch.from_numpy(((seq-mu)/sd).astype('float32'))
    trainx=scaled[train];devx=scaled[dev];obs=d.loc[train,'target_s'].to_numpy()
    plan=CFG['lstm'];cache=WORK/'lstm';cache.mkdir(parents=True,exist_ok=True)
    scores=[];winner=None;winning=np.inf
    for width,kind in product(plan['hidden'],plan['target']):
        yy=np.log1p(obs) if kind=='log1p' else obs;ctr,unit=yy.mean(),yy.std()
        target=torch.from_numpy(((yy-ctr)/unit).astype('float32'))
        preds={epoch:[] for epoch in plan['epochs']}
        for seed in plan['seeds']:
            torch.manual_seed(seed);gen=np.random.default_rng(seed)
            mdl=DirectLSTM(width,len(FEATS));opt=torch.optim.Adam(mdl.parameters(),lr=plan['lr'])
            for epoch in range(1,max(plan['epochs'])+1):
                mdl.train()
                for batch in np.array_split(gen.permutation(len(target)),int(np.ceil(len(target)/plan['batch_size']))):
                    opt.zero_grad();err=nn.functional.smooth_l1_loss(mdl(trainx[batch]),target[batch])
                    err.backward();nn.utils.clip_grad_norm_(mdl.parameters(),5.);opt.step()
                if epoch in preds:
                    pr=forecast(mdl,devx,kind,ctr,unit);preds[epoch].append(pr)
                    torch.save(mdl.state_dict(),cache/f'{width}-{kind}-{epoch}-{seed}.pt')
                    scores.append(dict(width=width,target=kind,epoch=epoch,seed=str(seed),dev_mae=dev_mae(d[dev],pr)))
            print('LSTM',width,kind,seed,flush=True)
        for epoch,raw in preds.items():
            score=dev_mae(d[dev],np.mean(raw,axis=0))
            scores.append(dict(width=width,target=kind,epoch=epoch,seed='ensemble',dev_mae=score))
            if score<winning:winner=(width,kind,epoch,ctr,unit);winning=score
    width,kind,epoch,ctr,unit=winner
    pred=d[KEY].copy();columns=[];dest=RESULT/'lstm_weights';dest.mkdir(exist_ok=True)
    put_json(dict(width=width,kind=kind,epoch=epoch,dev_mae=winning,seeds=plan['seeds'],target_center=ctr,target_scale=unit,x_mean=mu.tolist(),x_scale=sd.tolist(),temp_fill=tm),RESULT/'lstm_lock.json')
    for seed in plan['seeds']:
        model=DirectLSTM(width,len(FEATS));src=cache/f'{width}-{kind}-{epoch}-{seed}.pt'
        model.load_state_dict(torch.load(src,weights_only=True));shutil.copyfile(src,dest/f'seed{seed}.pt')
        col=f'lstm_seed{seed}';pred[col]=forecast(model,scaled,kind,ctr,unit);columns.append(col)
    pred['lstm']=pred[columns].to_numpy().mean(axis=1)
    write_table(pd.DataFrame(scores),RESULT/'lstm_selection.csv');write_table(pred,RESULT/'lstm_predictions.csv.gz')
if __name__=='__main__':main()
