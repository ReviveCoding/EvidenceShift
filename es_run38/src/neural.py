import sys,time,json,os,hashlib
from collections import defaultdict
from data import *
import torch
from torch import nn
from torch.nn import functional as fn
torch.set_num_threads(1);torch.set_num_interop_threads(1)
SEEDS=[17,42,97]; MODES=['state15','state14','aux','moment','free','slow','fast','dense_direct','dense_two','tcn_direct','tcn_two','sparse_direct','sparse_two','sparseTC_direct','sparseTC_two','shuffled_L_direct','shuffled_tcn_direct']
SEL=[30,90,150,210]
def bank(cells):
    d,w=load(cells,True);n=len(w);ls=(d.landmark.to_numpy()//600).astype(int); idx=(d.wi.to_numpy(),ls)
    x=np.zeros((n,4,14),np.float32);x[idx]=d[FEAT].to_numpy(np.float32)
    y=np.full((n,4,6),np.nan,np.float32)
    y[idx]=np.column_stack([np.log(np.maximum(d.target_s,1.e-3)),np.log(np.maximum(d.Q,1.e-6)),np.log(np.maximum(d.Ibar,1.e-4)),d.ah/d.terminal,d.terminal,d.event.astype(float)])
    valid=np.zeros((n,4),bool);valid[idx]=True
    return d,w,x,y,valid
def norminfo(w,x,y,mask):
    idx=np.arange(w.shape[1])[None,:]<=np.max(np.where(mask,np.array(SEL)[None,:],0),axis=1)[:,None]
    def scale(a):
        med=np.nanmedian(a,axis=0);lo,hi=np.nanquantile(a,[.25,.75],axis=0)
        return np.nan_to_num(med).astype('f'),np.maximum(.01,np.nan_to_num(hi-lo)).astype('f')
    return [*scale(w[idx]),*scale(x[mask]),*scale(y[mask&(y[:,:,5]==1),:5])]
def prep(w,x,y,mask,n):
    a,b,c,e,t,s=n;zw=np.clip(np.nan_to_num((w-a)/b),-12,12).astype('f');zx=np.clip(np.nan_to_num((x-c)/e),-12,12).astype('f')
    yy=np.nan_to_num((y[:,:,:5]-t)/s).astype('f');known=mask&(y[:,:,5]==1);qgood=known&np.isfinite(y[:,:,1])&np.isfinite(y[:,:,2])
    return [torch.from_numpy(z) for z in (zw,zx,yy,mask,known,qgood,np.nan_to_num(w[:,:,[0,1,5,6,9]]).astype('f'),np.nan_to_num(x[:,:,7],nan=2).astype('f'))]
class Model(nn.Module):
 def __init__(self,mode):
    super().__init__();self.mode=mode;self.sparse=mode.startswith('sparse');self.tcn=('tcn' in mode or 'TC' in mode)
    self.state=mode in ['state15','state14','aux','moment','free','slow','fast']
    if self.tcn:
        target=4*32*(10+32+2)+33*16
        ch=min(range(5,40),key=lambda c:abs((3*10*c+c)+6*(3*c*c+c)-target))
        self.blocks=nn.ModuleList([nn.Conv1d(10 if i==0 else ch,ch,3,dilation=2**i) for i in range(7)])
        dim=ch
    else:self.rnn=nn.LSTM(10,32,batch_first=True);dim=32
    self.head=nn.Linear(dim+14+(2 if self.state else 0),6)
    if self.state:
        self.g=nn.Linear(dim,2);self.p0=nn.Linear(10,1)
        self.raw=nn.Parameter(torch.tensor([-2.94,-3.50,-3.0,0.,0.,0.]))
 def forward(self,w,x,raw,cap):
    if self.sparse:w=w[:,SEL]
    if self.tcn:
        h=w.transpose(1,2)
        for layer in self.blocks:
            z=fn.gelu(layer(fn.pad(h,(2*layer.dilation[0],0))))
            h=z+h if z.shape[1]==h.shape[1] else z
        h=h.transpose(1,2)
    else:h=self.rnn(w)[0]
    hl=h if self.sparse else h[:,SEL]
    if not self.state:return self.head(torch.cat((hl,x),-1)),None,None
    rr = self.raw
    cur = raw[:, :, 1]
    if self.mode == 'free':
        u, p = self.g(h).unbind(-1)
    else:
        if self.mode != 'fast':
            am = raw[:, :, 2]
            da = torch.diff(am, dim=1, prepend=torch.zeros_like(am[:, :1])).clamp_min(0)
            c = cap[:, 0].clamp(.1, 5)
            u = (fn.softplus(self.g(h)[:, :, 0]) * da / c[:, None]).cumsum(1)
        if self.mode == 'slow':
            p = torch.zeros_like(u)
        else:
            dt = raw[:, :, 4]
            tau = 1 + 3599 * torch.sigmoid(rr[0])
            resistance = fn.softplus(rr[1])
            prev = .2 * torch.tanh(self.p0(w[:, 0]).squeeze(-1))
            parts = []
            for start in range(0, h.shape[1], 32):
                window = slice(start, start + 32)
                a = dt[:, window].double() / tau
                cum = a.cumsum(1)
                upl = torch.exp(cum.clamp_max(650))
                one = -torch.expm1(-a)
                acc = (upl * one * resistance * cur[:, window]).cumsum(1)
                block = (torch.exp(-cum) * (prev[:, None] + acc)).float()
                prev = block[:, -1]
                parts.append(block)
            p = torch.cat(parts, 1)
            if self.mode == 'fast':
                u = torch.zeros_like(p)
    coordinates=torch.stack((u[:,SEL],p[:,SEL]),-1)
    vhat=4.18+.03*rr[4]*w[:,SEL,2]-fn.softplus(rr[3])*u[:,SEL]-p[:,SEL]-fn.softplus(rr[2])*cur[:,SEL]
    return self.head(torch.cat((hl,x,coordinates),-1)),coordinates,vhat
def loss(m,b,sc):
    w,x,y,exists,known,good,raw,cap=b;pred,states,v=m(w,x,raw,cap)
    if not good.any():return pred.sum()*0
    if not m.state:
        if m.mode.endswith('two'):return fn.smooth_l1_loss(pred[:,:,1:3][good],y[:,:,1:3][good])
        return fn.smooth_l1_loss(pred[:,:,0][known],y[:,:,0][known])
    loss=fn.smooth_l1_loss(pred[:,:,1:3][good],y[:,:,1:3][good])
    cm,cs=float(sc[4][3]),float(sc[5][3]);su=states[:,:,0]
    if m.mode!='fast':loss=loss+.25*fn.smooth_l1_loss(((su-cm)/cs)[good],y[:,:,3][good])
    loss=loss+.10*fn.smooth_l1_loss(((v-raw[:,SEL,0])/max(.05,float(sc[1][0])))[exists],torch.zeros_like(v[exists]))
    M=pred[:,:,4]
    if m.mode in ['state15','aux','free','slow','fast']:loss=loss+.25*(M[good]-y[:,:,4][good]).square().mean()
    if m.mode in ['state15','moment','free','slow','fast']:
        nextok=fn.pad(exists[:,1:],(0,1),value=False);future=fn.pad(M[:,1:],(0,1))
        inc=torch.where(nextok,future,y[:,:,4])-M
        valid=exists&(nextok|good);terms=[]
        for j in range(4):
            totals=valid[:,j]
            if totals.sum()<8:continue
            high=x[:,j,4]>=0
            masks=[totals&high,totals&~high];masks=masks if min(a.sum() for a in masks)>=8 else [totals]
            terms.extend(inc[:,j][a].mean().square() for a in masks)
        if terms:loss=loss+.10*torch.stack(terms).mean()
    return loss
@torch.no_grad()
def predset(model,tensors,d,sc):
    model.eval();states=[];outputs=[]
    for start in range(0,len(tensors[0]),192):
        w,x,y,ex,k,g,raw,cap=[t[start:start+192] for t in tensors]
        pp,st,vol=model(w,x,raw,cap);outputs.append(pp.numpy())
        if st is not None:states.append(np.concatenate((st.numpy(),vol.numpy()[:,:,None]),-1))
    pos=(d.wi.to_numpy(),(d.landmark.to_numpy()//600).astype(int));pp=np.concatenate(outputs)[pos];ym,ys=sc[4],sc[5]
    pp=pp[:,:5]*ys+ym
    if model.state or model.mode.endswith('two'):pred=3600*np.exp(np.clip(pp[:,1]-pp[:,2],-20,8))
    else:pred=np.exp(np.clip(pp[:,0],-8,16))
    a=[pred,pp[:,4]];a+=list(np.concatenate(states)[pos].T) if states else []
    return np.stack(a,axis=1).astype('f')
def shuffle(w,tag=117):
    w=w.copy();rng=np.random.default_rng(tag)
    for a in w:
        for lo,hi in [(0,31),(31,91),(91,151),(151,211)]:
            ix=np.flatnonzero(a[lo:hi,8]>0)+lo
            if len(ix)>1:a[ix,:3]=a[rng.permutation(ix),:3]
    return w
def fit(mode,seed,leave='all'):
    dest=HERE/'locks'/'neural'/f'{mode}_{seed}_{leave}';dest.mkdir(exist_ok=True,parents=True)
    end_epoch=36 if leave=='all' else int(json.loads((HERE/'locks'/'state15_choice.json').read_text())['epoch'])
    if (dest/f'{end_epoch}.pt').exists() and (dest/f'dev{end_epoch}.npz').exists():return
    cells=[c for c in F if c!=leave];train=bank(cells);dev=bank(V if leave=='all' else [leave])
    if mode.startswith('shuffled'):train=(train[0],shuffle(train[1]),*train[2:]);dev=(dev[0],shuffle(dev[1]),*dev[2:])
    sc=norminfo(*train[1:]);tr=prep(*train[1:],sc);dv=prep(*dev[1:],sc)
    torch.manual_seed(seed);model=Model(mode);optim=torch.optim.Adam(model.parameters(),lr=.001);rng=np.random.default_rng(seed)
    (dest/'scale.json').write_text(json.dumps([v.tolist() for v in sc]))
    start=time.perf_counter();log=[]
    for epoch in range(1,end_epoch+1):
        model.train()
        for batch in np.array_split(rng.permutation(len(tr[0])),int(np.ceil(len(tr[0])/128))):
            b=[t[batch] for t in tr]; optim.zero_grad();l=loss(model,b,sc);l.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optim.step()
        if epoch in [12,36]:
            pr=predset(model,dv,dev[0],sc);dd=dev[0].copy();dd['err']=abs(pr[:,0]-dd.target_s);score=dd[dd.event].groupby('cell').err.mean().mean()
            log.append(dict(epoch=epoch,dev_mae=score,wall_s=time.perf_counter()-start,parameters=sum(p.numel() for p in model.parameters())))
            tmp=dest/f'net{epoch}.tmp';torch.save(model.state_dict(),tmp);tmp.replace(dest/f'{epoch}.pt')
            np.savez_compressed(dest/f'dev{epoch}.npz',pr=pr);(dest/'training.json').write_text(json.dumps(log))
    print(mode,seed,leave,round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
    from tempfile import gettempdir
    import fcntl
    mode,sd=sys.argv[1],int(sys.argv[2]);leave=sys.argv[3] if len(sys.argv)>3 else 'all'
    stamp=hashlib.sha256(str(HERE).encode()).hexdigest()[:10]
    with open(os.path.join(gettempdir(),f'es38_{stamp}_{mode}_{sd}_{leave}.lock'),'w') as job:
        fcntl.flock(job,fcntl.LOCK_EX);fit(mode,sd,leave)
