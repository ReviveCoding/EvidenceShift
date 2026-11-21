"""Batched, memory-bounded greedy Qwen3 CPU inference on original BF16 parameters."""
from pathlib import Path
import json,struct,os,tempfile
import numpy as np
import torch
import torch.nn.functional as F
class Shards:
    def __init__(self,root):
        self.idx=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
        self.files={};self.meta={}
        for s in set(self.idx.values()):
            f=(root/s).open('rb');n=struct.unpack('<Q',f.read(8))[0]
            self.meta.update({k:(s,8+n+v['data_offsets'][0],v['shape']) for k,v in json.loads(f.read(n)).items() if k!='__metadata__'})
            self.files[s]=f
    def rows(self,k,start=None,end=None):
        s,offset,shape=self.meta[k];f=self.files[s];start=0 if start is None else start;end=shape[0] if end is None else end
        length=int(np.prod(shape[1:],dtype=np.int64))*2
        data=np.memmap(f,dtype='<u2',mode='c',offset=offset+start*length,shape=(end-start,*shape[1:]))
        return torch.from_numpy(data).view(torch.bfloat16)
    def embedding(self,ids):
        uniq,inv=np.unique(ids.numpy(),return_inverse=True);emb=torch.stack([self.rows('model.embed_tokens.weight',int(i),int(i+1))[0] for i in uniq])
        return emb[torch.as_tensor(inv.reshape(ids.shape)).long()]
def rms(x,w):
    return w*(x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)).to(x.dtype)
def rot(x,cos,sin):
    a,b=x.chunk(2,dim=-1);rr=torch.cat((-b,a),dim=-1);return x*cos+rr*sin
def weights(r,j):
    p=f'model.layers.{j}.'
    return {k:r.rows(p+k+'.weight') for k in ['input_layernorm','post_attention_layernorm','self_attn.q_norm','self_attn.k_norm','self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj']}
def block(x,W,pos,mask,K,V,offset,group):
    b,l,_=x.shape;h=rms(x,W['input_layernorm'])
    linear=lambda key:F.linear(h,W['self_attn.'+key+'_proj'])
    q=rms(linear('q').reshape(b,l,16,128),W['self_attn.q_norm']).transpose(1,2)
    k=rms(linear('k').reshape(b,l,8,128),W['self_attn.k_norm']).transpose(1,2)
    v=linear('v').reshape(b,l,8,128).transpose(1,2).contiguous()
    inv=1/(1000000.**(torch.arange(0,128,2,dtype=torch.float32)/128));theta=pos.float()[:,:,None]*inv
    angles=torch.cat([theta,theta],-1)[:,None,:,:];cs,sn=angles.cos().to(x.dtype),angles.sin().to(x.dtype)
    q,k=rot(q,cs,sn),rot(k,cs,sn)
    K[group,:,offset:offset+l,:]=k.contiguous().view(torch.uint16).numpy();V[group,:,offset:offset+l,:]=v.contiguous().view(torch.uint16).numpy()
    if offset:
        k=torch.from_numpy(np.array(K[group,:,:offset+l,:],copy=True)).view(torch.bfloat16)
        v=torch.from_numpy(np.array(V[group,:,:offset+l,:],copy=True)).view(torch.bfloat16)
    att=F.scaled_dot_product_attention(q,k.repeat_interleave(2,dim=1),v.repeat_interleave(2,dim=1),attn_mask=mask,dropout_p=0.)
    x=x+F.linear(att.transpose(1,2).contiguous().reshape(b,l,-1),W['self_attn.o_proj'])
    h=rms(x,W['post_attention_layernorm'])
    return x+F.linear(F.silu(F.linear(h,W['mlp.gate_proj']))*F.linear(h,W['mlp.up_proj']),W['mlp.down_proj'])
def greed(r,h):
    h=rms(h,r.rows('model.norm.weight'));n=h.shape[0];best=torch.full((n,),-torch.inf);idx=torch.zeros(n,dtype=torch.long)
    for i in range(0,151936,4096):
        w=r.rows('lm_head.weight',i,min(151936,i+4096));v,j=F.linear(h,w).float().max(-1);m=v>best;idx[m]=i+j[m];best[m]=v[m]
    return idx
@torch.inference_mode()
def decode(tok,texts,root):
    torch.set_num_threads(min(4,len(os.sched_getaffinity(0))));torch.set_num_interop_threads(1)
    r=Shards(root);enc=tok(texts,return_tensors='pt',padding=True,add_special_tokens=False)
    ids=enc.input_ids;valid=enc.attention_mask.bool();b,lp=ids.shape;max_ste=64
    pos0=(valid.long().cumsum(-1)-1).clamp(min=0);all_valid=valid.clone();gen=[[] for i in range(b)];done=np.zeros(b,bool)
    spill=Path(os.environ.get('ES_SPILL',Path(root).resolve().parent/'es_kv_work'));spill.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='es-kv-',dir=spill) as temp:
        sz=(b,8,lp+max_ste,128);paths=[(Path(temp)/('k'+str(j)),Path(temp)/('v'+str(j))) for j in range(28)]
        for step in range(max_ste):
            offset=0 if step==0 else lp+step-1;h=r.embedding(ids);l=h.shape[1]
            pos=pos0 if step==0 else (valid.sum(1)+step-1)[:,None]
            if step:all_valid=torch.cat((all_valid,torch.ones(b,1,dtype=torch.bool)),dim=1)
            mask=(torch.arange(offset+l)[None,:]<=torch.arange(offset,offset+l)[:,None])[None,None,:,:]&all_valid[:,None,None,:]
            for j,(pk,pv) in enumerate(paths):
                W=weights(r,j);mode='w+' if step==0 else 'r+'
                K=np.memmap(pk,mode=mode,dtype='<u2',shape=sz);V=np.memmap(pv,mode=mode,dtype='<u2',shape=sz)
                batch=4 if step==0 else b
                for i in range(0,b,batch):
                    sl=slice(i,min(b,i+batch));h[sl]=block(h[sl],W,pos[sl],mask[sl],K,V,offset,sl)
                del K,V,W
            out=greed(r,h[:,-1]);del h
            for j,token in enumerate(out.tolist()):
                if done[j]:continue
                if token in (151645,151643):done[j]=True
                else:gen[j].append(token)
            print('decoded token',step+1,'finished',done.sum(),flush=True)
            if done.all():break
            ids=out[:,None]
    return [tok.decode(v,skip_special_tokens=True) for v in gen]
