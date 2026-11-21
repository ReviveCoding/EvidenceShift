"""Checkpoint each transformer layer on disk, then verify draft tokens with greedy BF16 logits."""
from pathlib import Path
import os,json,sys,gc,ctypes,time,hashlib
import numpy as np,torch
from tokenizers import Tokenizer
from stream_decode import Shards,weights,block
from spec_decode import verify,greed
def atom(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value));tmp.replace(path)
def trim():
    gc.collect()
    try:ctypes.CDLL(None).malloc_trim(0)
    except AttributeError:pass
class FastTok:
    def __init__(self,r):self.t=Tokenizer.from_file(str(r/'tokenizer.json'))
    def __call__(self,data,**kwargs):
        return {'input_ids':[x.ids for x in self.t.encode_batch(data,add_special_tokens=False)]}
    def decode(self,ids,skip_special_tokens=True):return self.t.decode(ids,skip_special_tokens=skip_special_tokens)
@torch.inference_mode()
def main():
    here=Path(__file__).resolve().parents[1];work=Path(os.environ.get('ES_TEXT_WORK',here.parent/'text_work'));raw=Path(os.environ.get('EVIDENCESHIFT_RAW',here.parent/'raw'))/'qwen_hf'
    records=Path(os.environ.get('ES_BASE',here.parent/'base'))/'es3_run/results/qwen/base_model_source.json'
    file_digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    identity=dict(inputs=file_digest(work/'inputs.json'),source_record=file_digest(records),index=file_digest(raw/'model.safetensors.index.json'),engine='qwen3-bf16-greedy-v1')
    ident=work/'identity.json'
    if ident.exists() and json.loads(ident.read_text())!=identity:raise ValueError('Mismatched input or model checkpoint; choose a fresh ES_TEXT_WORK')
    if not ident.exists():atom(ident,identity)
    ncpu=min(int(os.environ.get('ES_GENERATION_THREADS','3')),len(os.sched_getaffinity(0)));torch.set_num_threads(ncpu);torch.set_num_interop_threads(1)
    data=json.loads((work/'inputs.json').read_text());ids=torch.tensor(data['ids']);valid=torch.tensor(data['mask'],dtype=torch.bool)
    b,l=ids.shape;cache=(b,8,l+64,128);act=(b,l,2048);r=Shards(raw)
    progress=work/'prefill.json';cursor=json.loads(progress.read_text()) if progress.exists() else {'layer':-1,'row':0}
    if cursor['layer']==-1:
        h=np.memmap(work/'hidden0',dtype='<u2',mode='w+',shape=act)
        for i in range(b):h[i]=r.embedding(ids[i:i+1])[0].contiguous().view(torch.uint16).numpy()
        h.flush();del h;trim();cursor={'layer':0,'row':0};atom(progress,cursor)
    pos=(valid.long().cumsum(-1)-1).clamp(min=0);tri=torch.ones(l,l,dtype=torch.bool).tril()
    for j in range(cursor['layer'],28):
        start=cursor['row'] if j==cursor['layer'] else 0
        W=weights(r,j)
        h0=np.memmap(work/('hidden'+str(j%2)),dtype='<u2',mode='r',shape=act)
        mode='r+' if start else 'w+'
        h1=np.memmap(work/('hidden'+str((j+1)%2)),dtype='<u2',mode=mode,shape=act)
        K=np.memmap(work/('k'+str(j)),dtype='<u2',mode=mode,shape=cache);V=np.memmap(work/('v'+str(j)),dtype='<u2',mode=mode,shape=cache)
        i=start
        while i<b:
            early=j<11 or (j==11 and i<8)
            nr=int(os.environ.get('ES_ROWS_PER_BLOCK',1 if early else 2))
            threads=min(int(os.environ.get('ES_GENERATION_THREADS',3 if early else 4)),len(os.sched_getaffinity(0)))
            if torch.get_num_threads()!=threads:torch.set_num_threads(threads)
            end=min(b,i+nr);s=slice(i,end);x=torch.from_numpy(np.array(h0[s],copy=True)).view(torch.bfloat16)
            mask=tri[None,None,:,:]&valid[s,None,None,:]
            y=block(x,W,pos[s],mask,K,V,0,s)
            h1[s]=y.contiguous().view(torch.uint16).numpy();del x,y
            atom(progress,{'layer':j,'row':end});i=end
        K.flush();V.flush();h1.flush()
        del W,h0,h1,K,V;trim();cursor={'layer':j+1,'row':0};atom(progress,cursor)
        print('finished prompt layer',j+1,flush=True)
    out=work/'greedy.json'
    if out.exists() and all(json.loads(out.read_text())['done']):return
    archive=Path(os.environ.get('ES_BASE',here.parent/'base'))/'es3_run/results/documents/qwen_json_records.jsonl'
    verify(FastTok(raw),data['texts'],data['queries'],raw,work,archive,out,encoded=(ids,valid))
if __name__=='__main__':main()
