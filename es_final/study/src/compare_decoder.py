from pathlib import Path
import os,json,tempfile
import torch,numpy as np
from transformers import AutoConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer,Qwen3RotaryEmbedding
from stream_decode import Shards,weights,block
def main():
    here=Path(__file__).resolve().parents[1];raw=Path(os.environ.get('EVIDENCESHIFT_RAW',here.parent/'raw'))/'qwen_hf'
    torch.set_num_threads(1);r=Shards(raw);cfg=AutoConfig.from_pretrained(str(raw),local_files_only=True);cfg._attn_implementation='sdpa'
    details=[]
    with torch.inference_mode():
        for j in [0,14,27]:
            w=weights(r,j)
            with torch.device('meta'):ref=Qwen3DecoderLayer(cfg,layer_idx=j)
            ref.load_state_dict({k+'.weight':v for k,v in w.items()},assign=True);ref.eval();rope=Qwen3RotaryEmbedding(cfg,device='cpu')
            ids=torch.arange(16).reshape(2,8)+233;x=r.embedding(ids)
            pos=torch.arange(8)[None,:].expand(2,-1);mask=torch.ones(8,8,dtype=torch.bool).tril()[None,None].expand(2,-1,-1,-1)
            so=ref(x,position_embeddings=rope(x,pos),attention_mask=mask)
            k=np.zeros((2,8,8,128),np.uint16);v=k.copy()
            b=block(x,w,pos,mask,k,v,0,slice(0,2))
            k[:]=0;v[:]=0
            first=block(x[:,:7],w,pos[:,:7],mask[:,:,:7,:7],k,v,0,slice(0,2))
            last=block(x[:,7:],w,pos[:,7:],mask[:,:,7:,:],k,v,7,slice(0,2))
            abs_err=float((so.float()-b.float()).abs().max());incremental=float((so[:,-1:].float()-last.float()).abs().max())
            details.append(dict(layer=j,prefill_max_abs=abs_err,incremental_max_abs=incremental,hidden_scalars=so.numel()))
            print(details[-1],flush=True)
            assert abs_err<.05 and incremental<.05
    dest=here/'results/verification/decoder_layers.json';dest.write_text(json.dumps(details,indent=2)+'\n')
if __name__=='__main__':main()
