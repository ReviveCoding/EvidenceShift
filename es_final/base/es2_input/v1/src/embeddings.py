"""Exact NF4-block rounding on the frozen trunk; materialize BF16 for CPU matrix multiplication."""
import os, time, json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from common import RAW,RESULT,WORK,write_json,digest
from agent_state import KEYS,TOKENS,SYSTEM,prompt
LEVELS=[-1.,-.6961928009986877,-.5250730514526367,-.39491748809814453,-.28444138169288635,-.18477343022823334,-.09105003625154495,0.,.07958029955625534,.16093020141124725,.24611230194568634,.33791524171829224,.44070982933044434,.5626170039176941,.7229568362236023,1.]
def main():
    torch.set_num_threads(6);torch.set_num_interop_threads(1)
    path=str(RAW/'qwen_hf');start=time.time()
    model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,local_files_only=True,attn_implementation='sdpa').eval()
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True);tok.padding_side='left'
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    code=torch.tensor(LEVELS);mids=(code[:-1]+code[1:])/2
    quant_count=0;param_count=0;max_err=0.
    with torch.no_grad():
        for name,module in model.model.named_modules():
            if not isinstance(module,torch.nn.Linear):continue
            arr=module.weight.data.view(-1)
            assert arr.numel()%64==0
            for s in range(0,arr.numel(),1048576):
                piece=arr[s:s+1048576];v=piece.float().view(-1,64);scale=v.abs().amax(dim=1,keepdim=True).clamp_min(1e-12)
                quant=code[torch.bucketize(v/scale,mids)]*scale
                max_err=max(max_err,float((quant-v).abs().max()));piece.copy_(quant.flatten().to(piece.dtype))
            quant_count+=1;param_count+=arr.numel()
    print('NF4 rounded',quant_count,param_count,'in',round(time.time()-start,1),'s',flush=True)
    ids=[tok.encode(a,add_special_tokens=False) for a in TOKENS];assert all(len(v)==1 for v in ids)
    chosen=torch.tensor([v[0] for v in ids]);head=model.get_output_embeddings().weight[chosen].detach().float()
    prompts=[tok.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':prompt(key)}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for key in KEYS]
    # Reuse the common instruction prefix KV cache within each sample. Batching full
    # short prompts trades a small amount of redundant compute for simple validation.
    embeddings=[];native=[]
    with torch.inference_mode():
        for startidx in range(0,len(prompts),4):
            inp=tok(prompts[startidx:startidx+4],return_tensors='pt',padding=True,add_special_tokens=False)
            position=(inp.attention_mask.cumsum(-1)-1).clamp_min(0)
            hidden=model.model(**inp,position_ids=position,use_cache=False).last_hidden_state[:,-1,:].float()
            embeddings.append(hidden.numpy());native.append((hidden@head.T).numpy())
            if startidx%40==0:print('cached states',startidx+len(inp.input_ids),'/',len(prompts),'elapsed',round(time.time()-start),flush=True)
    hh=np.concatenate(embeddings);logits=np.concatenate(native)
    np.savez_compressed(RESULT/'qwen_states.npz',hidden=hh.astype('float16'),logits=logits.astype('float32'))
    write_json(RESULT/'qwen_backbone.json',dict(model='Qwen/Qwen3-1.7B',source_revision=json.loads((RESULT/'base_model_source.json').read_text())['revision'],
      codebook='NF4',block_size=64,scale='per-block fp32 absmax',cpu_matmul='BF16 after dequantization',quantized_linear_layers=quant_count,quantized_weight_count=param_count,
      output_head_dtype='BF16 base rows, FP32 logits on the eight admissible vocabulary symbols',quantization_max_abs_error=max_err,states=len(KEYS),vocab_ids=chosen.tolist(),hidden_size=hh.shape[1],
      runtime_s=time.time()-start,hash=digest(RESULT/'qwen_states.npz')))
if __name__=='__main__':main()
