"""Write GGUF payloads in bounded chunks from the original official Qwen safetensors."""
import struct,os,json,hashlib
from pathlib import Path
import numpy as np
def build(header,model,target):
    types={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
    with open(header,'rb') as f:
        def one(fmt):return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
        def st():return f.read(one('Q')).decode()
        def field(t):
            if t==8:return st()
            if t==9:
                tag=one('I');cnt=one('Q')
                if tag in types:f.seek(struct.calcsize('<'+types[tag])*cnt,1)
                else:
                    for _ in range(cnt):field(tag)
                return
            return one(types[t])
        assert f.read(4)==b'GGUF' and one('I')==3
        nt=one('Q');nk=one('Q');alignment=32
        for _ in range(nk):
            name=st();val=field(one('I'))
            if name=='general.alignment':alignment=val
        tensors=[]
        for j in range(nt):
            name=st();n=one('I');dims=tuple(one('Q') for i in range(n));typ=one('I');pos=one('Q')
            tensors.append((name,dims[::-1],typ,pos))
        end=f.tell();data_at=((end+alignment-1)//alignment)*alignment
    idx=json.loads((model/'model.safetensors.index.json').read_text())['weight_map'];files={};maps={}
    for s in set(idx.values()):
        fh=(model/s).open('rb');n=struct.unpack('<Q',fh.read(8))[0];a=json.loads(fh.read(n));maps[s]=(8+n,a);files[s]=fh
    direct={'token_embd':'model.embed_tokens','output':'lm_head','output_norm':'model.norm'}
    suffix={'ffn_down':'mlp.down_proj','ffn_gate':'mlp.gate_proj','ffn_up':'mlp.up_proj','attn_norm':'input_layernorm','ffn_norm':'post_attention_layernorm','attn_k_norm':'self_attn.k_norm','attn_q_norm':'self_attn.q_norm','attn_k':'self_attn.k_proj','attn_q':'self_attn.q_proj','attn_v':'self_attn.v_proj','attn_output':'self_attn.o_proj'}
    with open(target,'wb') as f:
        buf=Path(header).read_bytes()[:end];f.write(buf);f.write(bytes(data_at-end))
        for name,shape,t,pos in sorted(tensors,key=lambda x:x[3]):
            atoms=name.split('.')
            mother=(direct[atoms[0]] if atoms[0]!='blk' else 'model.layers.'+atoms[1]+'.'+suffix[atoms[2]])+'.weight'
            s=idx[mother];off,m=maps[s];info=m[mother];assert info['dtype']=='BF16' and tuple(info['shape'])==shape,(mother,shape,info)
            assert t in (0,30),t
            start,stop=info['data_offsets'];left=stop-start;src=files[s];src.seek(off+start);f.seek(data_at+pos)
            while left:
                block=src.read(min(1024*1024,left));assert block
                f.write(block if t==30 else (np.frombuffer(block,'<u2').astype('<u4')<<16).tobytes());left-=len(block)
            # Eviction hints lower memory pressure on small CPU hosts.
            try:os.posix_fadvise(src.fileno(),off+start,stop-start,os.POSIX_FADV_DONTNEED)
            except (AttributeError,OSError):pass
        tail=f.tell();f.write(bytes((-tail)%alignment))
    for f in files.values():f.close()
    assert len(tensors)==311 and len(idx)==311
    return dict(source_tensors=len(idx),output_tensors=len(tensors),expected_dtypes={'matrices':'BF16 original bytes','normalization_vectors':'lossless BF16 to FP32'},size=Path(target).stat().st_size)
if __name__=='__main__':
    import sys
    print(json.dumps(build(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))))
