from pathlib import Path
import subprocess,concurrent.futures,sys,os,time
here=Path(__file__).resolve().parents[1]; spec=['state15','dense_direct','tcn_direct','state14','dense_two','tcn_two','sparse_direct','sparse_two','sparseTC_direct','sparseTC_two','aux','moment','free','slow','fast','shuffled_direct']
jobs=[(m,s,'all') for m in spec for s in [17,42,97]]
jobs += [('state15',s,c) for c in ['B0005','B0006','RW3','RW4','RW13','RW17'] for s in [17,42,97]]
def do(j):
 m,s,c=j
 with open(here/'log'/f'net_{m}_{s}_{c}.log','w') as f:
  p=subprocess.run([sys.executable,str(here/'src/neural.py'),m,str(s),c],stdout=f,stderr=subprocess.STDOUT)
 print(m,s,c,p.returncode,flush=True)
with concurrent.futures.ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 4) as ex:list(ex.map(do,jobs))
