from pathlib import Path
import time,subprocess,sys,concurrent.futures,json
H=Path(__file__).resolve().parents[1];fp=H/'log/netjobs.log'
while not fp.exists() or len(fp.read_text().splitlines())<66:time.sleep(10)
e=json.loads((H/'locks/state15_choice.json').read_text())['epoch'];jobs=[]
for c in ['B0005','B0006','RW3','RW4','RW13','RW17']:
 for s in [17,42,97]:
  p=H/'locks/neural'/f'state15_{s}_{c}';
  if not (p/f'dev{e}.npz').exists():jobs.append((s,c))
def go(j):
 s,c=j
 with open(H/'log'/f'retry_{s}_{c}.log','w') as f:subprocess.run([sys.executable,str(H/'src/neural.py'),'state15',str(s),c],stdout=f,stderr=subprocess.STDOUT,check=True)
with concurrent.futures.ThreadPoolExecutor(2) as ex:list(ex.map(go,jobs))
print('folds ready',len(jobs),flush=True)
