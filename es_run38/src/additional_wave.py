from pathlib import Path
import subprocess,concurrent.futures,sys
H=Path(__file__).resolve().parents[1]
def task(j):
 m,s=j
 with open(H/'log'/f'net_{m}_{s}_all.log','w') as out:
  subprocess.run([sys.executable,str(H/'src/neural.py'),m,str(s)],stdout=out,stderr=subprocess.STDOUT,check=True)
with concurrent.futures.ThreadPoolExecutor(2) as ex:list(ex.map(task,[(m,s) for m in ['shuffled_L_direct','shuffled_tcn_direct'] for s in [17,42,97]]))
