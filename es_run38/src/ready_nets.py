from stages import *
from basefit import allcells
def main():
 tag=sys.argv[1];cells=allcells(tag=='external')
 if tag=='external':
  from concurrent.futures import ProcessPoolExecutor
  assert all((LO/(mode+'_choice.json')).exists() for mode in MODES)
  with ProcessPoolExecutor(2) as workers:
   list(workers.map(infer_task,[(mode,tag,cells) for mode in MODES]))
  return
 while True:
  outstanding=[m for m in MODES if not (NI/(tag+'_'+m+'_timing.json')).exists()]
  if not outstanding:return
  ok=False
  for m in outstanding:
   if selectmode(m):predictm(m,tag,cells);ok=True
  if not ok:time.sleep(5)
if __name__=='__main__':main()
