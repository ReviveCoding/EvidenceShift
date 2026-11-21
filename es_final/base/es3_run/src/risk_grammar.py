from itertools import product
import shutil
import numpy as np
from scipy.special import ndtr
from study import OUT,V1
import agent_state
BASE_KEYS=[('I',*x) for x in agent_state.IKEYS]
TKEYS=[('T',*x) for x in product(range(4),range(4),range(3),range(4))]
KEYS=BASE_KEYS+TKEYS
MASK=np.zeros((len(KEYS),8),bool)
MASK[:96]=agent_state.MASK[:96]
MASK[96:,5:]=True
def prompt(key):
    if key[0]=='I':return agent_state.prompt(key)
    _,std,low,deadline,information=key
    ranges=['under 2 percent','2 to under 6.5 percent','6.5 to under 10 percent','at least 10 percent']
    return ('Commit the job. Evidence from '+['cached forecast','fast model','physics model','new measurement and physics'][information]+
            '. Standard discharge risk '+ranges[std]+'. Low-load risk '+ranges[low]+'. Deadline achievable by '+
            ['neither plan','standard only','both plans'][deadline]+'. Allowed FGH.')
def refined(c,means,sd,delay):
    need=c['work'][:,None,None,None]/np.array([1.,.75])
    avail=(c['deadline'][:,None,None]-delay[:,None,:]/60)[...,None]
    risk=ndtr((np.minimum(need,np.maximum(0,avail))-means)/sd)
    bands=np.digitize(risk,[.02,.065,.10]);deadline=(need<=avail).sum(-1)
    return (96+((bands[...,0]*4+bands[...,1])*3+deadline)*4+np.arange(4)).astype(np.int16)
if __name__=='__main__':
    import embeddings
    dest=OUT/'qwen';dest.mkdir(exist_ok=True)
    shutil.copyfile(V1/'results/base_model_source.json',dest/'base_model_source.json')
    embeddings.RESULT=dest;embeddings.KEYS=KEYS;embeddings.prompt=prompt
    embeddings.main()
