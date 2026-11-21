"""NASA ProgPy vectorised constant-current EOD surfaces, 4 s integration."""
from itertools import product
import warnings
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from progpy.models import BatteryCircuit, BatteryElectroChemEOD
from common import WORK, RESULT, write_json, digest

SOC = np.linspace(.04,1.,33)
CURRENT = np.linspace(.5,4.5,17)
TEMP = np.array([10.,22.,38.])
CUT = np.array([2.2,2.5,2.7,3.0,3.2])
STEPS = {"electrochem": 4.0, "circuit": 0.5}
FILE = WORK/"progpy_tables.npz"

def curve(kind):
    model = (BatteryCircuit if kind=="circuit" else BatteryElectroChemEOD)(process_noise=0,measurement_noise=0)
    step=STEPS[kind]
    zs,cs,ts=[q.ravel() for q in np.meshgrid(SOC,CURRENT,TEMP,indexing="ij")]
    base=model.initialize()
    state={k:np.full_like(zs,float(v)) for k,v in base.items()}
    state["tb"]=ts+273.15
    p=model.parameters
    if kind=="circuit":
        state["qb"]=p["qMax"]-(1-zs)*p["CMax"]
    else:
        xn=p["xnMin"]+(p["xnMax"]-p["xnMin"])*zs
        xp=p["xpMax"]-(p["xpMax"]-p["xpMin"])*zs
        for name,ratio in (("qn",xn),("qp",xp)):
            state[name+"B"]=p["qBMax"]*ratio
            state[name+"S"]=p["qSMax"]*ratio
    x=model.StateContainer(state)
    u=model.InputContainer({"i":cs})
    prev=np.asarray(model.output(x)["v"]).ravel()
    hits=np.where(prev[:,None]<=CUT,0.,np.nan)
    v60=prev.copy()
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sec in np.arange(step,22000+step,step):
            old=x
            x=model.next_state(x,u,step)
            v=np.asarray(model.output(x)["v"]).ravel()
            invalid=~np.isfinite(v)
            # After the electrochemical stoichiometry limit the mathematical log is undefined.
            # Interpolate valid voltage crossings only. A rare pre-crossing numerical failure
            # remains missing and is counted separately.
            both=np.isfinite(v)&np.isfinite(prev)
            crossed=(v[:,None]<=CUT)&np.isnan(hits)&both[:,None]
            frac=np.clip((prev[:,None]-CUT)/np.maximum(prev[:,None]-v[:,None],1e-12),0,1)
            hits=np.where(crossed,(sec-step)+step*frac,hits)
            if sec==60:v60=np.where(np.isfinite(v),v,prev)
            done=np.isfinite(hits[:,0])|invalid
            if np.all(done): break
            x.matrix[:,done]=old.matrix[:,done]
            prev=np.where(done,prev,v)
    # Crossing the lowest cutoff can be numerically unresolved very near zero SOC;
    # nearest physical grid entry is recorded as an interpolation fallback.
    from scipy.ndimage import distance_transform_edt
    shape=(len(SOC),len(CURRENT),len(TEMP),len(CUT))
    values=hits.reshape(shape); missing=~np.isfinite(values)
    for j in range(len(CUT)):
        layer=values[...,j]; bad=~np.isfinite(layer)
        if bad.any():
            indices=distance_transform_edt(bad,return_distances=False,return_indices=True)
            layer[bad]=layer[tuple(indices[:,bad])]
    return values,v60.reshape(shape[:-1]),dict(zip(map(str,CUT),missing.sum(axis=(0,1,2)).tolist()))

def build():
    out={};missing={}
    for name in ('electrochem','circuit'):
        out[name],out[name+'_v60'],missing[name]=curve(name)
    np.savez_compressed(FILE,**out)
    write_json(RESULT/"physics_grid.json",{"tool":"NASA ProgPy 1.9.0","models":["BatteryElectroChemEOD","BatteryCircuit"],"dt_s":STEPS,"grid":[len(SOC),len(CURRENT),len(TEMP),len(CUT)],"nearest_valid_fills":missing,"sha256":digest(FILE)})
    print("grid ready",missing,flush=True)

class Tables:
    def __init__(self):
        with np.load(FILE) as f:
            self.functions={k:RegularGridInterpolator((SOC,CURRENT,TEMP,CUT) if 'v60' not in k else (SOC,CURRENT,TEMP),v) for k,v in f.items()}
    def __call__(self,kind,z,i,t,cut=3.0):
        args=[np.clip(z,SOC[0],SOC[-1]),np.clip(i,CURRENT[0],CURRENT[-1]),np.clip(t,TEMP[0],TEMP[-1])]
        if 'v60' not in kind:args.append(np.clip(cut,CUT[0],CUT[-1]))
        a=np.broadcast_arrays(*args)
        return self.functions[kind](np.stack(a,axis=-1))
if __name__=='__main__': build()
