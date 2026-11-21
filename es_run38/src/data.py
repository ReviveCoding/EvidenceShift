"""Causal prefix tensors, endpoint labels and independent first-load registry."""
from pathlib import Path
import os,sys,json,zipfile,hashlib
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parents[1]; BASE=HERE.parent
sys.path.insert(0,str(BASE/'es_improve/src'))
import battery_data as bd
F=['B0005','B0006','RW3','RW4','RW13','RW17'];V=['RW14','RW18'];C=['B0007','RW5','RW15','RW19'];S=['RW16','RW20']
N=[f'B{i:04}' for i in range(25,57) if i not in (35,37)];R=['RW1','RW2','RW7','RW8'];H=['RW'+str(i) for i in range(21,29)]
PANELS={c:g for g,ls in [('F6',F),('V2',V),('C4',C),('S2',S),('N30',N),('NR4',R),('NH8',H)] for c in ls}
KEY=['cell','id','landmark'];LMS=np.array([300,900,1500,2100])
FEAT=['t','ah','v','i60','i300','temp','v_slope','previous_cap','cutoff','variable','aging','v0','missing_temp','age_temp']
WAVE=['V','I','Tlast','Tmissing','log_Tage','Ah','elapsed','log_sample_age','sample_present','dt']
def bundle(cell,ambient,episodes,panel,nominal,aging):
    rows=[];starts=[];waves=[];eps=[]
    cap=nominal;pending=[];eff=[];import heapq
    counts=dict(raw_episodes=0,invalid=0,below_load=0,duplicate_time=0)
    for idx,rec in enumerate(episodes,1):
        p,t,i,v,T=rec[:5];issued=float(rec[5]) if len(rec)>5 else float(idx); released=(issued+float(np.nanmax(t)-np.nanmin(t))) if len(rec)>5 else issued+.5
        while pending and pending[0][0]<=issued: cap=heapq.heappop(pending)[2]
        counts['raw_episodes']+=1; ident=f'{cell}-{idx:05d}'
        t,i,v,T=[np.asarray(a,dtype=float).ravel() for a in (t,i,v,T)]
        if not(len(t)==len(i)==len(v)==len(T)) or len(t)<2:counts['invalid']+=1;continue
        ok=np.isfinite(t+i+v);t,i,v,T=[a[ok] for a in (t,i,v,T)]
        if len(t)<3: counts['invalid']+=1;continue
        good=np.r_[True,np.diff(t)>0];counts['duplicate_time']+=int((~good).sum());t,i,v,T=[a[good] for a in (t,i,v,T)]
        if np.any(np.diff(t)<=0):
            good=np.r_[True,t[1:]>np.maximum.accumulate(t[:-1])];t,i,v,T=[a[good] for a in (t,i,v,T)]
        load=np.flatnonzero(i>.15)
        if len(load)<2:counts['below_load']+=1;continue
        sl=slice(load[0],load[-1]+1);t,i,v,T=[a[sl] for a in (t,i,v,T)];t=t-t[0]
        hits=np.flatnonzero((i>.15)&(v<=3.2));ev=bool(len(hits));h=hits[0] if ev else len(t)-1;end=t[h]
        if ev and h>0 and v[h-1]>3.2 and v[h]<v[h-1]:end=t[h-1]+(t[h]-t[h-1])*(v[h-1]-3.2)/(v[h-1]-v[h])
        eng=bd.energy(i,t); terminal=float(np.interp(end,t,eng));old=cap
        if ev and p in ['constant','RW_reference'] and .3<terminal<3:heapq.heappush(pending,(released,idx,terminal))
        lm=LMS[LMS<end];kw=t.searchsorted(lm,'right')-1;lm=lm[kw>=2];kw=kw[kw>=2]
        credible=np.isfinite(T)&(T>=-40)&(T<=100);last=np.maximum.accumulate(np.where(credible,np.arange(len(t)),-1));var=int(p in ['random_walk','pulse','dynamic'])
        starts.append([cell,ident,panel,p,ambient,ev,end,v[0],i[0],T[0] if credible[0] else np.nan,old,var,int(aging),len(lm)])
        if not len(kw):continue
        eff.extend([(issued,released)]*len(kw));wi=len(waves);gt=np.arange(211,dtype=float)*10
        validn=int(lm[-1]//10)+1;gt=np.minimum(gt,t[kw[-1]])
        for l,k in zip(lm,kw):gt[l//10]=t[k]
        gi=np.maximum(0,t.searchsorted(gt,'right')-1);jlast=last[gi];Tobs=np.where(jlast>=0,T[np.maximum(jlast,0)],np.nan)
        wa=np.column_stack([v[gi],i[gi],Tobs,~credible[gi],np.log1p(np.where(jlast>=0,np.maximum(0,gt-t[np.maximum(jlast,0)]),86400)),eng[gi],gt,np.log1p(np.maximum(0,gt-t[gi])),(np.diff(np.r_[-1,gi])>0),np.maximum(0,np.diff(np.r_[0,gt]))]).astype('float32')
        wa[validn:]=0;waves.append(wa);eps.append(ident)
        ff=bd.evaluate_features(t,i,v,kw)
        for l,k,f in zip(lm,kw,ff):
            j=last[k];y=end-t[k];q=terminal-eng[k]
            rows.append([cell,ident,int(l),panel,p,ambient,ev,y,q if ev else np.nan,3600*q/y if ev and y>0 else np.nan,terminal if ev else np.nan,wi,t[k],*f,old,3.2,var,int(aging),T[j] if j>=0 else np.nan,not bool(credible[k]),np.log1p(t[k]-t[j]) if j>=0 else np.log1p(86400)])
    cols=KEY+['panel','protocol','ambient','event','target_s','Q','Ibar','terminal','wi','t','ah','v','i60','i300','v_slope','v0','previous_cap','cutoff','variable','aging','temp','missing_temp','age_temp']
    d=pd.DataFrame(rows,columns=cols);d['issued']=[z[0] for z in eff];d['released']=[z[1] for z in eff];a=pd.DataFrame(starts,columns=['cell','id','panel','protocol','ambient','event','target_s','v','i','temp','previous_cap','variable','aging','nland'])
    path=HERE/'cache'/cell;path.mkdir(exist_ok=True,parents=True)
    d.to_pickle(path/'rows.pkl');a.to_pickle(path/'start.pkl')
    np.savez_compressed(path/'wave.npz',wave=np.stack(waves) if waves else np.empty((0,211,len(WAVE)),np.float32))
    (path/'audit.json').write_text(json.dumps(counts))
def nasa(cell):
    if cell in R:
        with zipfile.ZipFile(bd.RAW/'randomwalk_set3.zip') as z:
            name=next(s for s in z.namelist() if s.endswith('/'+cell+'.mat') and '/Matlab/' in s)
            bundle(cell,'room',bd.episodes(bd.read_mat(z,name)['data']['step'],3),PANELS[cell],2.,False)
    else:
        for name,amb,ep in bd.trajectories(cell):bundle(name,amb,ep,PANELS[cell],2.,cell.startswith('B'))
    print(cell,flush=True)
def load(cells,waves=False):
    frames=[]; arrays=[];offset=0
    for cell in cells:
        path=HERE/'cache'/cell;f=pd.read_pickle(path/'rows.pkl').copy()
        f['wi']=f.wi+offset
        if waves:
            a=np.load(path/'wave.npz')['wave'];offset+=len(a);arrays.append(a)
        else:offset+=f.id.nunique()
        frames.append(f)
    out=pd.concat(frames,ignore_index=True)
    return (out,np.concatenate(arrays)) if waves else out
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    arg=sys.argv[1:];cells=arg or list(PANELS)
    with ProcessPoolExecutor(max_workers=3) as ex: list(ex.map(nasa,cells))
