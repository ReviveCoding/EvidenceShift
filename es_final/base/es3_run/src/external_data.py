"""Extract actual NASA group 3 and group 1 data, retaining signs, censoring and cell genealogy."""
import io,zipfile,gc,sys
import numpy as np,pandas as pd
from scipy.io import loadmat
from study import OUT,RAW,WORK,write,sha
from grid import Tables

def join(parts):
    return [np.concatenate([np.atleast_1d(s[k]) for s in parts]).astype(float) for k in ('time','current','voltage','temperature')]
def episodes(steps,group):
    block=[]
    def emit(parts):
        t,i,v,T=join(parts)
        if group==3:
            yield 'random_walk',t,i,v,T
            return
        # Mixed charging/discharging. Begin a new exposure only after a charge-supported rearm.
        start=None
        for j in range(len(t)):
            if start is None:
                if i[j]<-.15 and v[j]>=3.6:start=j
            elif i[j]>.15 and v[j]<=3.2:
                if j-start>=3:yield 'bidirectional',t[start:j+1],i[start:j+1],v[start:j+1],T[start:j+1]
                start=None
        if start is not None and len(t)-start>=3:yield 'bidirectional',t[start:],i[start:],v[start:],T[start:]
    for s in steps:
        tag=str(s['comment']).strip().lower()
        if 'random walk' in tag and (group==1 or tag in ['discharge (random walk)','rest (random walk)']):
            block.append(s);continue
        if block:
            yield from emit(block);block=[]
        if tag=='reference discharge':yield 'RW_reference',*join([s])
    if block:yield from emit(block)

def process(cell,steps,group):
    records=[];inventory=[];prev=2.
    for j,(name,t,i,v,temp) in enumerate(episodes(steps,group)):
        ident=f'{cell}-{j+1:05d}';ok=np.isfinite(t+i+v+temp);t,i,v,temp=[x[ok] for x in [t,i,v,temp]]
        if len(t)<3:continue
        inc=np.r_[True,np.diff(t)>0];t,i,v,temp=[x[inc] for x in [t,i,v,temp]]
        load=np.flatnonzero(i>.15)
        if not len(load):continue
        first=0 if name=='bidirectional' else load[0];last=load[-1]+1
        t,i,v,temp=[x[first:last] for x in [t,i,v,temp]]
        if len(t)<3:continue
        t=t-t[0];hits=np.flatnonzero((v<=3.2)&(i>.15));event=bool(len(hits));h=int(hits[0]) if event else len(t)-1
        end=t[h]
        if event and h and v[h-1]>3.2 and v[h]<v[h-1]:
            end=t[h-1]+(t[h]-t[h-1])*(v[h-1]-3.2)/(v[h-1]-v[h])
        amp=i if name=='bidirectional' else np.maximum(i,0)
        ah=np.r_[0,np.cumsum((amp[1:]+amp[:-1])*.5*np.diff(t)/3600)]
        cap=np.interp(end,t,ah);inventory.append([ident,cell,name,event,end,cap,int(np.sum(i<-.15))])
        for target in [300,900,1500,2100]:
            if target>=end:continue
            k=t.searchsorted(target,'right')-1
            if k<2:continue
            now=t[k];lo=t.searchsorted(now-300);lo60=t.searchsorted(now-60)
            cur=amp[lo:k+1]
            records.append(dict(id=ident,cell=cell,split='EXT3' if group==3 else 'EXT1',protocol=name,event=event,landmark=target,
                t=now,ah=ah[k],v=v[k],i60=np.mean(amp[lo60:k+1]),i300=np.mean(cur),temp=temp[k],v_slope=(v[k]-v[lo])/max(1.,now-t[lo]),
                previous_cap=prev,cutoff=3.2,variable=int(name!='RW_reference'),aging=0,v0=v[0],target_s=end-now))
        if event and name=='RW_reference' and .3<cap<3:prev=cap
    return records,inventory

def features(d):
    d=d.copy()
    d['coulomb_prior']=np.clip((d.previous_cap-d.ah)*3600/np.maximum(d.i300,.25),0,14400)
    tab=Tables();soc=np.clip(1-d.ah/d.previous_cap,.04,1);amp=d.i300.clip(.5,4.5)
    full=tab('circuit',np.ones(len(d)),amp,d.temp,d.cutoff);partial=tab('circuit',soc,amp,d.temp,d.cutoff)
    d['ProgPy_circuit']=np.clip(partial*d.previous_cap/(np.maximum(full,3)*amp/3600),0,14400)
    return d
def main():
    allrows=[];inventory=[];sources=[]
    for group,cells in [(3,['RW1','RW2','RW7','RW8']),(1,['RW9','RW10','RW11','RW12'])]:
        p=RAW/f'randomwalk_set{group}.zip';sources.append({'group':group,'sha256':sha(p),'bytes':p.stat().st_size})
        with zipfile.ZipFile(p) as z:
            for cell in cells:
                n=next(n for n in z.namelist() if n.endswith('/'+cell+'.mat'))
                obj=loadmat(io.BytesIO(z.read(n)),simplify_cells=True)['data']['step']
                one,inv=process(cell,obj,group);allrows+=one;inventory+=inv
                print('extracted',group,cell,len(one),flush=True);del obj,one,inv;gc.collect()
    d=features(pd.DataFrame(allrows));d.to_pickle(WORK/'external.pkl')
    pd.DataFrame(inventory,columns=['id','cell','protocol','event','duration_s','net_ah','charge_samples']).to_csv(OUT/'external_inventory.csv.gz',index=False)
    write(OUT/'external_sources.json',sources)
if __name__=='__main__':main()
