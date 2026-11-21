"""Build as-of features from physical traces. Outcomes always use the unmodified trace."""
import gc, io, zipfile, os, shutil, tempfile
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd
from scipy.io import loadmat
from common_io import ROOT, PRIOR, UP, RAW, seed, persist, save, digest
import sys
def read_mat(z,name):
    with tempfile.TemporaryFile() as temp:
        with z.open(name) as source:shutil.copyfileobj(source,temp,1024*1024)
        temp.seek(0);return loadmat(temp,simplify_cells=True)
def episodes(steps,group):
    block=[]
    def join(ss):
        return [np.concatenate([np.atleast_1d(s[k]) for s in ss]) for k in ('time','current','voltage','temperature')]
    for s in steps:
        tag=str(s['comment']).strip().lower()
        if tag in ['discharge (random walk)','rest (random walk)']:
            block.append(s);continue
        if block:yield 'random_walk',*join(block);block=[]
        if tag=='reference discharge':yield 'RW_reference',*join([s])
    if block:yield 'random_walk',*join(block)

TIMES=np.array([300,900,1500,2100])
NAMES=['ah','v','i60','i300','v_slope','v0']
OUT=ROOT/'work/battery'
def trajectories(selected):
    with zipfile.ZipFile(RAW/'aging.zip') as outer:
        for fn in sorted(n for n in outer.namelist() if selected.startswith('B') and n.endswith('.zip') and '/2.' not in n):
            with zipfile.ZipFile(io.BytesIO(outer.read(fn))) as z:
                for name in sorted(x for x in z.namelist() if x.endswith('.mat') and '/' not in x):
                    cell=Path(name).stem
                    if cell!=selected:continue
                    idx=int(cell[1:]); typ='pulse' if 25<=idx<=28 else 'constant'
                    env='cold' if idx>=41 else ('hot' if 29<=idx<=32 else ('mixed' if 38<=idx<=40 else 'room'))
                    xx=read_mat(z,name)[cell]['cycle']
                    def gen():
                        for step in xx:
                            if step['type']!='discharge':continue
                            d=step['data']
                            yield typ,d['Time'],-np.asarray(d['Current_measured']),d['Voltage_measured'],d['Temperature_measured']
                    yield cell,env,gen()
                    del xx;gc.collect()
    if not selected.startswith('RW'):return
    j=int(selected[2:])
    for path in [RAW/'randomwalk.zip' if j<=6 else (PRIOR/('raw/randomwalk_set7.zip' if j<=16 else 'raw/randomwalk_set5.zip') if j<=20 else RAW/('randomwalk_set6.zip' if j<=24 else 'randomwalk_set4.zip'))]:
        with zipfile.ZipFile(path) as z:
            for name in sorted(n for n in z.namelist() if n.endswith('.mat') and '/Matlab/' in n):
                cell=Path(name).stem
                if cell!=selected:continue
                ss=read_mat(z,name)['data']['step']
                yield cell,'room' if j<=20 else 'hot',episodes(ss,3);del ss;gc.collect()
def energy(i,t):
    i=np.maximum(i,0)
    return np.r_[0,np.cumsum((i[1:]+i[:-1])*.5*np.diff(t)/3600)]
def evaluate_features(t,i,v,ks):
    ah=energy(i,t);c=np.r_[0,np.cumsum(np.maximum(i,0))];lo=t.searchsorted(t[ks]-300);s60=t.searchsorted(t[ks]-60)
    return np.column_stack([ah[ks],v[ks],(c[ks+1]-c[s60])/(ks-s60+1),(c[ks+1]-c[lo])/(ks-lo+1),(v[ks]-v[lo])/np.maximum(1,t[ks]-t[lo]),np.full(len(ks),v[0])])
def perturb(t,i,v,ks,chosen,sign,mode):
    ci=i.copy();cv=v.copy()
    for k,s in zip(ks[chosen],sign[chosen]):
        if mode=='spike':idx=slice(k,k+1)
        else:idx=slice(int(t.searchsorted(t[k]-52)),int(t.searchsorted(t[k]+35,'right')))
        ci[idx]+=s*1.8;cv[idx]+=s*.22
    return ci,cv
def fix(t,i,v,kind):
    def back(x,l):return np.r_[np.repeat(x[0],l),x][:len(x)]
    vi=np.median(np.stack([back(v,j) for j in (1,2,3)]),axis=0);ii=np.median(np.stack([back(i,j) for j in (1,2,3)]),axis=0)
    if kind=='median':
        fv=np.abs(v-vi)>.16;fi=np.abs(i-ii)>1.10
        return np.where(fi,ii,i),np.where(fv,vi,v),fv|fi
    t1=back(t,1);v1=back(v,1);pin=back(i,1)
    slope=np.clip((v1-back(v,2))/np.maximum(.2,t1-back(t,2)),-.025,.025)
    expected=v1+np.clip(t-t1,0,30)*slope-.055*(i-pin)
    fv=(np.abs(v-expected)>.16)&(np.abs(v-vi)>.13)
    fi=(np.abs(i-ii)>1.1)&fv&((i-ii)*(v-vi)>0)
    vhat=v1+np.clip(t-t1,0,30)*slope-.055*(np.where(fi,ii,i)-pin)
    return np.where(fi,ii,i),np.where(fv,np.clip(vhat,2,4.35),v),fv|fi
def parse_cell(cell,ambient,traces):
    rows=[];signals=[];inventory=[];cap=2.; fresh=cell.startswith('B') and int(cell[1:])>=25
    for idx,(protocol,t,i,v,T) in enumerate(traces,1):
        ident=f'{cell}-{idx:05d}';t,i,v,T=[np.atleast_1d(a).astype(float).ravel() for a in (t,i,v,T)]
        valid=np.isfinite(t+i+v);t,i,v,T=[a[valid] for a in (t,i,v,T)]
        if len(t)<3:continue
        ordered=np.r_[True,np.diff(t)>0];t,i,v,T=[a[ordered] for a in (t,i,v,T)];load=np.flatnonzero(i>.15)
        if len(load)<2:continue
        sl=slice(load[0],load[-1]+1);t,i,v,T=[a[sl] for a in (t,i,v,T)];t=t-t[0]
        hits=np.flatnonzero((i>.15)&(v<=3.2));event=len(hits)>0;h=hits[0] if event else len(t)-1;end=t[h]
        if event and h>0 and v[h-1]>3.2 and v[h]<v[h-1]:end=t[h-1]+(t[h]-t[h-1])*(v[h-1]-3.2)/(v[h-1]-v[h])
        oldcap=cap;amount=np.interp(end,t,energy(i,t))
        if event and protocol in ['constant','RW_reference'] and .3<amount<3:cap=amount
        cuts=TIMES[TIMES<end];ks=t.searchsorted(cuts,'right')-1;cuts=cuts[ks>=2];ks=ks[ks>=2]
        inventory.append(dict(id=ident,cell=cell,ambient=ambient,protocol=protocol,event=event,duration=end,landmarks=len(ks)))
        if not len(ks):continue
        
        # Only physically usable cell temperatures feed a last-observation substitute.
        credible=np.isfinite(T)&(T>=-40)&(T<=100)
        last=np.maximum.accumulate(np.where(credible,np.arange(len(T)),-1))
        base=evaluate_features(t,i,v,ks);rng=np.random.default_rng(seed(ident));bad=rng.random(len(ks))<.40;sign=rng.choice([-1,1],len(ks))
        for k,tm,features in zip(ks,cuts,base):
            j=last[k];miss=not credible[k]
            row=dict(id=ident,cell=cell,ambient=ambient,protocol=protocol,fresh=fresh,event=event,landmark=tm,t=t[k],temp=T[k],valid_temp=bool(credible[k]),last_temp=T[j] if j>=0 else np.nan,temp_age=t[k]-t[j] if j>=0 else 86400.,previous_cap=oldcap,cutoff=3.2,variable=int(protocol in ['random_walk','pulse']),aging=int(cell.startswith('B')),target_s=end-t[k])
            row.update(dict(zip(NAMES,features)));rows.append(row)
        # Numeric ablations operate on the independent test and the previously diagnosed eight cells.
        if not (fresh or cell in {f'RW{j}' for j in range(13,21)}):continue
        for condition in ['clean','spike','persistent']:
            ci,cv=(i,v) if condition=='clean' else perturb(t,i,v,ks,bad,sign,condition)
            original=evaluate_features(t,ci,cv,ks)
            for method in ['none','legacy','median','elapsed']:
                if method=='none':x=original;flag=np.zeros(len(ks),bool)
                elif method=='legacy':
                    x=original.copy();fv=abs(x[:,1]-x[:,5]-300*x[:,4])>.30;fi=abs(x[:,2]-x[:,3])>1.10
                    x[fv,1]=np.clip((np.r_[x[0,5],original[:-1,1]]+300*x[:,4])[fv],3.2,4.25);x[fi,2]=x[fi,3];flag=fv|fi
                else:
                    ri,rv,allflags=fix(t,ci,cv,method);x=evaluate_features(t,ri,rv,ks);flag=allflags[ks]
                for a,tm,marked,imposed in zip(x,cuts,flag,bad):
                    record=(ident,cell,tm,condition,method,bool(marked),bool(imposed) and condition!='clean',*a)
                    signals.append(record)
    pd.DataFrame(rows).to_pickle(OUT/(cell+'.pkl'))
    pd.DataFrame(signals,columns=['id','cell','landmark','condition','method','flag','injected',*NAMES]).to_pickle(OUT/(cell+'_signals.pkl'))
    return inventory
def main():
    import subprocess
    OUT.mkdir(parents=True,exist_ok=True)
    if len(sys.argv)>1:
        cell=sys.argv[1]
        for _,ambient,it in trajectories(cell):
            rs=parse_cell(cell,ambient,it)
            pd.DataFrame(rs).to_pickle(OUT/(cell+'_inventory.pkl'))
            print(cell,len(rs),sum(r['landmarks'] for r in rs),flush=True)
            return
        raise ValueError(cell)
    names=['B0005','B0006','B0007','B0018']+[f'B{j:04}' for j in range(25,57) if j not in (35,37)]+[f'RW{j}' for j in [3,4,5,6,*range(13,21)]]
    # Finish real random-walk extraction first and permit safe per-cell restarts.
    for cell in sorted(names,key=lambda c:(not c.startswith('RW'),c)):
        if not (OUT/(cell+'_inventory.pkl')).exists():
            subprocess.run([sys.executable,__file__,cell],check=True)
    inventory=pd.concat([pd.read_pickle(OUT/(cell+'_inventory.pkl')) for cell in names])
    persist(inventory,'battery/inventory.csv.gz')
    pp=[RAW/'aging.zip',RAW/'randomwalk.zip',PRIOR/'raw/randomwalk_set5.zip',PRIOR/'raw/randomwalk_set7.zip']
    save({p.name:digest(p) for p in pp},'results/battery/source_hash.json')
if __name__=='__main__':main()
