from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RESULT=ROOT/'results'
INPUT=ROOT/'inputs'
WORK=ROOT/'work'
CFG=json.loads((ROOT/'config/study.json').read_text())
KEY=['cell','id','landmark']
FEATS=CFG['features']
def read_table(path,**options):
    return pd.read_csv(path,float_precision='round_trip',**options)
def write_table(data,path):
    path.parent.mkdir(exist_ok=True,parents=True)
    data.to_csv(path,index=False,float_format='%.17g',compression={'method':'gzip','mtime':0} if path.suffix=='.gz' else None)
def put_json(data,path):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,default=lambda v:v.item())+'\n')
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def panel():
    raw=read_table(INPUT/'landmarks.csv.gz')
    return raw.sort_values(KEY).reset_index(drop=True)
def matrices(data):
    train=(data.split=='train')&data.event
    mask=data.valid_temp
    med=float(data.loc[train&mask,'temp'].median())
    x=data.copy()
    x['missing_temp']=(~mask).astype(float)
    x['age_temp']=np.log1p(data.temp_age.clip(0,86400))
    x['temp']=data.last_temp.fillna(med)
    X=x[FEATS].to_numpy('float64')
    assert np.isfinite(X).all()
    return X,med
def dev_mae(d,values):
    val=np.asarray(values)
    return float(pd.Series(np.abs(val-d.target_s.to_numpy())).groupby(d.cell.to_numpy()).mean().mean())
def sequence(data,X):
    out=np.empty((len(data),4,X.shape[1]),dtype='float32')
    for ix in data.groupby(['cell','id'],sort=False).indices.values():
        i=np.array(ix)
        k=np.maximum(np.arange(len(i))[:,None] + np.arange(-3,1),0)
        out[i]=X[i[k]]
    return out
def coulomb(data):
    return np.clip(3600*(data.previous_cap.to_numpy()-data.ah.to_numpy())/np.maximum(.25,data.i300.to_numpy()),0,14400)
