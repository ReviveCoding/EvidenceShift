from data import *
def fromarchive(d,tag):
 with np.load(HERE/'out'/(tag+'_donors.npz')) as f:ids=f['ids'];weights=f['weight']
 dd=d.reset_index(drop=True);q=dd.Q.to_numpy()/dd.qhat.to_numpy();i=dd.Ibar.to_numpy()/dd.ihat.to_numpy();base=dd.e05.to_numpy();sd=np.zeros(len(dd))
 for s in range(0,len(d),640):
  a=slice(s,s+640);j=ids[:,a,:,0];k=ids[:,a,:,1];w=weights[:,a].astype(float)/3;z=np.where((j>=0)&(k>=0),base[None,a,None]*q[np.maximum(j,0)]/i[np.maximum(k,0)],0)
  mean=(w*z).sum(axis=(0,2));sd[a]=np.sqrt((w*(z-mean[None,:,None])**2).sum(axis=(0,2)))
 return sd
def _refresh(tag):
 from stress import CONDITIONS,bank,data_at,ordered,runnet,borrow,heads,joblib,O,L,DEST
 scale=json.loads((L/'state15_choice.json').read_text());e=scale['epoch'];h=joblib.load(L/'heads.joblib');d0=pd.read_pickle(O/(tag+'_base.pkl'))
 for cond in CONDITIONS:
  path=(DEST/(tag+'_'+cond+'.pkl')).resolve();a=pd.read_pickle(path)
  if 'candidate_sd' in a and np.isfinite(a.candidate_sd).all():continue
  sd=np.full(len(a),np.nan)
  for cell,ii in a.groupby('cell',sort=False).indices.items():
   z=a.iloc[ii].reset_index(drop=True);b=data_at(bank([cell]),cond);dd=b[0]
   if cond=='missing_I':
    tmp=z.set_index(KEY).reindex(pd.MultiIndex.from_frame(dd[KEY]));dd['ah']=tmp.ah.to_numpy();dd['i60']=tmp.i60.to_numpy();dd['i300']=tmp.i300.to_numpy();b[2][dd.wi.to_numpy(),dd.landmark.to_numpy()//600]=dd[FEAT].to_numpy('f')
   m=d0[d0.cell==cell].sort_values(KEY).reset_index(drop=True);assert m[KEY].equals(z[KEY]);m[FEAT]=z[FEAT];hh=heads(m,h);m['qhat']=hh.qhat;m['ihat']=hh.ihat
   m1=np.zeros(len(m));m2=np.zeros(len(m))
   for s in [17,42,97]:
    pr=ordered(m,dd,runnet('state15',s,e,b));med,scale2=scale['state_scalers'][f'{s}_{e}'];co=(pr[:,2:4]-med)/scale2
    _,_,(vals,ww,_)=borrow(m,coords=co,save=True);vals=vals.astype(float);ww=ww.astype(float)/3;m1+=(vals*ww).sum(1);m2+=(vals*vals*ww).sum(1)
   sd[ii]=np.sqrt(np.maximum(0,m2-m1*m1))
  a['candidate_sd']=sd;tmp=path.with_suffix('.refresh');a.to_pickle(tmp);tmp.replace(path)
  print(tag,cond,flush=True)
def refresh(tag):
 import fcntl,tempfile
 key=hashlib.sha256(str(HERE).encode()).hexdigest()[:10]
 with open(Path(tempfile.gettempdir())/f'es38_{key}_moments_{tag}.lock','w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);_refresh(tag)
if __name__=='__main__':refresh(sys.argv[1])
