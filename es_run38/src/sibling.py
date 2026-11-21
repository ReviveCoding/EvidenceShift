from bands import *
from points import pairquant
O=HERE/'out'
def variants(tag):
 d=pd.read_pickle(O/(tag+'_point.pkl')); b=pd.read_pickle(O/(tag+'_bands_P1.pkl'))
 l=b.e21_L.to_numpy();u=b.e21_U.to_numpy();P=d.P1.to_numpy()
 with np.load(O/(tag+'_donors.npz')) as f: ids=f['ids'];weights_pair=f['weight']
 q=d.Q.to_numpy()/d.qhat.to_numpy();i=d.Ibar.to_numpy()/d.ihat.to_numpy();t0=d.e05.to_numpy()
 vq=np.zeros((len(d),2))
 for st in range(0,len(d),400):
  sl=slice(st,st+400);j=ids[:,sl,:,0];k=ids[:,sl,:,1];w=weights_pair[:,sl].copy()
  value=t0[None,sl,None]*q[np.maximum(j,0)]/i[np.maximum(k,0)];value=np.where((j>=0)&(k>=0),value,0)
  # Withhold the lower half of positive candidate weights within each seed and target.
  ordered=np.sort(np.where(w>0,w,np.inf),axis=2);num=(w>0).sum(2);threshold=np.take_along_axis(ordered,np.maximum(0,(num-1)//2)[:,:,None],axis=2)
  ww=np.where(w>=threshold,w,0);ww/=np.maximum(1e-10,ww.sum(2,keepdims=True))
  a=value.transpose(1,0,2).reshape(len(P[sl]),-1);z=ww.transpose(1,0,2).reshape(len(P[sl]),-1);qu=pairquant(a,z);qu[z.sum(1)==0]=P[sl][z.sum(1)==0,None];vq[sl]=qu[:,[0,2]]
 e1=np.maximum(0,l-vq[:,0]);e2=np.maximum(0,vq[:,1]-u);lstrong=np.maximum(0,l-e1);ustrong=u+e2
 shuffle=np.zeros((len(d),2));issued=d.issued.to_numpy() if 'issued' in d else None;released=d.released.to_numpy() if 'released' in d else None
 for _,idx in d.groupby(['cell','protocol','landmark'],sort=False).indices.items():
  rng=np.random.default_rng(bd.seed(str(idx[0])));past=[]
  for k in idx:
   avail=[v for v in past[-64:] if issued is None or released[v]<=issued[k]]
   if avail:
    j=rng.choice(avail);shuffle[k]=[max(0,l[j]-d.zlo.iloc[j]),max(0,d.zhi.iloc[j]-u[j])]
   past.append(k)
 out=d[KEY].copy();out['strong_L']=lstrong;out['strong_U']=ustrong;out['shuffled_L']=np.maximum(0,l-shuffle[:,0]);out['shuffled_U']=u+shuffle[:,1];out.to_pickle(O/(tag+'_support.pkl'))
 if tag!='nasa':return
 old=pd.read_csv(BASE/'es_improve/results/tails/bands.csv.gz');old=old[(old.split=='aging22')&(old.arm=='envelope90')].set_index(KEY)
 co=json.loads((BASE/'es_standard/inputs/aging_cohorts.json').read_text())
 siblings={f'B{v:04}':f'B{a[0]:04}' for a in co for v in a[1:]};records=[]
 for cell,donor in siblings.items():
  target=d[d.cell==cell];source=d[(d.cell==donor)&d.event]
  for c,m in [('P1','P1'),('es','es')]:
   model=joblib.load(LO/('band_'+m+'.joblib'));raw=d.copy().loc[target.index].reset_index(drop=True);pc=raw[m].to_numpy()
   zlo=raw.zlo.to_numpy().copy();zhi=raw.zhi.to_numpy().copy()
   for lm,sg in source.groupby('landmark'):
    sel=np.flatnonzero(raw.landmark.to_numpy()==lm);samp=sg.iloc[np.linspace(0,len(sg)-1,min(len(sg),48)).astype(int)]
    rr=(samp.target_s-samp[m]).to_numpy()
    if len(rr)>=19 and len(sel):l0,u0=np.quantile(rr,[.05,.95]);zlo[sel]=np.minimum(zlo[sel],raw.P1.to_numpy()[sel]+l0);zhi[sel]=np.maximum(zhi[sel],raw.P1.to_numpy()[sel]+u0)
   raw['zlo']=zlo;raw['zhi']=zhi;bands=apply(raw,m,model)
   oa=old.reindex(pd.MultiIndex.from_frame(raw[KEY]));shift=pc-raw.es.to_numpy();assert oa.lo.notna().all()
   bands['legacy_union_L']=np.maximum(0,oa.lo.to_numpy()+shift);bands['legacy_union_U']=np.maximum(bands.legacy_union_L,oa.hi.to_numpy()+shift)
   records.append(pd.concat([raw[KEY],bands],axis=1).assign(point=m,donor=donor))
 pd.concat(records,ignore_index=True).to_pickle(O/'sibling22_bands.pkl')
if __name__=='__main__':variants(sys.argv[1])
