from data import *
from basefit import heads,mat,oldrich
from stages import bank,runnet,ordered
from borrow import borrow,scaled
from points import simple
import joblib
O=HERE/'out';L=HERE/'locks';DEST=O/'stress';DEST.mkdir(exist_ok=True)
CONDITIONS=['grid_clean','spike','spike_median','spike_physical','persistent','persistent_median','persistent_physical','delay30','delay120','missing_T','missing_I','block60']
def data_at(b,condition):
 d,w0,x,y,ma=b;d=d.copy();w=w0.copy()
 if condition.startswith(('spike','persistent')):
  for eid,grp in d.groupby('wi',sort=False):
   g=w[eid];rng=np.random.default_rng(bd.seed(grp.id.iloc[0]));bad=rng.random(len(grp))<.4;sign=rng.choice([-1.,1.],len(grp))
   for lm,s in zip(grp.landmark.to_numpy()[bad],sign[bad]):
    k=lm//10;idx=slice(k,k+1) if condition.startswith('spike') else slice(max(0,k-5),min(211,k+4))
    g[idx,0]+=.22*s;g[idx,1]+=1.8*s
   if condition.endswith(('median','physical')):
    ci,cv,_=bd.fix(np.arange(len(g))*10.,g[:,1],g[:,0],'median' if condition.endswith('median') else 'physics');g[:,1]=ci;g[:,0]=cv
 elif condition in ['delay30','delay120']:
  step=3 if condition=='delay30' else 12;ix=np.maximum(0,np.arange(w.shape[1])-step);w[:,:,:6]=w0[:,ix,:6];w[:,:,7]=np.log1p(np.expm1(w0[:,ix,7])+np.minimum(np.arange(211),step)*10)
 elif condition=='missing_T':w[:,:,2]=np.nan;w[:,:,3]=1;w[:,:,4]=np.log1p(86400)
 elif condition=='missing_I':w[:,:,1]=np.nan;w[:,:,5]=np.nan
 elif condition=='block60':
  for k in [30,90,150,210]:
   sl=slice(k-5,k+1);w[:,sl,:6]=w[:,k-6:k-5,:6];w[:,sl,7]=np.log1p(np.arange(1,7)*10);w[:,sl,8]=0
 cur=np.nan_to_num(w[:,:,1],nan=1.5);t=w[:,:,6].astype(float);dt=np.maximum(0,np.diff(t,axis=1,prepend=t[:,:1]))
 if condition.startswith(('spike','persistent')) or condition=='block60':w[:,:,5]=np.cumsum((np.maximum(cur,0)+np.maximum(np.column_stack([cur[:,0],cur[:,:-1]]),0))*.5*dt/3600,axis=1)
 q0=d.wi.to_numpy();slot=d.landmark.to_numpy()//10;low=np.maximum(0,slot-30)
 d['v']=w[q0,slot,0];d['v0']=w[q0,0,0];d['v_slope']=(d.v-w[q0,low,0])/np.maximum(1,t[q0,slot]-t[q0,low]);d['temp']=w[q0,slot,2];d['missing_temp']=w[q0,slot,3]>0;d['age_temp']=w[q0,slot,4];d['ah']=w[q0,slot,5]
 for size,field in [(7,'i60'),(31,'i300')]:
  ix=np.maximum(0,slot[:,None]-np.arange(size));d[field]=cur[q0[:,None],ix].mean(1)
 if condition=='missing_I':d['ah']=d.t*1.5/3600 # fixed fallback from declared source below
 xx=x.copy();xx[q0,d.landmark.to_numpy()//600]=d[FEAT].to_numpy('f');return(d,w,xx,y,ma)
def runpart(tag,cells,folder):
 b=bank(cells);base=pd.read_pickle(O/(tag+'_base.pkl'));base=base[base.cell.isin(cells)].reset_index(drop=True)
 choice=json.loads((L/'state15_choice.json').read_text());ss=choice['state_scalers'];h=joblib.load(L/'heads.joblib');wh=joblib.load(BASE/'es_standard/inputs/es_aug_last.joblib');tree=joblib.load(L/'trees.joblib')['xgb_residual']
 train=pd.read_pickle(O/'nasa_base.pkl');ft=train[train.panel=='F6'];source_i=float(ft.i300.median())
 for c in CONDITIONS:
  path=folder/(tag+'_'+c+'.pkl'); 
  if path.exists() or (DEST/(tag+'_'+c+'.pkl')).exists():continue
  sub=data_at(b,c);dd=sub[0]
  if c=='missing_I':
   dd['i60']=dd['i300']=source_i;dd['ah']=dd.t*source_i/3600
   sub[2][dd.wi.to_numpy(),dd.landmark.to_numpy()//600]=dd[FEAT].to_numpy('f')
  m=dd.sort_values(KEY).reset_index(drop=True);assert base[KEY].equals(m[KEY]);a=heads(m,h);m=pd.concat([m,a],axis=1)
  x,ph,pro,full=oldrich(m,wh);inp=np.c_[x,ph];M=wh['trees'];direct=M['direct'].predict(inp).clip(0,20000);res=(ph[:,0]+M['residual'].predict(inp)).clip(0,20000);prog=M['progress'].predict(np.c_[x,full]).clip(0,20000);v=m.variable.astype(bool);gw=np.array([wh['routing'][int(z)] for z in 2*v+(m.i300>=2.5)]);m['es']=(1-gw)*np.where(v,prog,res)+gw*direct
  m['xgb_residual']=(tree.predict(np.c_[x,ph,pro])+ph[:,0]).clip(0,20000);ada=simple(m)
  ps=[];zs=[];ws=[];supp=[]
  for j,sd in enumerate([17,42,97]):
   arr=ordered(m,dd,runnet('state15',sd,choice['epoch'],sub));mid,scale=ss[f"{sd}_{choice['epoch']}"];co=(arr[:,2:4]-mid)/scale;p,summary,extra=borrow(m,coords=co,save=True);ps.append(p);zs.append(extra[0]);ws.append(extra[1]);supp.append(summary)
  from points import pairquant
  z=np.concatenate(zs,1);wt=np.concatenate(ws,1)/3;quant=pairquant(z,wt);p=np.mean(ps,0);q=np.mean(supp,0);quant[wt.sum(1)==0]=p[wt.sum(1)==0,None]
  mean=np.sum(wt*z,axis=1);m['candidate_sd']=np.sqrt(np.maximum(0,np.sum(wt*(z-mean[:,None])**2,axis=1)))
  m['P1']=p;m['zlo']=quant[:,0];m['zhi']=quant[:,2];m['effective_support']=q[:,4];m['unique_support']=q[:,1];m['e12']=borrow(m,coords=scaled(np.c_[ft.ah/ft.previous_cap,np.zeros(len(ft))],np.c_[m.ah/m.previous_cap,np.zeros(len(m))]))[0]
  m['xgb_residual__full']=ada.xgb_residual__full;m['es__full']=ada.es__full
  m[KEY+['panel','event','target_s','P1','e12','e05','es','es__full','xgb_residual__full','zlo','zhi','effective_support','unique_support','candidate_sd',*FEAT]].to_pickle(path)
  del sub,m,z,wt,zs,ws,extra;import gc;gc.collect()
def run(tag):
 cells=N+R+H if tag=='nasa' else ['CS2-'+str(i) for i in [8,21,33,34,35,36,37,38]]
 dirs=[];tmp=Path('/tmp/evidence38_stress');tmp.mkdir(exist_ok=True)
 for lo in range(0,len(cells),3):
  folder=tmp/(tag+str(lo));folder.mkdir(exist_ok=True);dirs.append(folder);runpart(tag,cells[lo:lo+3],folder);print(tag,'cells',lo+1,min(len(cells),lo+3),flush=True)
 for c in CONDITIONS:
  out=DEST/(tag+'_'+c+'.pkl')
  if not out.exists():
   q=pd.concat([pd.read_pickle(f/(tag+'_'+c+'.pkl')) for f in dirs],ignore_index=True).sort_values(KEY).reset_index(drop=True);q.to_pickle(out)
if __name__=='__main__':run(sys.argv[1])
