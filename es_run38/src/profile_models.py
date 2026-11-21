from stages import *
from basefit import trainheads,mat
import resource,platform
def profile(name):
 b=bank(V[:1]);d,w,x,y,mask=b;rec=[];f=LO/(name+'_choice.json');conf=json.loads(f.read_text());e=conf['epoch'];sd=17
 dir=LO/'neural'/f'{name}_{sd}_all';sc=[np.array(v,dtype='f') for v in json.loads((dir/'scale.json').read_text())];dat=prep(w,x,y,mask,sc);m=Model(name);m.load_state_dict(torch.load(dir/f'{e}.pt',weights_only=True));m.eval()
 idx=np.flatnonzero(mask[:,-1]);ui=idx[0];args=[dat[k][ui:ui+1] for k in [0,1,6,7]];T=4 if m.sparse else 211
 if m.tcn:mac=sum(T*lay.in_channels*lay.out_channels*3 for lay in m.blocks)
 else:mac=T*4*32*(10+32)
 mac+=4*m.head.in_features*m.head.out_features
 with torch.no_grad():
  for j in range(120):
   start=time.perf_counter_ns();m(*args);end=time.perf_counter_ns()
   if j>=20:rec.append((end-start)/1e6)
 hist=json.loads((dir/'training.json').read_text())
 return [name,e,sum(p.numel() for p in m.parameters()),mac,np.median(rec),np.quantile(rec,.95),next(x['wall_s'] for x in hist if x['epoch']==e),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024]
if __name__=='__main__':
 names=['dense_direct','dense_two','tcn_direct','tcn_two','state15','sparse_direct']
 df=pd.DataFrame([profile(m) for m in names],columns=['model','epoch','params','approx_MAC_per_episode','batch1_median_ms','batch1_p95_ms','seed17_train_wall_s','process_peak_MiB']);df['torch']=torch.__version__;df['platform']=platform.machine();df.to_csv(OUT/'tables/model_costs.csv',index=False)
