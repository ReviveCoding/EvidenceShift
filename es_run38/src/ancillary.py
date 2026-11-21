from metrics import *
from points import fitcharge
from borrow import borrow
from bands import quant,weights
import joblib,sys
def run(tag):
 d=pd.read_pickle(O/(tag+'_point.pkl'));co=fitcharge(d)[1][:,0];dup=borrow(d,coords=np.column_stack([co,co])/np.sqrt(2))[0];cnt=[]
 aug=pd.read_pickle(O/(tag+'_extras.pkl'))
 assert d[KEY].equals(aug[KEY])
 for pa,g in d.groupby('panel'):
  ix=g.index;err=np.abs(dup[ix]-g.e12.to_numpy());cnt.append([pa,len(g),err.max(),np.count_nonzero(err>1e-7)])
 pd.DataFrame(cnt,columns=['panel','rows','max_delta_s','over_tolerance']).to_csv(RPT/(tag+'_duplicate_coordinate.csv'),index=False)
 rows=[];extra=[]
 for center in ['P1','e12','es']:
  b=pd.read_pickle(O/(tag+'_bands_'+center+'.pkl'))
  if tag=='nasa':
   i=d[d.panel=='C4'].index;w=weights(d.loc[i]);cw=np.average((b.cqr_asym_rich_U-b.cqr_asym_rich_L).loc[i],weights=w)
   for arm in ['e25_separate','e25_shared','e25_shared_offsets','e25_matchedwidth_separate','e24','cqr_asym_rich']:
    width=np.average((b[arm+'_U']-b[arm+'_L']).loc[i],weights=w);o=d.loc[i].event;ii=d.loc[i].index[o];wg=weights(d.loc[ii]);l=b[arm+'_L'].loc[ii];u=b[arm+'_U'].loc[ii];y=d.target_s.loc[ii];lower=np.average(y<l,weights=wg);upper=np.average(y>u,weights=wg)
    extra.append([center,arm,width,cw,(width-cw)/cw,abs(width/cw-1)<=.02,lower,upper,lower<=.05 and upper<=.05])
  for (pa,cell),g in d.groupby(['panel','cell']):
   z=g[g.event]
   if not len(z):continue
   i=z.index;yy=z.target_s;origL=d.oldLo.loc[i];origU=d.oldHi.loc[i]
   for name,lo,hi in [('archive_raw',origL,origU),('archive_recenter',np.maximum(0,origL+z[center]-z.es),np.maximum(0,origU+z[center]-z.es))]:
    hi=np.maximum(lo,hi);cov=(lo<=yy)&(yy<=hi);sc=hi-lo+20*np.maximum(0,lo-yy)+20*np.maximum(0,yy-hi);rows.append([center,pa,cell,name,len(i),cov.mean(),(hi-lo).mean(),sc.mean()])
 pd.DataFrame(rows,columns=['center','panel','cell','arm','observed','coverage','width_observed','score']).to_csv(RPT/(tag+'_historical_intervals.csv'),index=False)
 if extra:pd.DataFrame(extra,columns=['center','arm','width','cqr_width','width_gap_frac','within2pct','lower_miss','upper_miss','calibration_target']).to_csv(RPT/'C4_calibration_decisions.csv',index=False)
 ph=pd.read_pickle(O/(tag+'_electro.pkl'));misc=[]
 for pa,ii in d.groupby('panel').indices.items():
  for m in ['phys_q','phys_qv','phys_past_qv']:
   for st,n in ph[m+'_status'].iloc[ii].value_counts().items():misc.append([pa,m,st,n])
 pd.DataFrame(misc,columns=['panel','method','status','rows']).to_csv(RPT/(tag+'_electro_status.csv'),index=False)
if __name__=='__main__':run(sys.argv[1])
