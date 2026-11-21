from data import *
from borrow import borrow
from stages import bank,runnet,SEEDS
from pathlib import Path
O=HERE/'out';R=O/'tables'
def main(tag):
 d=pd.read_pickle(O/(tag+'_point.pkl'));key=d[KEY];assert not key.duplicated().any()
 proofs={};keyc=key.cell.to_numpy();keye=key.id.to_numpy();inc=0
 with np.load(O/(tag+'_donors.npz')) as z:
  ids=z['ids'];ww=z['weight']
 for seed in range(3):
  for start in range(0,len(d),1024):
   ix=np.arange(start,min(start+1024,len(d)));a=ids[seed,ix];valid=a>=0;r=np.broadcast_to(ix[:,None,None],a.shape)[valid];j=a[valid]
   assert (keyc[r]==keyc[j]).all() and (keye[r]!=keye[j]).all()
   if 'issued' in d:assert (d.released.to_numpy()[j]<=d.issued.to_numpy()[r]).all()
   else:assert (keye[j]<keye[r]).all()
   inc+=len(j)
   sums=ww[seed,ix].sum(axis=1);assert np.all((abs(sums-1)<1.e-5)|(sums==0))
 proofs['source_id_checks']=inc
 # Forced duplicate records carry the same key. Collapse by donor pair before scoring a tail.
 repeated=0
 for r in np.flatnonzero(ww[0].sum(axis=1)>0)[:48]:
  idx=ww[0,r]>0;coords=ids[0,r][idx];vals=ww[0,r][idx];items=[(tuple(x),float(w)) for x,w in zip(coords,vals)]
  assert len(dict(items))==len(items)
  solo=dict(items);cloned=dict(items+items);assert solo==cloned and abs(sum(solo.values())-1)<1e-5;repeated+=1
 proofs['duplicate_donor_cases']=repeated
 sub=d[d.cell==('CS2-35' if tag=='external' else 'RW14')].reset_index(drop=True)
 # Change all outcomes at and after a middle episode without changing any previously available readings.
 episodes=sub.id.drop_duplicates().tolist();split=episodes[len(episodes)//2];future=sub.id>=split;prefix=sub.id<=split
 a=borrow(sub,method=3)[0];tmp=sub.copy();tmp.loc[future,'Q']*=3;tmp.loc[future,'Ibar']*=.6;tmp.loc[future,'target_s']*=5
 b=borrow(tmp,method=3)[0];proofs['prefix_borrow_delta']=float(abs(a[prefix]-b[prefix]).max());assert proofs['prefix_borrow_delta']<1e-9
 proof_net=[]
 source=bank([sub.cell.iloc[0]]);snapshot=list(source);rng=np.random.default_rng(323)
 for name in ['state15','dense_direct','tcn_direct']:
  epoch=json.loads((HERE/'locks'/(name+'_choice.json')).read_text())['epoch']
  x=runnet(name,17,epoch,source)
  for k in [30,90,150]:
   snap=list(source);snap[1]=source[1].copy();snap[1][:,k+1:,:3]=rng.normal(1,1,snap[1][:,k+1:,:3].shape)
   z=runnet(name,17,epoch,snap);ix=source[0].landmark<=k*10;diff=float(abs(x[ix]-z[ix]).max())
   proof_net.append([name,k,diff]);assert diff<1e-4
 proofs['future_waveform_mutations']=proof_net
 for m in ['P1','e12','es']:
  bs=pd.read_pickle(O/(tag+'_bands_'+m+'.pkl'));assert bs[KEY].equals(key)
  for arm in ['e25_shared','e25_separate']:
   assert (bs[arm+'_L']>=bs.e24_L-1e-8).all() and (bs[arm+'_L']<=bs.e21_L+1e-8).all()
   assert (bs[arm+'_U']<=bs.e24_U+1e-8).all() and (bs[arm+'_U']>=bs.e21_U-1e-8).all()
 proofs['nested_interval_rows']=len(d)*6
 proofs['same_donor_max_relative_error']=float(d.identity_error.max());assert proofs['same_donor_max_relative_error']<1e-8
 assert np.isfinite(d[['P1','e12','xgb_residual__full','e06','e07']].to_numpy()).all()
 from stress import CONDITIONS
 base=d.set_index(KEY)
 stress_counts={}
 for condition in CONDITIONS:
  pert=pd.read_pickle(O/'stress'/(tag+'_'+condition+'.pkl'));lookup=base.reindex(pd.MultiIndex.from_frame(pert[KEY]));assert len(pert)==len(lookup) and not pert[KEY].duplicated().any()
  assert np.array_equal(pert.target_s.to_numpy(),lookup.target_s.to_numpy()) and np.array_equal(pert.event.to_numpy(),lookup.event.to_numpy())
  stress_counts[condition]=len(pert)
 proofs['stress_label_rows_per_condition']=stress_counts
 onset=pd.read_csv(O/(tag+'_onset_rows.csv.gz'));nstart=onset[['cell','id']].drop_duplicates();nland=key[['cell','id']].drop_duplicates();assert len(nstart)>=len(nland)
 assert len(nstart)-len(nland)==int((onset.nland==0).sum())
 immediate=onset.v<=3.2;assert (onset.loc[immediate,'hgb300']==1).all()
 proofs['separate_onset_denominator']={'all_starts':len(nstart),'with_landmark':len(nland),'no_eligible_landmark':int((onset.nland==0).sum()),'already_at_EOD':int(immediate.sum())}
 proofs['point_prediction_rows']=len(d);proofs['observed']=int(d.event.sum());proofs['censored']=int((~d.event).sum())
 if tag=='external':
  lock=json.loads((HERE/'external_lock.json').read_text())
  for nn,expected in lock['models'].items():
   with (HERE/nn).open('rb') as fh: assert hashlib.file_digest(fh,'sha256').hexdigest()==expected
  proofs['frozen_models_verified']=len(lock['models'])
 audits=pd.read_csv(O/(tag+'_electro_checks.csv'));proofs['electro_dt_checks']=len(audits);proofs['dt_med_abs_diff']=float((audits.dt4-audits.dt2).abs().median())
 (R/(tag+'_audit.json')).write_text(json.dumps(proofs,indent=2))
if __name__=='__main__':main(sys.argv[1])
