from data import *
from scipy.stats import binomtest,beta
from scipy.special import expit
from sklearn.metrics import average_precision_score
import json,itertools
O=HERE/'out';RPT=O/'tables';RPT.mkdir(exist_ok=True)
COHORT=json.loads((BASE/'es_standard/inputs/aging_cohorts.json').read_text())
PERMS=['perm'+str(i) for i in range(1,21)]
def groupmean(a,c):return pd.Series(np.asarray(a)).groupby(np.asarray(c)).mean().mean()
def km_curves():
 d=pd.read_pickle(O/'nasa_base.pkl');d=d[d.panel=='F6'];curves={}
 for keys,sub in [(('ALL',0),d),*d.groupby(['protocol','landmark'])]:
  if len(sub)<30:continue
  tt=sub.target_s.to_numpy();tt,ix=np.unique(tt,return_inverse=True);all=np.bincount(ix);ce=np.bincount(ix,weights=~sub.event.to_numpy());risk=np.cumsum(all[::-1])[::-1];G=np.cumprod(1-ce/risk)
  curves[keys]=(tt,np.r_[1.,G])
 return curves
def censor_weights(d,curves):
 result=np.ones(len(d))
 for key,ix in d.groupby(['protocol','landmark']).indices.items():
  t,G=curves.get(key,curves['ALL',0]);result[ix]=1./np.clip(G[np.searchsorted(t,d.target_s.to_numpy()[ix],side='left')],.05,1.)
 return result
def resample(cellarr,panel,seed=271020):
 n=len(cellarr);rng=np.random.default_rng(seed);cells=list(cellarr)
 if panel=='X8':
  idx1=[i for i,c in enumerate(cells) if c in ['CS2-8','CS2-21','CS2-33','CS2-34']];idx2=[i for i in range(n) if i not in idx1]
  return np.column_stack([rng.choice(z,(10000,len(z)),replace=True) for z in [idx1,idx2] if len(z)])
 return rng.integers(0,n,size=(10000,n))
def panelslots(d):
 g=d.copy()
 hist=g.history.to_numpy();g['history_bin']=np.select([hist==0,hist<4,hist<19],['0','1-3','4-18'],default='19+')
 prior=np.full(len(g),None,dtype=object)
 for cell,ii in g.groupby('cell',sort=False).indices.items():
  c=g.iloc[ii];ep=c.drop_duplicates('id');local=ep.id.to_numpy();pr=ep.protocol.to_numpy()
  if 'issued' in ep and ep.issued.notna().all():
   ts=ep.issued.to_numpy();en=ep.released.to_numpy();order=np.argsort(en,kind='stable')
   last=np.searchsorted(en[order],ts,'right')-1
   prev={k:pr[order[j]] if j>=0 else None for k,j in zip(local,last)}
  else:prev=dict(zip(local,[None,*pr[:-1]]))
  prior[ii]=c.id.map(prev).to_numpy()
 g['prior_protocol']=prior
 for panel,sub in g.groupby('panel',sort=False):
  yield panel,'all',sub
  for col in ['protocol','ambient','landmark','history_bin']:
   for v,a in sub.groupby(col):yield panel,col+'='+str(v),a
  for name,mask in [('high_I',sub.i300>=2.5),('protocol_switch',sub.prior_protocol.notna()&(sub.protocol!=sub.prior_protocol))]:
   if mask.any():yield panel,name,sub[mask]
def score(tag):
 d=pd.read_pickle(O/(tag+'_point.pkl')).reset_index(drop=True)
 e=pd.read_pickle(O/(tag+'_extras.pkl'));assert d[KEY].equals(e[KEY])
 for cl in e.columns.difference(d.columns):
  if not (cl.endswith(('_u','_p','_M','_voltage')) or 'head' in cl):d[cl]=e[cl].to_numpy()
 d['P1_RC']=pd.read_pickle(O/(tag+'_RC.pkl')).P1_RC
 ph=pd.read_pickle(O/(tag+'_electro.pkl'))
 for col in ['phys_q','phys_qv','phys_past_qv']:d[col]=ph[col]
 d['electrochem']=d.electrochem.fillna(ph.phys_past_qv) if 'electrochem' in d else ph.phys_past_qv
 # Preserve the original available forecasts and complete the calibration panels with their physical replay.
 from points import simple
 elect=simple(d[KEY+['protocol','target_s','event','i300','coulomb','electrochem']+(['issued','released'] if 'issued' in d else [])]);d['electrochem__full']=elect['electrochem__full'];d['electrochem__shrink']=elect['electrochem__shrink']
 names=[c for c in d if c in ['P1','P1_RC','xgb_same_bank','coulomb','es','rf','xgb','lstm','qdonor_only','idonor_only','same_time_ratio','same_time_add','protocol_last','median5','oldprogress','free','slow','fast','state14','aux','moment','dense_hgb','dense_direct','dense_two','tcn_direct','tcn_two','sparse_direct','sparse_two','sparseTC_direct','sparseTC_two','shuffled_L_direct','shuffled_tcn_direct','electrochem','only_u','only_p','xgb_physics','xgb_pht','xgb_residual','rf_physics','rf_pht','rf_residual','phys_q','phys_qv','phys_past_qv'] or c.startswith(('e0','e1','cap0','cap1','cap4','delay','cond_width','P1_s')) or c.endswith(('__full','__shrink'))]
 names=[k for k in names if k!='oldprogress'];names+=PERMS
 curves=km_curves();d['iw']=censor_weights(d,curves)
 cellrows=[];slices=[];main_names=['P1','e12','xgb_residual__full','e06','e07','es','es__full','electrochem','e18','lstm','rf_physics__full']
 for panel,scope,g in panelslots(d):
  gg=g[g.event]
  if not len(gg):continue
  use=names if scope=='all' else [k for k in main_names if k in g]
  a=gg[use].to_numpy(float);y=gg.target_s.to_numpy()[:,None];ae=abs(a-y)
  for c,idx in gg.groupby('cell').indices.items():
   ii=np.asarray(idx);me=np.nanmean(ae[ii],axis=0);cellrows.extend((panel,scope,c,k,len(ii),x) for k,x in zip(use,me))
  if scope!='all':continue
  for c,grp in g.groupby('cell'):
   known=grp[grp.event]
   if not len(known):continue
   a=known[use].to_numpy(float);y=known.target_s.to_numpy()[:,None];err=a-y;ab=abs(err)
   q9=np.nanquantile(ab,.9,axis=0);tail=np.nanmean(np.where(ab>=q9,ab,np.nan),axis=0);mae=np.nanmean(ab,axis=0);w=known.iw.to_numpy();weighted=np.nansum(w[:,None]*ab,axis=0)/np.maximum(1e-12,np.sum(w[:,None]*np.isfinite(ab),axis=0))
   ep=pd.DataFrame(ab).groupby(known.id.to_numpy()).mean().mean().to_numpy();allraw=grp[use].to_numpy();yy=grp.target_s.to_numpy()[:,None];mask=grp.event.to_numpy()[:,None];low=np.nanmean(np.where(mask,abs(allraw-yy),np.maximum(0,yy-allraw)),axis=0)
   for j,k in enumerate(use):slices.append([panel,c,k,len(grp),len(known),mae[j],np.nanmean(err[:,j]),np.sqrt(np.nanmean(err[:,j]**2)),q9[j],tail[j],ep[j],weighted[j],low[j],np.isfinite(ab[:,j]).sum(),w.sum()**2/(w@w)])
 cf=pd.DataFrame(cellrows,columns=['panel','scope','cell','model','observed','mae']);cf.to_csv(RPT/(tag+'_cell_mae.csv.gz'),index=False)
 detailed=pd.DataFrame(slices,columns=['panel','cell','model','rows','obs','mae','bias','rmse','p90','worst_decile_mean','episode_mae','ipcw_mae','all_mae_lower_bound','finite_observed','IPCW_effective_n']);detailed.to_csv(RPT/(tag+'_point_details.csv.gz'),index=False)
 pp=cf.groupby(['panel','scope','model']).agg(cells=('cell','nunique'),observed=('observed','sum'),mae=('mae','mean')).reset_index();pp['unit']=np.where(pp.panel=='XD','source_file','physical_cell');pp.to_csv(RPT/(tag+'_point_scores.csv.gz'),index=False)
 pairs=[];targetlist=['xgb_residual__full','e12','e06','e07','es__full','P1_RC','free','e13','e10','rf_physics__full']
 secondary=[('e02','e01'),('e05','e02'),('e05','e03'),('e05','e04'),('e08','same_time_ratio'),('e09','e08_qsame'),('e10','e09'),('e12','e11'),('e13','e12'),('state14','e13'),('P1','state14'),('P1','aux'),('P1','moment'),('dense_direct','lstm'),('tcn_direct','dense_direct'),('dense_direct','dense_hgb'),('shuffled_L_direct','dense_direct'),('shuffled_tcn_direct','tcn_direct')]
 for panel,g in cf[cf.scope=='all'].groupby('panel'):
  if panel=='XD':continue
  wide=g.pivot(index='cell',columns='model',values='mae');bb=resample(wide.index,panel)
  cohort_positions=cohort_draws=None
  for a,b in [('P1',k) for k in targetlist]+secondary:
   if a not in wide or b not in wide:continue
   diff=(wide[a]-wide[b]).dropna()
   if len(diff)!=len(wide):continue
   arr=diff.to_numpy();samples=arr[bb].mean(1);lo,hi=np.quantile(samples,[.025,.975]);wins=(arr<0).sum();neq=(arr!=0).sum();cm=np.nan;ch=np.nan
   if panel=='N30':
    if cohort_positions is None:
     cohort_positions=[[wide.index.get_loc(f'B{c:04}') for c in grp] for grp in COHORT]
     cohort_draws=resample(range(len(cohort_positions)),'cohort')
    cohort=np.array([arr[pos].mean() for pos in cohort_positions])
    cc=cohort[cohort_draws].mean(1);cm,ch=np.quantile(cc,[.025,.975])
   loo=(arr.sum()-arr)/(len(arr)-1) if len(arr)>1 else np.array([np.nan])
   pairs.append([panel,a,b,len(wide),wide[a].mean(),wide[b].mean(),arr.mean(),100*(-arr.mean())/wide[b].mean() if wide[b].mean()>0 else np.nan,lo,hi,wins,binomtest(wins,neq).pvalue if neq else 1,loo.min(),loo.max(),cm,ch])
 pd.DataFrame(pairs,columns=['panel','candidate','reference','cells','candidate_mae','reference_mae','delta_s','reduction_pct','lo95','hi95','wins','sign_p','loo_min','loo_max','cohort_lo','cohort_hi']).to_csv(RPT/(tag+'_pairs.csv'),index=False)
 # Component errors, preservation of sign in the physical identity, and impossible endpoints.
 zz=[]
 for (panel,pro),g in d[d.event&(d.Q>0)&(d.Ibar>0)].groupby(['panel','protocol']):
  a=np.log(g.qhat/g.Q);b=np.log(g.ihat/g.Ibar);time=np.log(g.e05/g.target_s)
  zz.append([panel,pro,len(g),g.cell.nunique(),groupmean(abs(g.qhat-g.Q),g.cell),groupmean(abs(g.ihat-g.Ibar),g.cell),a.mean(),b.mean(),np.cov(a,b)[0,1] if len(g)>1 else np.nan,np.max(abs(a-b-time)),g.identity_error.max(),(g.e05_endpoint<=0).sum(),groupmean(abs(3600*g.Q/np.maximum(.25,g.i300)-g.target_s),g.cell),groupmean(abs(3600*np.maximum(0,g.previous_cap-g.ah)/g.Ibar-g.target_s),g.cell)])
 pd.DataFrame(zz,columns=['panel','protocol','n','cells','Q_mae_Ah','I_mae_A','bias_logQ','bias_logI','covariance','max_log_identity','same_donor_identity','premature_zero','oracle_Q','oracle_I']).to_csv(RPT/(tag+'_components.csv'),index=False)
 # State identification diagnostics and martingale innovation by causal conditioning groups.
 m=pd.concat([d[[*KEY,'panel','protocol','event','t','v','i300','ah','terminal','target_s']],e.drop(columns=KEY)],axis=1);state=[]
 for method in ['state15','state14','aux','moment','free','slow','fast']:
  for (panel,pr),g in m.groupby(['panel','protocol']):
   obs=g[g.event];u=g[method+'_u'];incs=g.groupby('id')[method+'_u'].diff();cur=g[method+'_M'];nxt=g.groupby('id')[method+'_M'].shift(-1);nextM=nxt.fillna(g.terminal);delta=nextM-cur
   for regime,gm in [('all',np.ones(len(g),bool)),('high',g.i300>=2.5),('low',g.i300<2.5)]:
    ii=np.asarray(gm)
    if not ii.any():continue
    g1=g[ii];ok=g1.event
    state.append([panel,pr,regime,method,len(g1),int(ok.sum()),float((g1.loc[ok,method+'_M']-g1.loc[ok,'terminal']).abs().mean()),float((g1.loc[ok,method+'_u']-g1.loc[ok,'ah']/g1.loc[ok,'terminal']).abs().mean()),float((g1[method+'_voltage']-g1.v).abs().mean()),float((incs[ii]<-1e-5).sum()),float(delta[ii].mean()),float(cur[ii].std()),int(delta[ii].notna().sum()),float(np.average(delta[ii].dropna(),weights=d.loc[delta[ii].dropna().index,'iw'])) if delta[ii].notna().any() else np.nan])
 pd.DataFrame(state,columns=['panel','protocol','load','mode','n','events','terminal_mae_Ah','progress_mae','voltage_mae_V','monotonic_violations','mean_revision_Ah','endpoint_sd','known_revisions','ipcw_mean_revision_Ah']).to_csv(RPT/(tag+'_state_diagnostics.csv'),index=False)
def riskbounds(g,a):
 y=g.target_s.to_numpy();ev=g.event.to_numpy();f=ev&(y<900);unk=(~ev)&(y<900);success=y>=900
 return [len(a),a.sum(),(a&f).sum(),(a&(f|unk)).sum(),(a&success).sum(),(a&(success|unk)).sum(),(a&unk).sum()]
def bandmetrics(tag):
 raw=pd.read_pickle(O/(tag+'_point.pkl'));data=[];serv=[];delta=[];curves=km_curves()
 for point in ['P1','e12','es']:
  b=pd.read_pickle(O/(tag+'_bands_'+point+'.pkl'));assert raw[KEY].equals(b[KEY]);d=raw.copy()
  if point=='P1':
   sup=pd.read_pickle(O/(tag+'_support.pkl'))
   for col in sup.columns.difference(KEY):b[col]=sup[col].to_numpy()
  arms=[c[:-2] for c in b if c.endswith('_L')]
  iw=censor_weights(d,curves)
  for panel,g0 in d.groupby('panel'):
   for scope,g in [('all',g0),*list(g0.groupby('protocol'))]:
    for cell,cc in g.groupby('cell'):
     ix=cc.index.to_numpy();ev=cc.event.to_numpy();y=cc.target_s.to_numpy();s=len(ix)
     for arm in arms:
      l=b[arm+'_L'].to_numpy()[ix];u=b[arm+'_U'].to_numpy()[ix];cover=(l<=y)&(y<=u);inc=cover&ev
      score=u-l+20*np.maximum(0,l-y)+20*np.maximum(0,y-u)
      data.append([point,panel,scope,cell,arm,s,int(ev.sum()),cover[ev].mean() if ev.any() else np.nan,(y[ev]<l[ev]).mean() if ev.any() else np.nan,(y[ev]>u[ev]).mean() if ev.any() else np.nan,(u-l).mean(),score[ev].mean() if ev.any() else np.nan,inc.mean(),(inc|(~ev&(y<u))).mean(),np.average(cover[ev],weights=iw[ix][ev]) if ev.any() else np.nan])
     if scope!='all':continue
     A={'always':np.ones(s,bool),'defer':np.zeros(s,bool),'point':cc[point].to_numpy()>=900,'lower_ABC':b.e25_separate_L.to_numpy()[ix]>=900,'lower_CQR':b.cqr_asym_rich_L.to_numpy()[ix]>=900,'learned':b.service_select.to_numpy()[ix]}
     for name,a in A.items():serv.append([point,panel,cell,name,*riskbounds(cc,a)])
     for name in ['lower_ABC','learned']:
      ac=A[name].astype(int)-A['lower_CQR'].astype(int);known=ev&(y<900);unk=~ev&(y<900);lo=np.sum(ac*known+np.minimum(ac,0)*unk)/s;hi=np.sum(ac*known+np.maximum(ac,0)*unk)/s;delta.append([point,panel,cell,name,lo,hi])
 cf=pd.DataFrame(data,columns=['point','panel','scope','cell','arm','n','events','coverage','lower_miss','upper_miss','width','score','coverage_lo','coverage_hi','ipcw_coverage']);cf.to_csv(RPT/(tag+'_interval_cells.csv.gz'),index=False)
 cf.groupby(['point','panel','scope','arm']).agg(cells=('cell','nunique'),observed=('events','sum'),rows=('n','sum'),**{k:(k,'mean') for k in ['coverage','lower_miss','upper_miss','width','score','coverage_lo','coverage_hi','ipcw_coverage']}).reset_index().to_csv(RPT/(tag+'_interval_summary.csv.gz'),index=False)
 pairs=[]
 for (point,panel),g in cf[cf.scope=='all'].groupby(['point','panel']):
  if panel=='XD':continue
  for field in ['coverage','width','score']:
   vals=g.pivot(index='cell',columns='arm',values=field).dropna(); 
   if vals.empty:continue
   ix=resample(vals.index,panel)
   for ref in ['cqr_asym_rich','e24','e22self','e21']:
    diff=(vals.e25_separate-vals[ref]).to_numpy();l,u=np.quantile(diff[ix].mean(1),[.025,.975]);pairs.append([point,panel,field,ref,diff.mean(),l,u])
 pd.DataFrame(pairs,columns=['point','panel','measure','ref','delta','lo','hi']).to_csv(RPT/(tag+'_interval_pairs.csv'),index=False)
 ss=pd.DataFrame(serv,columns=['point','panel','cell','rule','assigned','accepted','fail_lo','fail_hi','complete_lo','complete_hi','unknown_accepted']);ss.to_csv(RPT/(tag+'_service_cells.csv'),index=False)
 pd.DataFrame(delta,columns=['point','panel','cell','rule_vs_CQR','failure_delta_lo','failure_delta_hi']).to_csv(RPT/(tag+'_service_delta.csv'),index=False)
def policy_metrics():
    files = sorted((O / 'policy').glob('assets_*.csv.gz'))
    d = pd.concat((pd.read_csv(p) for p in files), ignore_index=True)
    groups = d.groupby(['phase', 'condition', 'h', 'arm'])
    metrics = ('cost', 'complete', 'eod', 'reads', 'Qreads', 'Ireads')
    summary = groups.agg(assets=('asset', 'nunique'), **{k: (k, 'mean') for k in metrics})
    summary.reset_index().to_csv(RPT / 'policy_summary.csv', index=False)
    comparisons = [('D05','D02'), ('D05','D04'), ('D05','D03'),
                   ('D07','D05'), ('D06','D05'), ('D02','D01fixed')]
    results = []
    draws = None
    for (phase, condition, horizon), group in d.groupby(['phase', 'condition', 'h']):
        arms = {name: frame.sort_values('asset') for name, frame in group.groupby('arm')}
        for candidate, reference in comparisons:
            if candidate not in arms or reference not in arms:
                continue
            a, b = arms[candidate], arms[reference]
            if not np.array_equal(a.asset.to_numpy(), b.asset.to_numpy()):
                raise ValueError(f"unmatched assets in {candidate} and {reference}")
            size = len(a)
            if draws is None or draws.shape[1] != size:
                draws = np.random.default_rng(271025).integers(0, size, (10000, size))
            a_events, b_events = (a.eod > 0).sum(), (b.eod > 0).sum()
            upper = 1 if a_events == size else beta.ppf(.975, a_events + 1, size - a_events)
            lower = 0 if b_events == 0 else beta.ppf(.025, b_events, size - b_events + 1)
            conservative = upper - lower / horizon
            a_jobs = int(round(a.eod.sum() * horizon))
            b_jobs = int(round(b.eod.sum() * horizon))
            for metric in ('cost', 'complete', 'eod', 'reads'):
                diff = a[metric].to_numpy() - b[metric].to_numpy()
                lo = hi = 0.
                if np.any(diff):
                    means = np.empty(len(draws))
                    for start in range(0, len(draws), 256):
                        batch = slice(start, start + 256)
                        means[batch] = diff[draws[batch]].mean(axis=1)
                    lo, hi = np.quantile(means, [.025, .975])
                results.append([phase, condition, horizon, candidate, reference, metric,
                                size, a[metric].mean(), b[metric].mean(), diff.mean(),
                                lo, hi, a_jobs, b_jobs, conservative])
    columns = ['phase','condition','h','candidate','reference','metric','assets',
               'candidate_value','reference_value','delta','lo','hi','candidate_eod_jobs',
               'reference_eod_jobs','conservative_delta_upper']
    pd.DataFrame(results, columns=columns).to_csv(RPT / 'policy_paired.csv', index=False)
if __name__=='__main__':
 for a in sys.argv[2:]: globals()[a]() if a=='policy_metrics' else globals()[a](sys.argv[1])
