"""Paired comparisons on exactly the same outcomes, one vote per cell."""
from collections import defaultdict, deque
from shared import *

MATCHED=[f'{fam}_{tag}' for fam in ['xgb','rf'] for tag in ['physics','pht','residual']]
BASE=['es','xgb','rf','lstm','electrochem','coulomb']+MATCHED
SIMPLE=['last','median5','matched_last','protocol_last','protocol_median5']
PANEL=['aging30','room_rw4','hot_rw8']
RAW_ARMS=['es_route','old_route','xgb_default','rf_default','lstm_seed17','lstm_seed42','lstm_seed97','phys_q','phys_qv','phys_past_qv']
FAMILIES=BASE+SIMPLE+[m+'__'+style for style in ['shrink','full'] for m in BASE]
ALL=FAMILIES+RAW_ARMS
def joined():
    allrows=panel()
    d=allrows[allrows.split.isin(PANEL)].copy()
    for file in [INPUT/'locked_references.csv.gz']+[RESULT/(f+'_predictions.csv.gz') for f in ['xgb','rf','lstm','electrochem','xgb_matched','rf_matched']]:
        add=read_table(file)
        assert not add.duplicated(KEY).any()
        d=d.merge(add,on=KEY,how='left',validate='one_to_one')
    d['coulomb']=coulomb(d)
    assert d[BASE].notna().all().all()
    return d.sort_values(KEY).reset_index(drop=True)
def replay(d):
    raw=d[BASE].to_numpy();fallback=raw[:,BASE.index('coulomb')];protocols=d.protocol.to_numpy();out={k:np.empty(len(d)) for k in SIMPLE}
    shr=raw.copy();full=raw.copy()
    prior=np.zeros(len(d),dtype=int);hist_count=prior.copy()
    amperage=d.i300.to_numpy();landmarks=d.landmark.to_numpy()
    events=d.event.to_numpy();target=d.target_s.to_numpy()
    for cell,g in d.groupby('cell',sort=False):
        database=defaultdict(lambda:deque(maxlen=64))
        observed_times=defaultdict(lambda:deque(maxlen=5))
        protocol_times=defaultdict(lambda:deque(maxlen=5))
        for episode,records in g.groupby('id',sort=False):
            positions=records.index.to_numpy()
            assert len(set(landmarks[positions]))==len(positions)
            for k in positions:
                lm=landmarks[k];hist=database[lm];last=observed_times[lm]
                out['last'][k]=last[-1] if last else fallback[k]
                out['median5'][k]=np.median(last) if last else fallback[k]
                permitted=protocol_times[(lm,protocols[k])]
                out['protocol_last'][k]=permitted[-1] if permitted else fallback[k]
                out['protocol_median5'][k]=np.median(permitted) if permitted else fallback[k]
                out['matched_last'][k]=raw[k,0]
                if not hist:continue
                a=np.asarray(hist);hist_count[k]=len(a)
                near=a[np.abs(a[:,0]-amperage[k])<=1.]
                if len(near)>=8:a=near
                valid=a[a[:,1]==1]
                prior[k]=n=len(valid)
                if n<4:continue
                residual=np.median(valid[:,2,None]-valid[:,3:],axis=0)
                shr[k]=np.maximum(0,raw[k]+n/(n+8)*residual)
                full[k]=np.maximum(0,raw[k]+residual)
                out['matched_last'][k]=valid[-1,2]
            for k in positions:
                lm=landmarks[k]
                database[lm].append((amperage[k],int(events[k]),target[k],*raw[k]))
                if events[k]:
                    observed_times[lm].append(target[k])
                    protocol_times[(lm,protocols[k])].append(target[k])
    for i,m in enumerate(BASE):
        out[m+'__shrink']=shr[:,i];out[m+'__full']=full[:,i]
    return d.assign(**out,n_prior=prior,n_window=hist_count)
def scopes(rows):
    yield 'all',rows
    for column in ['protocol','landmark','ambient']:
        for val,a in rows.groupby(column):yield f'{column}={val}',a
    for lab,mask in [('current_lt2.5A',rows.i300<2.5),('current_ge2.5A',rows.i300>=2.5),
            ('prior0',rows.n_prior==0),('prior1to3',rows.n_prior.between(1,3)),
            ('prior_lt4',rows.n_prior<4),('prior_ge4',rows.n_prior>=4),('prior_ge19',rows.n_prior>=19)]:
        if mask.any():yield lab,rows[mask]
def losses(d):
    rows=[]
    for (split,cell),g in d[d.event].groupby(['split','cell']):
        arms=[m for m in ALL if g[m].notna().all()]
        for label,s in scopes(g):
            err=s[arms].to_numpy()-s.target_s.to_numpy()[:,None]
            ae=np.abs(err);mae=ae.mean(axis=0);mse=(err**2).mean(axis=0)
            p90=np.quantile(ae,.9,axis=0);bias=err.mean(axis=0)
            for i,m in enumerate(arms):
                rows.append((split,cell,label,m,len(s),mae[i],np.sqrt(mse[i]),bias[i],p90[i],ae[:,i].sum()))
    cells=pd.DataFrame(rows,columns=['split','cell','scope','model','n','mae','rmse','bias','p90ae','sum_ae'])
    write_table(cells,RESULT/'cell_metrics.csv.gz')
    summary=cells.groupby(['split','scope','model']).agg(cells=('cell','nunique'),observed=('n','sum'),mae=('mae','mean'),rmse=('rmse','mean'),bias=('bias','mean'),p90ae=('p90ae','mean'),sum_ae=('sum_ae','sum')).reset_index()
    summary['micro_mae']=summary.pop('sum_ae')/summary.observed
    write_table(summary,RESULT/'metrics.csv')
    return cells
def paired(cells):
    prior=json.loads((INPUT/'aging_cohorts.json').read_text())
    cm={f'B{i:04d}':j for j,cohort in enumerate(prior) for i in cohort}
    allres=[]
    for split,sub in cells[cells.scope=='all'].groupby('split'):
        mat=sub.pivot(index='cell',columns='model',values='mae')
        n=len(mat);rng=np.random.default_rng(20261120)
        # Each row is a bootstrap vector of cell multiplicities.
        weights=rng.multinomial(n,[1/n]*n,size=10000)/n
        gweights=None
        if split=='aging30':
            ids=np.array([cm[cell] for cell in mat.index])
            ng=len(set(ids));multiplicity=rng.multinomial(ng,[1/ng]*ng,size=10000)
            counts=multiplicity[:,ids];gweights=counts/counts.sum(axis=1,keepdims=True)
        vals=mat.to_numpy().T
        cb=weights@vals.T
        gb=gweights@vals.T if gweights is not None else None
        for i,m in enumerate(mat):
            for j,ref in enumerate(mat):
                if i==j:continue
                diff=vals[i]-vals[j]
                lo,hi=np.quantile(cb[:,i]-cb[:,j],[.025,.975])
                gl,gh=np.quantile(gb[:,i]-gb[:,j],[.025,.975]) if gb is not None else (np.nan,np.nan)
                allres.append((split,m,ref,n,diff.mean(),100*(-diff.mean())/vals[j].mean(),lo,hi,gl,gh,int((diff< -1e-8).sum()),int((abs(diff)<=1e-8).sum())))
    write_table(pd.DataFrame(allres,columns=['split','model','reference','cells','delta_s','mae_reduction_percent','cell_ci_low','cell_ci_high','source_ci_low','source_ci_high','wins','ties']),RESULT/'paired_comparisons.csv.gz')
def service(d):
    rows=[]
    for (split,cell),g in d.groupby(['split','cell']):
        y=g.target_s.to_numpy();e=g.event.to_numpy()
        fails=e&(y<900);completes=y>=900;unknown=~(fails|completes)
        for m in ALL:
            if g[m].isna().any():continue
            accept=g[m].to_numpy()>=900
            ref='es__shrink' if m in SIMPLE or '__' in m else 'es'
            diff=accept.astype(int)-(g[ref].to_numpy()>=900).astype(int)
            row=dict(split=split,cell=cell,model=m,reference=ref,n=len(g),unknown=int(unknown.sum()),accept=accept.mean())
            for name,known in [('fail',fails),('complete',completes)]:
                row[name+'_low']=(accept&known).mean();row[name+'_high']=(accept&(known|unknown)).mean()
                row['paired_'+name+'_low']=(diff*known+np.minimum(diff,0)*unknown).mean()
                row['paired_'+name+'_high']=(diff*known+np.maximum(diff,0)*unknown).mean()
            rows.append(row)
    frame=pd.DataFrame(rows);write_table(frame,RESULT/'service_cells.csv.gz')
    metrics=[col for col in frame if col not in ['split','cell','model','reference','n','unknown']]
    s=frame.groupby(['split','model','reference']).agg(cells=('cell','nunique'),landmarks=('n','sum'),ambiguous=('unknown','sum'),**{n:(n,'mean') for n in metrics}).reset_index()
    write_table(s,RESULT/'service_900.csv')
def main():
    d=replay(joined());keys=KEY+['split','protocol','ambient','i300','event','target_s','n_prior','n_window']
    write_table(d[keys+ALL],RESULT/'all_predictions.csv.gz')
    cells=losses(d);paired(cells);service(d)
    result=cells[(cells.split=='aging30')&(cells.scope=='all')].groupby('model').mae.mean()
    historical={'es':270.007875692,'es__shrink':184.068849915,'es__full':150.41828,'last':139.6681,'median5':181.6245,'matched_last':153.00579,'coulomb':282.1148,'rf_default':491.05591,'old_route':341.94,'es_route':267.27}
    checked={m:dict(archived=v,replay=result[m],abs_error=float(abs(v-result[m]))) for m,v in historical.items()}
    put_json(checked,RESULT/'reference_replay.json')
    assert all(x['abs_error']<.011 for x in checked.values()),checked
    counts=d.groupby('split').event.agg(['size','sum']).to_dict('index')
    assert len(d)==27714 and int(d.event.sum())==27677 and d.cell.nunique()==42
    print('Verified reference comparators and',counts,flush=True)
if __name__=='__main__':main()
