"""Independent inference from serialized estimators, row denominators, and a future-label perturbation check."""
import importlib.metadata as metadata
import platform,sys,joblib,torch
from xgboost import Booster,DMatrix
from shared import *
from compare import joined,replay,BASE,SIMPLE
from matched_features import physics,infer
from lstm_baseline import DirectLSTM,forecast
def original_forward(d,weights):
    x,_=matrices(d);physical=physics(d,x,weights)
    states=sequence(d,x[:,1:])
    track=infer(states,weights['lstm'])
    heads=weights['trees'];xp=np.column_stack([x,physical])
    direct=heads['direct'].predict(xp).clip(0,20000)
    residual=(physical[:,0]+heads['residual'].predict(xp)).clip(0,20000)
    progress=heads['progress'].predict(np.column_stack([x,track])).clip(0,20000)
    variable=d.variable.to_numpy().astype(bool)
    regime=2*variable+(d.i300>=2.5).to_numpy()
    mix=np.array([weights['routing'][int(r)] for r in regime])
    return (1-mix)*np.where(variable,progress,residual)+mix*direct
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for name in ['study','matched_extension']:
        assert digest(ROOT/f'config/{name}.json')==(ROOT/f'config/{name}.sha256').read_text().split()[0]
    d=panel();assert d.cell.nunique()==50 and d.groupby('cell').split.nunique().max()==1
    byte=json.loads((INPUT/'provenance.json').read_text())
    assert digest(INPUT/'landmarks.csv.gz')==byte['landmarks_sha256']
    assert digest(INPUT/'locked_references.csv.gz')==byte['references_sha256']
    assert (d.groupby(['cell','id']).landmark.diff().dropna()>0).all()
    assert (d.t<=d.landmark+1e-10).all()
    assert d[KEY].equals(read_table(INPUT/'locked_references.csv.gz')[KEY])
    cap=d[d.split=='aging30'];assert [len(cap),cap.event.sum(),cap.id.nunique()]==[4941,4907,1653]
    probe=np.linspace(0,len(d)-1,461,dtype=int)
    x,_=matrices(d);measure={}
    xgb=Booster(model_file=str(RESULT/'xgb_selected.ubj'),params={'nthread':1})
    rf=joblib.load(RESULT/'rf_selected.joblib')
    for k,v in [('xgb',xgb.predict(DMatrix(x[probe]))),('rf',rf.predict(x[probe]))]:
        archived=read_table(RESULT/(k+'_predictions.csv.gz'))
        measure[k]=float(np.max(np.abs(np.clip(v,0,20000)-archived[k].to_numpy()[probe])))
        assert measure[k]<1e-6
    pack=json.loads((RESULT/'lstm_lock.json').read_text());seq=sequence(d,x)[probe]
    seq=torch.from_numpy((seq-np.array(pack['x_mean'],dtype='float32'))/np.array(pack['x_scale'],dtype='float32'))
    preds=[];ref=read_table(RESULT/'lstm_predictions.csv.gz')
    for seed in pack['seeds']:
        m=DirectLSTM(pack['width'],len(FEATS))
        m.load_state_dict(torch.load(RESULT/f'lstm_weights/seed{seed}.pt',weights_only=True))
        y=forecast(m,seq,pack['kind'],pack['target_center'],pack['target_scale'])
        measure[f'lstm_seed{seed}']=float(np.max(abs(y-ref[f'lstm_seed{seed}'].to_numpy()[probe])));preds.append(y)
        assert measure[f'lstm_seed{seed}']<.02
    measure['lstm_mean']=float(np.max(abs(np.mean(preds,axis=0)-ref.lstm.to_numpy()[probe])));assert measure['lstm_mean']<.02
    data=d.copy().set_index(KEY)
    exact=read_table(INPUT/'original_fit_dev_covariates.csv.gz').set_index(KEY)
    data.loc[exact.index,exact.columns]=exact.to_numpy();data=data.reset_index()
    gate=original_forward(data,joblib.load(INPUT/'es_aug_last.joblib'))
    gap=np.abs(gate-read_table(INPUT/'locked_references.csv.gz').es.to_numpy())
    origin=pd.DataFrame({'split':data.split,'error':gap}).groupby('split').error.agg(['size','mean','max']).reset_index()
    write_table(origin,RESULT/'original_precision_weight_replay.csv')
    test_scope=['aging30','hot_rw8','room_rw4']
    assert origin['max'].max()<1e-4
    joint=joined();step=0;measured=0
    for split,g in joint.groupby('split'):
        cell=g.cell.iloc[0];r=g[g.cell==cell].reset_index(drop=True)
        episodes=r.id.unique()[:14];s=r[r.id.isin(episodes)].copy();p=replay(s)
        cols=SIMPLE+[model+'__'+mode for model in BASE for mode in ['shrink','full']]
        for episode in [episodes[0],episodes[len(episodes)//2],episodes[-1]]:
            altered=s.copy();mask=altered.id>=episode
            altered.loc[mask,'target_s']+=3141.59
            altered.loc[mask,'event']=~altered.loc[mask,'event']
            q=replay(altered);ix=s.id<=episode
            assert np.array_equal(p.loc[ix,cols],q.loc[ix,cols]);step+=1
            measured+=int(ix.sum())
    predictions=pd.read_csv(RESULT/'all_predictions.csv.gz')
    assert predictions[KEY].equals(joint[KEY]) and not predictions.duplicated(KEY).any()
    assert predictions[BASE].notna().all().all()
    errors=read_table(RESULT/'electrochem_integration_checks.csv')
    assert errors.reference_abs.max()<1e-5 and (errors.status==errors.official_status).all()
    summary={'python':sys.version.split()[0],'machine':platform.machine(),'platform':platform.system(),'versions':{p:metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','torch','progpy','xgboost-cpu','joblib']},'fit_cells':6,'selection_cells':2,'evaluation_cells':42,'evaluation_landmarks':len(predictions),'evaluation_observed':int(predictions.event.sum()),'evaluation_histories':int(predictions.id.nunique()),'model_reload_max_abs_s':measure,'reload_sample':len(probe),'current_and_future_label_perturbations':step,'prefix_rows_checked_across_probes':measured,'progpy_reference_tests':len(errors),'max_progpy_reference_abs_s':errors.reference_abs.max(),'max_dt2_abs_s':errors.step_abs.max(),'max_frozen_reference_error_on_scored_panels_s':origin[origin.split.isin(test_scope)]['max'].max()}
    put_json(summary,RESULT/'verification.json');print(json.dumps(summary,default=float),flush=True)
if __name__=='__main__':main()
