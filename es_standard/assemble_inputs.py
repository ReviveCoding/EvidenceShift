"""Use expanded EvidenceShift experiment data. The finished input snapshot ships with this study."""
import sys,json,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from shared import *
def main():
    parent=ROOT.parent/'es_improve'
    base=parent/'results'
    original=parent/'delivery/EvidenceShift_Improvement_Reproduction.zip'
    existing=pd.read_csv(base/'battery/prepared_landmarks.csv.gz')
    basepred=pd.read_csv(base/'battery/predictions.csv.gz',usecols=KEY+['aug_last__gate','aug_last__route','historic__route','event','target_s'])
    existing=existing[existing.fresh|existing.cell.isin(CFG['fit']+CFG['select'])].copy()
    existing['split']=np.select([existing.cell.isin(CFG['fit']),existing.cell.isin(CFG['select'])],['train','dev'],default='aging30')
    initial=existing.merge(basepred,on=KEY,validate='one_to_one',suffixes=('','_reference'))
    assert np.array_equal(initial.event,initial.event_reference)
    assert np.max(abs(initial.target_s-initial.target_s_reference))<1e-6
    rows=[initial.drop(columns=['aug_last__gate','aug_last__route','historic__route','event_reference','target_s_reference'])]
    refs=[initial[KEY+['aug_last__gate','aug_last__route','historic__route']].rename(columns={'aug_last__gate':'es','aug_last__route':'es_route','historic__route':'old_route'})]
    for split,folder,name in [('room_rw4','group3','group3_predictions.csv.gz'),('hot_rw8','hot','hot_predictions.csv.gz')]:
        items=pd.concat([pd.read_pickle(parent/'work'/folder/(c+'.pkl')) for c in CFG['evaluation'][split]],ignore_index=True)
        keyframe=pd.read_csv(base/'tails'/name)
        combined=items.merge(keyframe[KEY+['point','event','target_s']],on=KEY,suffixes=('','_reference'),validate='one_to_one')
        assert len(combined)==len(items)==len(keyframe) and np.array_equal(combined.event,combined.event_reference)
        assert max(abs(combined.target_s-combined.target_s_reference))<1e-5
        items=combined[items.columns.tolist()].copy();items['split']=split
        rows.append(items);refs.append(combined[KEY+['point']].rename(columns={'point':'es'}))
    d=pd.concat(rows,ignore_index=True).sort_values(KEY);r=pd.concat(refs,ignore_index=True).sort_values(KEY)
    assert not d.duplicated(KEY).any() and not r.duplicated(KEY).any()
    assert r[KEY].reset_index(drop=True).equals(d[KEY].reset_index(drop=True))
    write_table(d.reset_index(drop=True),INPUT/'landmarks.csv.gz');write_table(r.reset_index(drop=True),INPUT/'locked_references.csv.gz')
    # Preserve original floating-point measurements for an independent audit of the older tree thresholds.
    exact=pd.concat([pd.read_pickle(parent/'work/battery'/(c+'.pkl')) for c in CFG['fit']+CFG['select']],ignore_index=True)
    cols=KEY+['t','ah','v','i60','i300','temp','v_slope','previous_cap','cutoff','v0','last_temp','temp_age']
    write_table(exact[cols].sort_values(KEY),INPUT/'original_fit_dev_covariates.csv.gz')
    upstream={}
    with zipfile.ZipFile(original) as z:
        for n in ['battery/prepared_landmarks.csv.gz','battery/predictions.csv.gz','tails/group3_predictions.csv.gz','tails/hot_predictions.csv.gz']:
            path=base/n
            with z.open('es_improve/results/'+n) as raw:
                assert hashlib.file_digest(raw,'sha256').hexdigest()==digest(path)
            upstream[n]=digest(path)
    inv=pd.read_csv(base/'battery/inventory.csv.gz')
    inv=inv[inv.cell.isin(d[d.split=='aging30'].cell.unique())]
    put_json({'archive_sha256':digest(original),'origin':upstream,'landmarks_sha256':digest(INPUT/'landmarks.csv.gz'),'references_sha256':digest(INPUT/'locked_references.csv.gz'),'source_config':CFG['fit'],'aging30_histories_all':len(inv),'aging30_before_first_landmark':int((inv.landmarks==0).sum()),'aging30_early_observed':int(((inv.landmarks==0)&inv.event).sum())},INPUT/'provenance.json')
    cohorts=json.loads((parent/'config/online_adaptation.json').read_text())['source_cohorts']
    put_json(cohorts,INPUT/'aging_cohorts.json')
    sizes=d.groupby('split').agg(cells=('cell','nunique'),histories=('id','nunique'),landmarks=('event','size'),observed=('event','sum')).reset_index()
    write_table(sizes,RESULT/'denominators.csv'); print(sizes.to_string(index=False))
if __name__=='__main__':main()
