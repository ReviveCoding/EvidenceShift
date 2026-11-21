"""Verify release-independent identities, raw outcome totals and the paired summaries."""
import hashlib, json, zipfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT=Path(__file__).resolve().parent
def table(name):return pd.read_csv(ROOT/'results'/name)
def obj(name):return json.loads((ROOT/'results'/name).read_text())
def verify():
    checks=[]
    for f in (ROOT/'config').glob('*.sha256'):
        sig,name=f.read_text().split()
        file=ROOT/'config'/Path(name).name
        assert hashlib.sha256(file.read_bytes()).hexdigest()==sig
        checks.append('protocol '+file.name)
    splits=json.loads((ROOT/'config/protocol.json').read_text())['battery']
    denom=obj('battery/denominators.json');sets=[set(splits[i]) for i in ('fit_core','fit_extra','routing_dev','interval_dev','service_select')]+[set(denom['fresh_cells'])]
    assert all(not (l&r) for i,l in enumerate(sets) for r in sets[i+1:])
    cells=table('battery/point_cell.csv').query("split=='fresh' and group=='all'");d=table('battery/predictions.csv.gz')
    assert not d.duplicated(['cell','id','landmark']).any()
    estimates=[c for c in d if '__' in c and '__L_' not in c and '__U_' not in c];bands=[c for c in d if '__L_' in c]
    assert len(estimates)==42 and len(bands)==31
    assert all((d[lo]<=d[lo.replace('__L_','__U_')]+1e-9).all() for lo in bands)
    tgt=d[d.fresh & d.event]
    assert len(tgt)==denom['observed'] and tgt.cell.nunique()==30
    for model in estimates:
        mae=(tgt[model]-tgt.target_s).abs().groupby(tgt.cell).mean()
        a=cells[cells.model==model].set_index('cell').mae
        assert np.max(np.abs(mae-a))<1e-6
    assert obj('battery/quality_checks.json')['no_landmark_observed']==474
    assert np.max(table('battery/restored_model_check.csv').max_abs)<.001
    checks+=['cell disjointness and forecast counts','42 point estimates on all 30 real cells','31 ordered intervals','raw sensor inference equals frozen model']
    for name,want in [('selector/roots.csv.gz',29000*6),('selector/repeat_roots.csv.gz',24000*2),('selector/repeat_timing.csv.gz',1000*2)]:
        assert len(table(name))==want
    b=table('selector/roots.csv.gz').query("phase=='test'").pivot(index='root',columns='arm',values='action')
    assert len(b)==24000 and (b.Exact31==b.certified).all() and not ((b.Exact31==3)&(b.tree_measure_protected!=3)).any()
    rep=obj('selector/replication.json');assert rep['measurement_skips']==0
    checks+=['paired action records on two independent panels','exact shortcut and protected measurement claims']
    c=table('cache/requests.csv.gz')
    assert len(c)==220*12*5 and c[c.arm.isin(['complete_key','two_level'])].score_error.max()<1e-12
    assert len(table('cache/mix_sensitivity.csv'))==6
    t=table('dispatch/assets.csv.gz')
    assert len(t)==(600+240)*3*14 and not t.duplicated(['phase','horizon','asset','arm']).any()
    assert len(table('dispatch_stress/assets.csv.gz'))==360*9*4
    checks+=['cache action and score equivalence','dispatch asset and scenario counts']
    raw=[json.loads(s) for s in (ROOT/'results/documents/responses.jsonl').read_text().splitlines()]
    ds=table('documents/scoring.csv'); assert len(ds)==48*7 and len(raw)==48 and sum(len(a['tokens']) for a in raw)==obj('documents/decoder.json')['tokens']
    assert ds.query("arm=='parser'").exact.all() and len(table('documents/unit_stress.csv'))==32*3
    for r in raw:
        if r['gold']['source'] is not None:
            ref=next(x for x in r['chunks'] if x['label']==r['gold']['source'])
            assert ref['field']==r['field'] and ref['name']==r['module'] and ref['date']<=r['date']
    checks+=['canonical document sources and raw generations']
    ad=table('adaptation/landmarks.csv.gz');aa=ad.query("arm=='frozen'")
    assert len(aa)==denom['landmarks'] and aa.cell.nunique()==30
    assert not ad[ad.donor].arm.str.startswith('sibling').any()
    group3=set(obj('tails/source.json')['cells']);assert not any(group3&s for s in sets)
    t3=table('tails/group3_predictions.csv.gz');assert set(t3.cell)==group3
    tail=table('tails/bands.csv.gz');assert (tail.hi>=tail.lo).all()
    assert len(tail)==4*(len(t3)+len(table('tails/hot_predictions.csv.gz'))+len(ad.query("arm=='sibling_only'")))
    o=table('onset/decisions.csv.gz').query("scope=='new30_source' and arm=='trained'")
    assert len(o)==denom['inventoried_histories'] and o.early.sum()==denom['histories_no_landmark']
    checks+=['own-history/sibling denominators','four transfer cells and non-crossing intervals','all eligible starts recovered']
    return checks
if __name__=='__main__':
    result=verify()
    print(json.dumps({'passed':True,'checks':result},ensure_ascii=False,indent=2))
