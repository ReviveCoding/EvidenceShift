"""Evaluate previously fixed estimators on the four group-3 research replay cells."""
import sys, zipfile
from common_io import ROOT, RAW, persist, save, digest

GROUP = ['RW1', 'RW2', 'RW7', 'RW8']

def extract(cell):
    import battery_data as bd
    bd.OUT = ROOT / 'work/group3'
    bd.OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(RAW / 'randomwalk_set3.zip') as data:
        member = next(s for s in data.namelist() if s.endswith('/'+cell+'.mat') and '/Matlab/' in s)
        steps = bd.read_mat(data, member)['data']['step']
        rows = bd.parse_cell(cell, 'room', bd.episodes(steps, 3))
        bd.pd.DataFrame(rows).to_pickle(bd.OUT / (cell+'_inventory.pkl'))

def forecast(cells,folder,output):
    import joblib, pandas as pd
    from battery_model import B, CAL, FITS, make_predictor, intervals, META
    records = [pd.read_pickle(B / (c+'.pkl')) for c in CAL]
    records += [pd.read_pickle(ROOT / 'work' / folder / (c+'.pkl')) for c in cells]
    x = pd.concat(records, ignore_index=True).sort_values(['cell','id','landmark']).reset_index(drop=True)
    x['source_part'] = 'transfer'
    q = make_predictor(joblib.load(FITS / 'aug_last.joblib'))(x)
    joined = pd.concat([x,q], axis=1)
    lo, hi = intervals(joined)['load_censor']
    out = x[META].assign(point=q.gate, lo=lo, hi=hi)
    persist(out[out.cell.isin(cells)], 'tails/'+output)
    save({'archive_sha256':digest(RAW/'randomwalk_set3.zip'),'cells':GROUP}, 'results/tails/source.json')

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='hot':forecast(['RW'+str(i) for i in range(21,29)],'hot','hot_predictions.csv.gz')
    elif len(sys.argv)>1: extract(sys.argv[1])
    else:
        import subprocess
        for cell in GROUP:
            if not (ROOT/'work/group3'/(cell+'_inventory.pkl')).is_file():
                subprocess.run([sys.executable,__file__,cell],check=True)
        forecast(GROUP,'group3','group3_predictions.csv.gz')
