"""Independent paired sensitivity to observation delay and current during waiting."""
from common_io import ROOT,persist,save,bootstrap
from dispatch_test import collect,make_kernel
import numpy as np,pandas as pd,json
def main():
    cfg=json.loads((ROOT/'config/delay_followup.json').read_text());kernel=make_kernel()
    # First default requests must match the already archived simulator exactly.
    old=pd.read_csv(ROOT/'results/dispatch/assets.csv.gz').query("phase=='test' and horizon==1 and asset<3")
    check=collect('test',1503971,3,kernel,horizons=[1])
    w=old.merge(check,on=['phase','horizon','asset','arm'])
    columns=['cost','eod','complete','reads'];error=max((w[m+'_x']-w[m+'_y']).abs().max() for m in columns)
    assert len(w)==42 and error<1e-8
    rows=[]
    for delay in cfg['paired_grid']['delay_minutes']:
        for idle in cfg['paired_grid']['idle_amps']:
            d=collect('delay',cfg['seed'],cfg['assets'],kernel,horizons=[6],choices=cfg['arms'],read_delay=delay,idle_current=idle)
            rows.append(d.assign(delay=delay,idle_amps=idle))
    out=pd.concat(rows);persist(out,'dispatch_stress/assets.csv.gz')
    means=out.groupby(['delay','idle_amps','arm'])[columns].mean().reset_index();persist(means,'dispatch_stress/summary.csv')
    pairs=[]
    for (delay,idle),g in out.groupby(['delay','idle_amps']):
        for metric in columns:
            mx=g.pivot(index='asset',columns='arm',values=metric)
            for arm in mx:
                delta=mx[arm]-mx.fixed;ci=bootstrap(delta)
                pairs.append(dict(delay=delay,idle_amps=idle,arm=arm,metric=metric,delta=delta.mean(),lo=ci[0],hi=ci[3]))
    persist(pd.DataFrame(pairs),'dispatch_stress/paired.csv');save({'default_replay_rows':len(w),'max_abs_difference':error,'unique_assets':cfg['assets']},'results/dispatch_stress/check.json')
    c=pd.read_csv(ROOT/'results/cache/requests.csv.gz')
    d=c[c.arm=='two_level'].merge(c[c.arm=='full'],on=['session','edit'],suffixes=('_cache','_base'));d['delta']=d.cpu_ms_cache-d.cpu_ms_base;d['eligible']=d.path_cache!='build'
    means=d.groupby(['session','eligible']).delta.mean().unstack();cold=means[False];repeat=means[True];out=[]
    for share in [0,.1,.25,.5,.75,1]:
        est=(1-share)*cold+share*repeat;ci=bootstrap(est)
        out.append(dict(eligible_share=share,cpu_delta_ms=est.mean(),lo=ci[0],hi=ci[3]))
    persist(pd.DataFrame(out),'cache/mix_sensitivity.csv')
    threshold=0 if cold.mean()<=0 else cold.mean()/(cold.mean()-repeat.mean()) if repeat.mean()<0 else None
    save({'observed_eligible':d.eligible.mean(),'conditional_build_delta_ms':cold.mean(),'conditional_hit_rescore_delta_ms':repeat.mean(),'break_even_eligible_share':threshold},'results/cache/break_even.json')
if __name__=='__main__':main()
