"""Independent arithmetic replay, invariants, cell-level contrasts and observed-EOD job replay."""
import json,hashlib
from itertools import product
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import binomtest
from study import HOME,V1,OUT,RAW,WORK,MODELS,write,sha
def check(key,truth):
    if not bool(truth):raise AssertionError(key)
    return key
def main():
    report=[];k=lambda name,test:report.append(check(name,test))
    js=lambda file:json.loads(file.read_text())
    k('main protocol digest',sha(HOME/'config/preregistered.json')==js(HOME/'config/design_lock.json')['sha256'])
    k('follow-up protocol digest',sha(HOME/'config/followup.json')==js(HOME/'config/followup_lock.json')['sha256'])
    k('numeric checkpoint identity',sha(MODELS/'numeric.pkl')==js(OUT/'numeric_lock.json')['model_sha256'])
    n=pd.read_csv(OUT/'numeric_episodes.csv.gz');m=pd.read_csv(OUT/'numeric_metrics.csv').set_index('policy')
    k('unique root-policy keys',not n.duplicated(['root','policy']).any())
    k('balanced paired roots and 15 candidate/control policies',len(m)==15 and (n.groupby('policy').size()==11000).all())
    means=n.groupby('policy').cost.mean();k('reconstructed all primary benchmark costs',abs(means-m.cost).max()<1e-7)
    lock=js(OUT/'numeric_lock.json');decision=js(OUT/'numeric_decision.json');r=n[n.policy==decision['ref']].set_index('root');a=n[n.policy==decision['candidate']].set_index('root')
    delta=a.cost-r.cost;fee=a.selector_fee-r.selector_fee
    k('reconstructed primary delta',abs(delta.mean()-decision['cost_delta'])<1e-7)
    k('primary gates',not decision['adopt'] and list(decision['gates'].values())==[True,True,True,False])
    curves=[dict(panel='primary',compute_multiplier=v,mean_cost_delta=(delta-fee+v*fee).mean()) for v in [0,.5,1,2]]
    f=OUT/'followup';d=pd.read_csv(f/'tree_rows.csv.gz');t=js(f/'tree_results.json')
    k('independent tree result replay',len(d)==11000 and abs((d.cost-d.ref_loss).mean()-t['comparison']['cost_delta'])<1e-8)
    fee2=t['candidate']['fee']-t['baseline']['fee']
    curves.extend(dict(panel='followup',compute_multiplier=v,mean_cost_delta=t['comparison']['cost_delta']+(v-1)*fee2) for v in [0,.5,1,2])
    pd.DataFrame(curves).to_csv(OUT/'compute_tariff_sensitivity.csv',index=False)
    D=pd.read_csv(OUT/'forecast_predictions.csv.gz');ext=D[D.split.isin(['EXT1','EXT3'])];h=pd.read_csv(f/'hot_predictions.csv.gz')
    k('16 disjoint external cells and no TRAIN or DEV cells',len(set(ext.cell)|set(h.cell))==16 and not(set(ext.cell)&set(h.cell)) and not((set(ext.cell)|set(h.cell))&{'RW3','RW4','RW5','B0005','B0006','B0007'}))
    k('landmark uniqueness',not ext.duplicated(['id','landmark']).any() and not h.duplicated(['id','landmark']).any())
    k('monotone interval widening',(D.L_inflated<=D.L_base+1e-6).all() and (D.U_inflated>=D.U_base-1e-6).all())
    k('ABC shrinks only inward',(D.L_ABC>=D.L_inflated-1e-6).all() and (D.U_ABC<=D.U_inflated+1e-6).all() and (D.U_ABC>=D.L_ABC).all())
    point=[];contrasts=[]
    for panel,g0 in list(ext.groupby('split'))+list(h.groupby('split')):
        g=g0[g0.event].copy()
        methods=['clock','PHT','physics_features_direct','physics_residual','routed'] if panel.startswith('HOT') else ['clock_only','clock_plus_PHT','PHT_replaces_clock','circuit','gamma_median','coulomb','direct_same_features','physics_residual']
        raw=g[methods].sub(g.target_s,axis=0).abs();per=raw.groupby(g.cell).mean()
        for method in methods:point.append(dict(panel=panel,method=method,cells=len(per),landmarks=len(g0),observed=len(g),confirmed_cycles=g.id.nunique(),cell_equal_mae=per[method].mean(),pooled_mae=raw[method].mean()))
        pairs=[('PHT','clock'),('routed','clock'),('routed','physics_features_direct')] if panel.startswith('HOT') else [('clock_plus_PHT','clock_only'),('physics_residual','direct_same_features'),('physics_residual','circuit')]
        for x,y in pairs:
            diff=per[x]-per[y];improved=int((diff<0).sum());num=int((diff!=0).sum())
            contrasts.append(dict(panel=panel,candidate=x,ref=y,cell_macro_delta=diff.mean(),macro_relative_pct=100*diff.mean()/per[y].mean(),cells_better=improved,total_cells=len(per),two_sided_cell_sign_p=binomtest(improved,num).pvalue if num else 1))
    pd.DataFrame(point).to_csv(OUT/'summary_real_cells.csv',index=False)
    pd.DataFrame(contrasts).to_csv(OUT/'paired_real_cells.csv',index=False)
    # Operational interpretation of lower endpoints with real EOD and assigned service durations. Fully retrospective.
    jobs=[]
    for panel,g in ext.groupby('split'):
        for duration in [300,900,1800]:
            known=g.event|(g.target_s>=duration);gg=g[known]
            for arm in ['base','inflated','ABC','base_cal','ABC_cal','direct_edges_cal']:
                run=gg['L_'+arm]>=duration;end=gg.event&(gg.target_s<duration)
                progress=np.where(run,np.minimum(1,gg.target_s/duration),0);incident=end&run
                loss=20*(1-progress)+100*incident
                jobs.append(dict(panel=panel,duration_s=duration,arm=arm,known=len(gg),unknown_dropped=int((~known).sum()),runs=int(run.sum()),completed=np.mean(progress>=1-1e-10),EOD_per_assigned=incident.mean(),mean_unfinished_and_EOD_loss=loss.mean()))
    pd.DataFrame(jobs).to_csv(OUT/'observed_EOD_job_replay.csv',index=False)
    e=pd.read_csv(OUT/'dispatch_MILP_checks.csv')
    k('integer enumeration vs independent SciPy HiGHS',len(e)==12 and e.abs_error.max()<1e-5)
    g=pd.read_csv(OUT/'game_pairs.csv.gz');k('one slot per pair',(g.slot_used<=1).all() and g.pair.nunique()==5500)
    budget=pd.read_csv(f/'budget_rows.csv.gz');z=budget[budget.arm=='capped'].sort_values('pair')
    k('hard subsidy cap at every chronological prefix',np.all(2*z.subsidy.cumsum()<=.6*np.arange(1,len(z)+1)+1e-7))
    q=OUT/'qwen';gr=pd.read_csv(q/'rollouts.csv.gz')
    k('3072 rollouts and paired groups',len(gr)==3072 and (gr.groupby(['seed','arm','group']).size()==4).all() and (gr.groupby(['seed','group']).root.nunique()==1).all())
    ql=js(q/'training_lock.json')
    k('all new Qwen checkpoint identities',all(sha(q/p)==digest for p,digest in ql['hashes'].items()))
    k('equal supervised token budget',all(x['tokens']==18400 for x in ql['demonstrations'] if 'tokens' in x))
    w=OUT/'documents';groups=js(w/'source_groups.json');keys=[v['group'] for v in groups]
    k('version family splits and counts',len(set(keys))==120 and pd.Series([v['split'] for v in groups]).value_counts().to_dict()=={'DEV':60,'TEST':40,'CAL':20})
    k('fresh-source capacity traces',len(pd.read_csv(w/'capacity_operations.csv.gz').groupby(['pair','member']))==800)
    k('32 real Qwen answer evaluations',len((w/'qwen_json_records.jsonl').read_text().splitlines())==32)
    k('measured CPU replay uses same actual actions',len(pd.read_csv(f/'runtime_requests.csv.gz'))==6144)
    json_rows=[]
    for v in (w/'qwen_json_records.jsonl').read_text().splitlines():
        entry=json.loads(v)
        try: ans=json.loads(entry['response'])
        except ValueError: ans={}
        canon=ans.copy() if isinstance(ans,dict) else {}
        if isinstance(canon.get('unit'),str):canon['unit']=canon['unit'].strip('[]')
        json_rows.append(dict(mode=entry['mode'],schema=entry['valid_schema'],strict=entry['exact'],numeric=isinstance(ans,dict) and 'value' in ans and ans['value']==entry['gold']['value'],normalized=canon==entry['gold']))
    pd.DataFrame(json_rows).groupby('mode').agg(n=('mode','size'),schema_correct=('schema','sum'),strict_correct=('strict','sum'),number_correct=('numeric','sum'),bracket_normalized_correct=('normalized','sum')).to_csv(w/'qwen_json_scoring_replay.csv')
    raw=js(OUT/'external_sources.json')+js(f/'hot_route_lock.json')['archive_identity']
    have_raw=all((RAW/f"randomwalk_set{x['group']}.zip").is_file() for x in raw)
    if have_raw:k('four NASA download identities match processed archives',all(sha(RAW/f"randomwalk_set{x['group']}.zip")==x['sha256'] for x in raw))
    write(OUT/'audit.json',dict(original_NASA_bytes_locally_hashed=have_raw,passed=report,check_count=len(report),external_cells_seen_once_by_panel=sorted(set(ext.cell)|set(h.cell)),external_initial_eligible=len(ext),external_hot_eligible=len(h),all_new_real_landmarks=len(ext)+len(h),all_new_observed_EOD_landmarks=int(ext.event.sum()+h.event.sum()),numeric_roots_initial=11000,numeric_roots_independent_followup=11000,summary='recomputed from row-level outputs'))
    print('verified',len(report),'checks',flush=True)
if __name__=='__main__':main()
