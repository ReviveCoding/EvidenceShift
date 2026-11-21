"""Verify outcome denominators, matched arms, constraints and file links before release."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
R=P/'results'
def main():
    checks={}
    def check(key,value):
        if not value:raise AssertionError(key)
        checks[key]=True
    def read(p):return pd.read_csv(R/p)
    chk=json.loads((R/'legacy_numeric/original_replay.json').read_text())
    check('archived_165000_reproduced',chk['all_rows']==165000 and chk['all_actions_and_outcomes_match'])
    raw=read('policy/episode_choices_outcomes.csv.gz');a=read('policy/arms.csv').set_index('arm')
    check('primary_24000_unique_roots',len(raw)==24000 and raw.root.is_unique and np.array_equal(raw.Exact31,raw.VoI31))
    for k in ['VoI31','Exact31','legacy',json.loads((R/'policy/lock.json').read_text())['selected']]:
        idx=raw[k].to_numpy();row=np.arange(len(raw));outcome=lambda s:raw[[f'{s}_{i}' for i in range(4)]].to_numpy()[row,idx]
        check('all_primary_counts_'+k,a.loc[k,'fail_n']==sum(outcome('fail')) and a.loc[k,'complete_n']==sum(outcome('complete')) and abs(a.loc[k,'raw_cost']-outcome('cost').mean())<1e-9)
    grid=read('policy/selection_grid.csv');check('36_tuned_plus_legacy',len(grid)==37)
    d=read('battery/new_predictions.csv.gz');check('eight_external_cells',set(d.cell)=={f'RW{i}' for i in range(13,21)} and len(d)==13668 and d.event.sum()==13434 and d.id.nunique()==5963)
    grouped=read('battery/cell_metrics.csv').query('protocol=="all"');v=grouped.pivot(index='cell',columns='arm',values='mae')
    check('eight_paired_wins',(v.protocol_routed<v.clock_only).all())
    z=read('battery/stop_policy_bounds.csv');check('censoring_order',(z.upper+1e-10>=z.lower).all())
    win=read('systems/cache_trace.csv.gz');check('cache_same_actions',len(win)==864*7 and not win[win.arm!='always_reuse_unsafe'].disagree.any())
    m=read('market/pairs.csv.gz');check('32_independent_ledgers',m.stream.nunique()==32 and m.query('arm=="capped"').budget_balance.min()>-1e-7)
    ties=json.loads((R/'verification/endpoint_ties.json').read_text());check('endpoint_tie_sensitivity',ties['paired_action_outcomes']==96000 and ties['both_EOD_and_complete_observed']==0 and ties['example_both']==1)
    check('all_simulation_grids',len(read('sequential/enumerated.csv'))==540 and len(read('sensitivity/price_delay.csv'))==60)
    check('dispatch_12_solver_checks',len(read('dispatch/dispatch_MILP_checks.csv'))==12)
    check('language_training_rollouts',len(read('agent/qwen/rollouts.csv.gz'))==3072 and len(read('agent/qwen/agent_episodes.csv.gz'))==132000)
    check('direct_time_units',len(read('verification/direct_routing_times.csv.gz'))==320*5 and len(read('policy/final_timing.csv'))==384*8)
    check('queue_streams',len(read('systems/queue_streams.csv.gz'))==64*3*4 and len(read('operations/clock_replay.csv.gz'))==3200*2*3*2)
    check('supplemental_grids',len(read('operations/asset_expiry.csv.gz'))==12*6*480 and len(read('operations/two_period_slots.csv.gz'))==9*3*3000 and len(read('operations/fractional_roots.csv.gz'))==2*4*10000)
    check('independent_sampling',len(read('robustness/sampling_repeats.csv.gz'))==600*3*2)
    import sys
    if '--core-only' not in sys.argv:
        docs=read('documents/scoring.csv');qs=[json.loads(x) for x in (R/'documents/prompts_responses.jsonl').read_text().splitlines()]
        check('actual_new_document_output',len(qs)==36 and len({q['module'] for q in qs})==9 and all(isinstance(q['response'],str) and q['response'] for q in qs) and len(docs)==252)
        rounds=json.loads((R/'documents/decoding_trace.json').read_text())
        transcript=sum(len(q['generated_token_ids']) for q in qs)
        complete=[r['complete'] for r in rounds['rounds']]
        check('all_36_decode_traces_reconcile',complete==sorted(complete) and complete[-1]==36 and rounds['tokens_no_eos']==transcript==sum(r['verified_tokens'] for r in rounds['rounds']))
        check('document_factorial_and_token_cap',len({(q['module'],q['mode']) for q in qs})==36 and all(0<len(q['generated_token_ids'])<=64 for q in qs) and (docs.groupby(['module','mode']).arm.nunique()==7).all())
        by_case=docs.query('arm=="Qwen_raw"').set_index(['module','mode'])
        for q in qs:
            try:parsed=json.loads(q['response'])
            except ValueError:parsed=None
            assert (parsed==q['gold'])==by_case.loc[(q['module'],q['mode']),'exact']
        check('raw_Qwen_accuracy_reconstructed',len(by_case)==36)
        orig=[json.loads(l)['group'].split('/')[-1][:-3] for l in (P.parent/'base/es3_run/results/documents/qwen_json_records.jsonl').read_text().splitlines()]
        check('document_holdout_groups_disjoint',not(set(orig)&{q['module'] for q in qs}))
    pairs=read('policy/paired.csv');check('primary_pass_claim',bool(pairs.query('arm=="Exact31" and baseline=="VoI31"').pass_all.iloc[0]))
    if '--core-only' in sys.argv:
        print('finished core checks',len(checks));return
    out=R/'validation';out.mkdir(exist_ok=True);(out/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('independent checks',len(checks))
if __name__=='__main__':main()
