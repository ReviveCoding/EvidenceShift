"""Read the released EvidenceShift v1 data; no policy is fitted or retuned on FINAL."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binom, binomtest, norm


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
                               default=lambda v: v.item())+'\n', encoding='utf-8')


def verify_release(root):
    with (root/'SHA256SUMS').open() as stream:
        for line in stream:
            checksum, name = line.strip().split('  ', 1)
            with (root/name).open('rb') as source:
                if hashlib.file_digest(source, 'sha256').hexdigest()!=checksum:
                    raise ValueError('Changed source file: '+name)


def numeric_diagnostics(root, out):
    source = root/'results'
    cfg = json.loads((root/'config/protocol.json').read_text())
    components, cross, groups, contingency, plans, shortfalls, panels = [], [], [], [], [], [], {}
    for stage in ['cal_b', 'final']:
        rows = pd.read_csv(source/(stage+'_episodes.csv.gz'))
        arms = {n:rows[rows.policy==n].set_index('episode').sort_index() for n in ['learned','VoI']}
        left, right = arms['learned'], arms['VoI']
        assert left.index.equals(right.index) and not left.index.has_duplicates
        delta = left.cost-right.cost
        component_rows = {}
        for name,g in arms.items():
            component_rows[name] = pd.DataFrame(dict(
                acquisition=np.array(cfg['cost_action'])[g.action.to_numpy()],
                document=cfg['cost_document']*g.doc_read,
                policy_compute=np.full(len(g),cfg['voi_extra_compute_cost'] if name=='VoI' else 0.),
                unserved=cfg['unserved']*g.unserved, incident=cfg['incident']*g.fail,
                energy=g.energy),index=g.index)
            assert np.allclose(component_rows[name].sum(axis=1),g.cost,atol=1e-6)
        means = {n:v.mean() for n,v in component_rows.items()}
        for k in means['learned'].index:
            components.append(dict(split=stage,component=k,learned=means['learned'][k],
                                   voi=means['VoI'][k],delta=means['learned'][k]-means['VoI'][k]))
        for outcome in ['fail','complete']:
            a,b = left[outcome],right[outcome]
            left_only=int((a&~b).sum()); right_only=int((~a&b).sum())
            contingency.append(dict(split=stage,outcome=outcome,n=len(a),neither=int((~a&~b).sum()),
              both=int((a&b).sum()),left_only=left_only,right_only=right_only,
              mcnemar_two_sided=binomtest(left_only,left_only+right_only,.5).pvalue if left_only+right_only else 1.))
        desc=pd.DataFrame(dict(condition=left.condition,action_learned=left.action,action_voi=right.action,
                         delta=delta,complete_delta=left.complete.astype(int)-right.complete.astype(int),
                         incident_delta=left.fail.astype(int)-right.fail.astype(int)),index=left.index)
        for (a,b),t in desc.groupby(['action_learned','action_voi']):
            cross.append(dict(split=stage,action_learned=cfg['actions'][a],action_voi=cfg['actions'][b],
                              n=len(t),mean_delta=t.delta.mean(),net_cost=t.delta.sum(),
                              net_completed=t.complete_delta.sum(),net_incidents=t.incident_delta.sum()))
        for k,t in desc.groupby('condition'):
            groups.append(dict(split=stage,condition=int(k),n=len(t),net_cost=t.delta.sum(),
                               mean_cost_difference=t.delta.mean(),net_completed=t.complete_delta.sum(),
                               net_incidents=t.incident_delta.sum()))
        agreements = left.action==right.action
        for flags,t in desc.groupby([agreements.rename('information_agrees'),(left.plan==right.plan).rename('plan_agrees')]):
            plans.append(dict(split=stage,information_agrees=flags[0],plan_agrees=flags[1],n=len(t),
                              net_cost=t.delta.sum(),net_completed=t.complete_delta.sum(),
                              net_incidents=t.incident_delta.sum()))
        for key,mask in [('voi_only_completion',~left.complete & right.complete),
                         ('learned_only_completion',left.complete & ~right.complete),
                         ('voi_only_completion_learned_reuse_vs_fast',~left.complete & right.complete &
                          (left.action==0) & (right.action==1))]:
            losing=right if key=='learned_only_completion' else left
            partial=losing.loc[mask]
            shortfalls.append(dict(split=stage,subset=key,n=len(partial),holds=int((partial.plan==2).sum()),
                                   fails=int(partial.fail.sum()),within_5pct=int((partial.unserved<=.05).sum()),
                                   within_10pct=int((partial.unserved<=.1).sum()),
                                   median_unserved=partial.unserved.median()))
        panels[stage]=dict(n=len(left),cost_difference=delta.mean(),cost_delta_sd=delta.std(),
                           exact_action_agreements=int(agreements.sum()),
                           agreement_cost_delta=delta[agreements].mean(),
                           disagreement_cost_delta=delta[~agreements].mean(),
                           exact_plan_agreements=int((left.plan==right.plan).sum()))
    pd.DataFrame(components).to_csv(out/'numeric_cost_components.csv',index=False)
    pd.DataFrame(cross).to_csv(out/'paired_actions.csv',index=False)
    pd.DataFrame(groups).to_csv(out/'paired_conditions.csv',index=False)
    pd.DataFrame(contingency).to_csv(out/'paired_binary_endpoints.csv',index=False)
    pd.DataFrame(plans).to_csv(out/'acquisition_vs_final_decision.csv',index=False)
    pd.DataFrame(shortfalls).to_csv(out/'completion_shortfalls.csv',index=False)
    save_json(out/'numerical_summary.json',panels)
    return panels,contingency


def sizing(out,panels,contingency):
    """Planning approximation conditional on CAL_B. Individual success powers target a joint 80%."""
    zsum=norm.ppf(.95)+norm.ppf(.95)
    values=[dict(outcome='cost',sd=panels['cal_b']['cost_delta_sd'],distance=.20)]
    n=panels['cal_b']['n']
    for kind,distance in [('fail',.005),('complete',.01)]:
        p=next(r for r in contingency if r['split']=='cal_b' and r['outcome']==kind)
        signed=(p['left_only']-p['right_only'])/n
        var=((p['left_only']+p['right_only'])/n-signed**2)*n/(n-1)
        values.append(dict(outcome=kind,sd=math.sqrt(var),distance=distance))
    for v in values:
        v['n_approx']=math.ceil((zsum*v['sd']/v['distance'])**2)
    def upper(k,n):
        return 1. if k==n else beta.ppf(.95,k+1,n-k)
    # Fixed sizes in steps of 250; guarantee target marginal power for the assumed true rate.
    for size in range(250,50001,250):
        bound=int(binom.ppf(.05,size,.02))
        while bound>=0 and upper(bound,size)>.02:
            bound-=1
        power=binom.cdf(bound,size,.01)
        if power>=.95:
            values.append(dict(outcome='absolute_failure',null_upper=.02,design_rate=.01,
                              n_grid=size,largest_allowed_count=bound,exact_power=power))
            break
    max_n=max(v.get('n_approx',v.get('n_grid',0)) for v in values)
    stress_sd=panels['final']['cost_delta_sd']
    stress_n=math.ceil((zsum*stress_sd/.20)**2)
    save_json(out/'design_sample_size.json',dict(source='v1 CAL_B for initial estimates; historical v1 FINAL for variance sensitivity',
             one_sided_alpha=.05,
             target_marginal_power=.95,assumed_cost_delta=-.20,assumed_rate_differences=0,
             rows=values,rounded_n=max(2000,250*math.ceil(max_n/250)),
             historical_variance_stress=dict(cost_difference_sd=stress_sd,cost_n_approx=stress_n,
                                              rounded_n=250*math.ceil(stress_n/250)),
             interpretation='Normal approximation for paired differences; verify assumptions on v2 calibration data, simulate joint power and lock N before generating any v2 FINAL outcomes.'))


def real_diagnostics(root,out):
    rows=pd.read_csv(root/'results/real_predictions.csv.gz')
    methods=['voltage_slope','coulomb_prior','quantile_GBDT','ProgPy_circuit']
    dev=rows[(rows.split=='DEV')&rows.event].copy();test=rows[(rows.split=='TEST')&rows.event].copy()
    def scores(df):
        return (df[methods].sub(df.target_s,axis=0)).abs().mean()
    best=scores(dev).idxmin()
    by_protocol={k:scores(g).idxmin() for k,g in dev.groupby('protocol')}
    test['by_protocol']=[r[m] for (_,r),m in zip(test.iterrows(),test.protocol.map(by_protocol))]
    test['single']=test[best]
    output=[]
    for group,g in [('all',test),*test.groupby('protocol')]:
        output.append(dict(protocol=group,n=len(g),cells=g.cell.nunique(),cycles=g.id.nunique(),single=best,
                           method=by_protocol.get(group,'by_protocol'),single_mae=(g.single-g.target_s).abs().mean(),
                           protocol_mae=(g.by_protocol-g.target_s).abs().mean(),
                           pi_lower_misses=(g.target_s<g.q05).sum(),pi_upper_misses=(g.target_s>g.q95).sum(),
                           inside=((g.q05<=g.target_s)&(g.target_s<=g.q95)).sum()))
    for group,g in dev.groupby('protocol'):
        output.append(dict(protocol='DEV_'+group,n=len(g),cells=g.cell.nunique(),cycles=g.id.nunique(),
                           single=best,method=by_protocol[group],single_mae=scores(g)[best],protocol_mae=scores(g).min()))
    pd.DataFrame(output).to_csv(out/'forecast_routing_and_interval_misses.csv',index=False)


def web_and_agent(root,out):
    res=root/'results'
    agent=pd.read_csv(res/'posttraining/final_agent_episodes.csv.gz')
    r1=agent[(agent.policy=='R1') & (agent.seed==17)].set_index('episode')
    nod=agent[(agent.policy=='R1_no_doc') & (agent.seed==17)].set_index('episode').reindex(r1.index)
    vals=[]
    for k in [False,True]:
        l,b=r1[r1.doc_required==k],nod[nod.doc_required==k]
        vals.append(dict(required=k,n=len(l),read=int(l.doc_read.sum()),with_fails=int(l.fail.sum()),
                         without_fails=int(b.fail.sum()),with_complete=int(l.complete.sum()),
                         without_complete=int(b.complete.sum()),paired_delta_cost=(l.cost-b.cost).mean()))
    scores=pd.read_csv(res/'documents/fact_scores.csv.gz')
    test=scores[scores.split=='TEST']
    piv=test.pivot(index=['doc','fact'],columns='provider',values='hit')
    miss=piv.min(axis=1)!=piv.max(axis=1)
    x=pd.read_csv(res/'agent_terminal_replay.csv.gz')
    funds=x[x.agent!=x.rule].groupby(['agent','rule']).agg(n=('episode','size'),
        agent_eod=('agent_eod','sum'),rule_eod=('replayed_eod','sum'),agent_done=('agent_complete','sum'),
        rule_done=('replayed_complete','sum')).reset_index()
    funds.to_csv(out/'terminal_plan_transitions.csv',index=False)
    save_json(out/'document_evidence.json',dict(doc_branches=vals,heldout_facts=len(piv),
          facts_with_disagreement=int(miss.sum()),docs_with_disagreement=len(piv[miss].index.get_level_values('doc').unique()),
          best_single_correct=int(piv.sum().max()),hindsight_best_possible=int(piv.max(axis=1).sum()),
          all_providers_correct=int(piv.min(axis=1).sum())))


def deadline_case(root,out):
    raw=(root/'operator_replay.html').read_text(encoding='utf-8')
    rows=json.loads(re.search(r'<script type="application/json" id="episodes">(.*?)</script>',raw,re.S).group(1))
    example=next(row for row in rows if row[-1][0][0]!=row[-1][1][0] and
                 row[-1][0][1]==row[-1][1][1] and row[-1][0][3] and not row[-1][1][3])
    episode,condition,work,deadline,age,cached,outcomes=example
    save_json(out/'first_same_plan_deadline_loss.json',dict(episode=episode,condition=condition,
         work=work,deadline_min=deadline,cached_forecast_age_min=age,cached_standard_eod_min=cached,
         selection='first archived root in episode order with same plan, different information action, VoI-only completion',
         fields=['action','plan','read','complete','fail','work_done','cost'],voi=outcomes[0],learned=outcomes[1]))


if __name__=='__main__':
    parse=argparse.ArgumentParser();parse.add_argument('release',type=Path);parse.add_argument('outputs',type=Path)
    args=parse.parse_args();root=args.release.resolve();out=args.outputs.resolve();out.mkdir(parents=True,exist_ok=True)
    verify_release(root)
    panels,contingency=numeric_diagnostics(root,out)
    real_diagnostics(root,out);web_and_agent(root,out);sizing(out,panels,contingency);deadline_case(root,out)
