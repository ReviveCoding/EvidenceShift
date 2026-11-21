"""Additional descriptive endpoints from exported predictions and actions; no parameter selection."""
import pandas as pd
from common import RESULT


def summarize_actions():
    numeric = pd.read_csv(RESULT / 'final_episodes.csv.gz').assign(seed='numeric')
    agents = pd.read_csv(RESULT / 'posttraining/final_agent_episodes.csv.gz')
    rows = []
    for (seed, name), group in pd.concat([numeric, agents], ignore_index=True).groupby(['seed', 'policy']):
        active = group[group.plan != 2]
        rows.append(dict(seed=seed, policy=name, assigned=len(group), started=len(active),
                         holds=len(group)-len(active), failures=int(group.fail.sum()),
                         failures_per_start=active.fail.mean(), mean_work=group.work_done.mean(),
                         mean_energy_cost=group.energy.mean(), mean_unserved=group.unserved.mean(),
                         mean_calls=group.calls.mean() if seed != 'numeric' else None))
    pd.DataFrame(rows).to_csv(RESULT / 'operations_denominators.csv', index=False)
    pairs = []
    reference_seed = agents[agents.seed == 17]
    comparisons = [('E4', 'S1', 'B0'), ('E4', 'R1', 'S1'), ('E4', 'R1', 'B0'),
                   ('E5', 'S1', 'S0'), ('E6', 'R1', 'R0'), ('E7', 'R1', 'R1_no_doc')]
    for exp, left, right in comparisons:
        for required in [False, True]:
            g = reference_seed[reference_seed.doc_required == required]
            a = g[g.policy == left].set_index('episode').sort_index()
            b = g[g.policy == right].set_index('episode').sort_index()
            assert a.index.equals(b.index)
            pairs.append(dict(experiment=exp, left=left, right=right, doc_required=required, n=len(a),
                              delta_cost=(a.cost-b.cost).mean(), delta_failure=a.fail.mean()-b.fail.mean(),
                              delta_completion=a.complete.mean()-b.complete.mean(),
                              delta_measurement=(a.action==3).mean()-(b.action==3).mean(),
                              before_doc_read=b.doc_read.mean(), after_doc_read=a.doc_read.mean()))
    pd.DataFrame(pairs).to_csv(RESULT / 'posttraining/paired_by_document_need.csv', index=False)
    cases = reference_seed.copy()
    cases['valid_schema'] = cases.trace.str.fullmatch(r'E?[ABCD][FGH]') & cases.calls.eq(cases.trace.str.len())
    cases['missing_required_contract'] = cases.doc_required & ~cases.doc_read
    cases.groupby(['policy','condition']).agg(n=('episode','size'), valid=('valid_schema','sum'),
           required=('doc_required','sum'), missed=('missing_required_contract','sum'),
           calls=('calls','mean'), cost=('cost','mean')).to_csv(RESULT / 'posttraining/tool_and_scope_diagnostics.csv')


def forecast_slices():
    obs = pd.read_csv(RESULT / 'real_predictions.csv.gz')
    train = obs[obs.split == 'TRAIN']
    rows = []
    for feature in ['temp', 'previous_cap']:
        cuts = train[feature].quantile([1/3,2/3]).to_list()
        frame = obs[obs.split == 'TEST'].copy()
        frame['bin'] = pd.cut(frame[feature], [-float('inf'), *cuts, float('inf')], labels=['low','middle','high'])
        for (cell, protocol, band), g in frame.groupby(['cell','protocol','bin'], observed=True):
            rows.append({'cell':cell, 'protocol':protocol, 'feature':feature, 'bin':band,
                         'cut1':cuts[0], 'cut2':cuts[1], 'landmarks':len(g), 'cycles':g.id.nunique(),
                         **{method+'_MAE_s':(g[method]-g.target_s).abs().mean()
                            for method in ['coulomb_prior','quantile_GBDT','ProgPy_circuit']}})
    pd.DataFrame(rows).to_csv(RESULT / 'real_temperature_and_capacity.csv', index=False)


if __name__ == '__main__':
    summarize_actions()
    forecast_slices()
