"""Recompute the principal E1 through E7 estimates from the archived observation rows."""
import csv
import gzip
import hashlib
import json
import statistics
import tarfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / 'results'


def rows(path):
    stream = gzip.open(path, 'rt', encoding='utf-8') if path.suffix == '.gz' else path.open(encoding='utf-8')
    with stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def pair_means(left, right):
    a = {r['episode']: float(r['cost']) for r in left}
    b = {r['episode']: float(r['cost']) for r in right}
    assert len(a) == len(b) == 2000 and a.keys() == b.keys()
    return statistics.mean(a[k]-b[k] for k in a)


def main():
    numeric = rows(RESULT/'final_episodes.csv.gz')
    agents = rows(RESULT/'posttraining/final_agent_episodes.csv.gz')
    policies = {p:[r for r in numeric if r['policy']==p] for p in ('learned','VoI')}
    main_result = read_json(RESULT/'final_decision.json')
    delta = pair_means(policies['learned'],policies['VoI'])
    assert abs(delta-main_result['mean_cost_difference']) < 1e-7 and not main_result['adopt']
    for p, group in policies.items():
        failed = sum(r['fail']=='True' for r in group)
        completed = sum(r['complete']=='True' for r in group)
        print('E1',p,'n',len(group),'cost',round(statistics.mean(float(r['cost']) for r in group),6),
              'failures',failed,'completed',completed)

    docs = rows(RESULT/'documents/fact_scores.csv.gz')
    totals = defaultdict(lambda:[0,0])
    for r in docs:
        if r['split']=='TEST':
            totals[r['provider']][0] += int(r['hit'])
            totals[r['provider']][1] += 1
    assert totals=={'http':[190,191], 'firecrawl':[191,191], 'jina':[191,191]}
    print('E2 correct/eligible',dict(totals))
    receipts = rows(RESULT/'documents/request_receipts.csv')
    assert len(receipts)==360 and len(docs)==1731
    with tarfile.open(ROOT/'snapshots/provider_responses.tar.gz') as archive:
        for r in receipts:
            name = 'doc_responses/'+r['provider']+'_'+r['doc']+'.txt'
            with archive.extractfile(name) as response:
                assert hashlib.sha256(response.read()).hexdigest()==r['sha256']

    routing = rows(RESULT/'documents/routing_test_facts.csv.gz')
    for route in sorted(set(r['route'] for r in routing)):
        chosen = [r for r in routing if r['route']==route]
        n = len({r['doc'] for r in chosen})
        efficiency = sum(int(r['hit']) for r in chosen)/n
        assert n==40 and efficiency==4.775
        print('E3',route,'verified facts/request',efficiency)
    downstream = rows(RESULT/'documents/downstream_episodes.csv.gz')
    assert len(downstream)==6000
    for name in {r['route'] for r in downstream}:
        group = [r for r in downstream if r['route']==name]
        assert sum(r['lookup']=='True' for r in group)==578
        assert sum(r['fail']=='True' for r in group)==5
        assert sum(r['complete']=='True' for r in group)==940

    representatives = defaultdict(list)
    for r in agents:
        if r['seed']=='17':
            representatives[r['policy']].append(r)
    for c in read_json(RESULT/'posttraining/final_agent_contrasts.json'):
        d = pair_means(representatives[c['candidate']],representatives[c['comparison']])
        assert abs(d-c['mean_cost_difference']) < 1e-7
        print(c['experiment'],c['candidate'],c['comparison'],'paired cost delta',round(d,6))
    assert len(agents)==28000
    assert len(rows(RESULT/'posttraining/grpo_rollouts.csv.gz'))==3072
    assert len(rows(RESULT/'train_counterfactuals.csv.gz'))==48000
    assert len(rows(RESULT/'real_discharge_inventory.csv.gz'))==3485
    print('All observation replays passed.')


if __name__=='__main__':
    main()
