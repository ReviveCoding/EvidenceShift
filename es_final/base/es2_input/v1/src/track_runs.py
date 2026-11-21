"""Record the seven completed experiments in local MLflow and export verified metric values."""
import csv
import json
import os
os.environ.setdefault('MLFLOW_ALLOW_FILE_STORE', 'true')
os.environ.setdefault('MLFLOW_DISABLE_TELEMETRY', 'true')
import mlflow
from common import RESULT, WORK, digest, write_json


def read_csv(relative):
    with (RESULT / relative).open() as stream:
        return list(csv.DictReader(stream))


def main():
    mlflow.set_tracking_uri((WORK / 'mlruns').resolve().as_uri())
    experiment = mlflow.set_experiment('EvidenceShift')
    primary = json.loads((RESULT / 'final_decision.json').read_text())
    providers = [r for r in read_csv('documents/provider_metrics.csv') if r['split'] == 'TEST']
    routes = read_csv('documents/routing_metrics.csv')
    contrasts = json.loads((RESULT / 'posttraining/final_agent_contrasts.json').read_text())
    records = {
        'E1': ('final_decision.json', {'mean_cost_delta':primary['mean_cost_difference'],
                                      'risk_upper':primary['absolute_failure_upper95'],
                                      'completed_delta':primary['completion_difference']}),
        'E2': ('documents/provider_metrics.csv', {r['provider']+'_accuracy':float(r['accuracy']) for r in providers}),
        'E3': ('documents/routing_metrics.csv',
               {r['route']+'_facts_per_request':float(r['verified_facts_per_request']) for r in routes})}
    for c in contrasts:
        records[c['experiment']] = ('posttraining/final_agent_contrasts.json',
                {'mean_cost_delta':c['mean_cost_difference'], 'holm_p':c['holm_p'],
                 'completion_delta':c['completion_difference'], 'failure_delta':c['failure_difference']})
    logs = []
    for name, (source, metrics) in records.items():
        with mlflow.start_run(run_name=name) as run:
            mlflow.set_tags({'experiment_section':name, 'phase':'post_evaluation_archival'})
            mlflow.log_params({'source':source,'source_sha256':digest(RESULT/source)})
            mlflow.log_metrics(metrics)
            rid = run.info.run_id
        logged = mlflow.get_run(rid)
        assert logged.info.status == 'FINISHED' and logged.data.metrics == metrics
        logs.append(dict(experiment=name,run_id=rid,status=logged.info.status,source=source,metrics=logged.data.metrics))
    write_json(RESULT/'mlflow_runs.json',dict(backend='local file store',mlflow_version=mlflow.__version__,
               experiment_id=experiment.experiment_id,runs=logs))
    print(len(logs),'MLflow runs verified')


if __name__ == '__main__':
    main()
