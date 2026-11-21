"""Export the assigned job, observable evidence, and three recorded decisions for each FINAL root."""
import json
import pandas as pd
from common import RESULT, ROOT
from simulator import make


def main():
    c = make('FINAL')
    numeric = pd.read_csv(RESULT/'final_episodes.csv.gz')
    agent = pd.read_csv(RESULT/'posttraining/final_agent_episodes.csv.gz')
    frames = [numeric[numeric.policy==name] for name in ('VoI','learned')]
    frames.append(agent[(agent.policy=='R1') & (agent.seed==17)])
    frames = [f.sort_values('episode').reset_index(drop=True) for f in frames]
    episodes = []
    for i in range(c['n']):
        rows = []
        for f in frames:
            r = f.iloc[i]
            rows.append([int(r.action),int(r.plan),bool(r.doc_read),bool(r.complete),bool(r.fail),
                         round(float(r.work_done),3),round(float(r.cost),5)])
        episodes.append([frames[0].episode.iloc[i],int(c['cat'][i]),round(float(c['work'][i]),2),
                         round(float(c['deadline'][i]),2),round(float(c['age'][i]),2),
                         round(float(c['cache'][i,0]),2),rows])
    template = (ROOT/'src/operator_template.html').read_text(encoding='utf-8')
    (ROOT/'operator_replay.html').write_text(template.replace('__EPISODE_DATA__',json.dumps(episodes,
          ensure_ascii=True,separators=(',',':'))),encoding='utf-8')


if __name__ == '__main__':
    main()
