"""Local Gymnasium and FastAPI reference harness backed by a versioned SQLite event log."""
import hashlib,json,sqlite3
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from agent_state import KEYS,MASK,TOKENS,prompt
from posttrain import panel
from run_policy import Learner  # Resolve the class in the original sealed CPU checkpoint.
class BatteryEnv(gym.Env):
    metadata={'render_modes':[]}
    def __init__(self,P):
        self.P=P;self.action_space=spaces.Discrete(8);self.observation_space=spaces.Discrete(len(KEYS))
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);p=self.P
        self.root=int((options or {}).get('root',self.np_random.integers(p.c['n'])));self.calls=0;self.read=False;self.act=None;self.finished=False;self.future=0
        self.state=int(p.infos[self.root,0]);return self.state,{'allowed':np.flatnonzero(MASK[self.state]).tolist(),'text':prompt(KEYS[self.state])}
    def step(self,action):
        if self.finished:raise RuntimeError('episode ended')
        a=int(action);self.calls+=1;reward=0.;end=False;trunc=False;event='ok';out=None
        if not 0<=a<8 or not MASK[self.state,a]:event='invalid_action'
        elif a==4:
            self.read=True;self.state=int(self.P.infos[self.root,1]);event='document'
        elif a<4:
            self.act=a;self.state=int(self.P.keys[self.root,int(self.read),self.future,a]);event='forecast'
        else:
            out={k:v[self.root,int(self.read),self.future,self.act,a-5].item() for k,v in self.P.rewards.items()}
            reward=-out['cost'];end=True;event='hold' if a==7 else 'executed'
        if self.calls>=6 and not end:
            trunc=True;event='budget_exhausted'
            cost=20+(.05 if self.read else 0)+([0,.05,.2,1.2][self.act] if self.act is not None else 0)
            out={'cost':cost,'complete':False,'fail':False,'work_done':0.,'unserved':1.};reward=-cost
        self.finished=end or trunc
        info={'event':event,'remaining':6-self.calls,'allowed':[] if self.finished else np.flatnonzero(MASK[self.state]).tolist(),'text':prompt(KEYS[self.state])}
        if out is not None:info['outcome']=out
        return self.state,float(reward),end,trunc,info

class Start(BaseModel):
    root:int=Field(ge=0)
class Action(BaseModel):
    expected_version:int=Field(ge=0);request_id:str=Field(min_length=1,max_length=100);action:int
def create_app(P,db):
    app=FastAPI();path=str(db)
    def conn():
        c=sqlite3.connect(path,timeout=5,isolation_level=None);c.execute('PRAGMA busy_timeout=5000');return c
    with conn() as dbh:
        dbh.execute('PRAGMA journal_mode=WAL')
        dbh.execute('CREATE TABLE IF NOT EXISTS episodes (id TEXT PRIMARY KEY, root INTEGER NOT NULL, version INTEGER NOT NULL)')
        dbh.execute('CREATE TABLE IF NOT EXISTS events (episode TEXT, request TEXT, version INTEGER, action INTEGER, payload TEXT, response TEXT, PRIMARY KEY(episode, request), UNIQUE(episode,version))')
    def replay(c,eid):
        row=c.execute('SELECT root,version FROM episodes WHERE id=?',(eid,)).fetchone()
        if not row:raise HTTPException(404,'episode not found')
        env=BatteryEnv(P);state,info=env.reset(seed=0,options={'root':row[0]})
        for (a,) in c.execute('SELECT action FROM events WHERE episode=? ORDER BY version',(eid,)):
            state,_,_,_,info=env.step(a)
        return env,row[1],{'state':state,'version':row[1],'info':info}
    @app.post('/episodes')
    def start(req:Start):
        if req.root>=P.c['n']:raise HTTPException(422,'root out of range')
        from uuid import uuid4
        eid=uuid4().hex
        with conn() as c:
            c.execute('INSERT INTO episodes VALUES(?,?,0)',(eid,req.root));_,_,res=replay(c,eid)
        return dict(id=eid,**res)
    @app.get('/episodes/{eid}')
    def status(eid:str):
        with conn() as c:return replay(c,eid)[2]
    @app.post('/episodes/{eid}/steps')
    def step(eid:str,req:Action):
        c=conn();payload=json.dumps(req.model_dump(),sort_keys=True)
        try:
            c.execute('BEGIN IMMEDIATE')
            past=c.execute('SELECT payload,response FROM events WHERE episode=? AND request=?',(eid, req.request_id)).fetchone()
            if past:
                if past[0]!=payload:raise HTTPException(409,'different request body')
                c.commit();return json.loads(past[1])
            env,version,_=replay(c,eid)
            if version!=req.expected_version or env.finished:raise HTTPException(409,'version or terminal conflict')
            state,reward,end,trunc,info=env.step(req.action)
            res={'state':state,'version':version+1,'reward':reward,'terminated':end,'truncated':trunc,'info':info}
            c.execute('INSERT INTO events VALUES(?,?,?,?,?,?)',(eid,req.request_id,version+1,req.action,payload,json.dumps(res)))
            c.execute('UPDATE episodes SET version=? WHERE id=?',(version+1,eid));c.commit();return res
        finally:c.close()
    @app.get('/runs/{name}/report')
    def report(name:str):
        from common import RESULT
        if name not in ('final','cal_b'):raise HTTPException(404,'unknown run')
        return json.loads((RESULT/(name+'_decision.json')).read_text())
    return app
if __name__=='__main__':
    import uvicorn
    from common import WORK
    uvicorn.run(create_app(panel('DEV'),WORK/'service.sqlite'),host='127.0.0.1',port=8769)
