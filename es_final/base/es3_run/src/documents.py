"""Release-family benchmark, source-defined engineering parameters and their operational use."""
import ast,hashlib,tarfile,json,re
from datetime import datetime,timezone
import numpy as np,pandas as pd
from study import OUT,RAW,V1,write
W=OUT/'documents';W.mkdir(exist_ok=True)
class Facts(ast.NodeVisitor):
    def __init__(self):self.path=[];self.f={}
    def put(self,k,v,kind,node):self.f['.'.join(self.path+[k])]=(float(v),kind,int(node.lineno))
    def visit_ClassDef(self,n):
        self.path.append(n.name);self.generic_visit(n);self.path.pop()
    def visit_FunctionDef(self,n):
        self.path.append(n.name);args=n.args.posonlyargs+n.args.args
        self.put('n_positional',len([a for a in args if a.arg not in ['self','cls']]),'count',n)
        for a,d in zip(args[-len(n.args.defaults):] if n.args.defaults else [],n.args.defaults):
            if isinstance(d,ast.Constant) and type(d.value) in [int,float] and np.isfinite(d.value):self.put('default.'+a.arg,d.value,'numeric default',d)
        self.generic_visit(n);self.path.pop()
    visit_AsyncFunctionDef=visit_FunctionDef
    def visit_Dict(self,n):
        for key,value in zip(n.keys,n.values):
            if isinstance(key,ast.Constant) and isinstance(key.value,str) and isinstance(value,ast.Constant) and type(value.value) in [int,float] and np.isfinite(value.value):
                unit=re.search(r'\[([^\]]+)\]$',key.value);self.put(key.value,value.value,unit[1] if unit else 'numeric literal',value)
        self.generic_visit(n)
def load(archive):
    out={}
    with tarfile.open(archive) as f:
        for m in f:
            path=m.name.split('/',1)[-1]
            if not path.startswith('src/') or not path.endswith('.py') or not m.isfile():continue
            raw=f.extractfile(m).read()
            try:t=ast.parse(raw.decode('utf8'));vis=Facts();vis.visit(t)
            except (SyntaxError,UnicodeDecodeError):continue
            if vis.f:out[path]=dict(facts=vis.f,sha=hashlib.sha256(raw).hexdigest(),stamp=m.mtime,version=m.name.split('/')[0].split('-')[-1],lines=raw.decode('utf8').splitlines())
    return out
def token(s):return hashlib.sha256(('6619:'+s).encode()).hexdigest()
def raw_record(pkg,path,field,rec):
    value,unit,line=rec['facts'][field]
    return dict(package=pkg,path=path,field=field,revision=rec['version'],asof=rec['stamp'],sha256=rec['sha'],line=line,text=rec['lines'][line-1].strip(),value=value,unit=unit)
def main():
    groups=[];parameters=[];revisions={}
    for pkg in ['pybamm','progpy']:
        old=load(RAW/(pkg+'_previous.tgz'));new=load(RAW/(pkg+'.tgz'))
        for path in sorted(old.keys()&new.keys()):
            a,b=old[path],new[path];revisions[pkg]=[a['stamp'],b['stamp']]
            assert a['stamp']<b['stamp'],(pkg,revisions[pkg])
            common=set(a['facts'])&set(b['facts'])
            if not common:continue
            changed=sorted([k for k in common if a['facts'][k][:2]!=b['facts'][k][:2]],key=token)
            field=(changed or sorted(common,key=token))[0]
            groups.append(dict(group=pkg+'/'+path,changed=bool(changed),records=[raw_record(pkg,path,field,z) for z in [a,b]]))
            for fld in sorted(common):
                if fld.endswith('Nominal cell capacity [A.h]'):
                    parameters.append(dict(group=pkg+'/'+path,records=[raw_record(pkg,path,fld,z) for z in [a,b]]));break
    changed=sorted([g for g in groups if g['changed']],key=lambda g:token(g['group']));same=sorted([g for g in groups if not g['changed']],key=lambda g:token(g['group']))
    selected=changed[:120]+same[:max(0,120-len(changed))]
    assert len(selected)==120 and len({g['group'] for g in selected})==120
    selected=sorted(selected,key=lambda g:token('split'+g['group']))
    for j,g in enumerate(selected):g['split']='DEV' if j<60 else 'CAL' if j<80 else 'TEST'
    write(W/'source_groups.json',selected);write(W/'capacity_sources.json',parameters)
    modes=['asof_old','asof_current','wrong_version','missing','same_semantics'];rows=[]
    for j,g in enumerate(selected):
        d=selected[(j+1)%len(selected)];src=g['records'];old,new=src
        for mode in modes:
            asof=old['asof'] if mode in ['asof_old','wrong_version'] else new['asof']
            expected=old if mode=='asof_old' else new if mode in ['asof_current','same_semantics'] else None
            pool=([new] if mode=='wrong_version' else [] if mode=='missing' else [dict(x) for x in src])+d['records']
            if mode=='same_semantics':
                pool[1]=dict(pool[1],text='    '+pool[1]['text']+'   # equivalent presentation')
            rng=np.random.default_rng(662+j);pool=[pool[i] for i in rng.permutation(len(pool))]
            matched=[rec for rec in pool if rec['path']==old['path'] and rec['package']==old['package'] and rec['field']==old['field']]
            valid=[rec for rec in matched if rec['asof']<=asof]
            found=max(valid,key=lambda z:z['asof']) if valid else None
            newest=max(matched,key=lambda z:z['asof']) if matched else None
            for arm,answer in [('time_scoped',found),('latest_only',newest),('metadata_only',None)]:
                correct=(answer is None and expected is None) or (answer is not None and expected is not None and (answer['value'],answer['unit'])==(expected['value'],expected['unit']))
                cited=correct and (answer is None or (answer['revision']==expected['revision'] and answer['path']==expected['path']))
                rows.append(dict(group=g['group'],split=g['split'],changed=g['changed'],mode=mode,arm=arm,correct=correct,source_correct=cited,abstained=answer is None,eligible=expected is not None))
    df=pd.DataFrame(rows);df.to_csv(W/'version_observations.csv.gz',index=False)
    df.groupby(['split','mode','arm']).agg(n=('correct','size'),groups=('group','nunique'),value_unit=('correct','mean'),value_unit_source=('source_correct','mean'),abstain=('abstained','mean')).to_csv(W/'version_metrics.csv')
    # Identical telemetry and tasks for paired real capacity records, with hidden capacity supplied to the evaluator only.
    distinct={}
    for g in sorted(parameters,key=lambda z:token(z['group'])):
        r=g['records'][1]
        if .05<=r['value']<=15:distinct.setdefault(r['value'],r)
    records=list(distinct.values());assert len(records)>=4
    rng=np.random.default_rng(6384);ops=[]
    for trial in range(400):
        pair=rng.choice(len(records),2,replace=False);soc=rng.uniform(.32,.85);amp=rng.uniform(.65,2.1)
        horizon=60*soc*np.array([records[k]['value'] for k in pair])/amp
        work=float(np.mean(horizon)*rng.uniform(.8,1.2));deadline=work*rng.uniform(.96,1.4)
        noise=np.clip(rng.normal(1,.06),.8,1.2)
        for ix,idx in enumerate(pair):
            r=records[idx];real=horizon[ix]*noise
            for arm in ['metadata','source_scoped','wrong_units_control']:
                number=1.9 if arm=='metadata' else r['value'];unit='mAh' if arm=='wrong_units_control' else 'A.h'
                # Retrieval cost applies even if unit verification rejects the response. A rejection holds the job.
                estimate=60*soc*number/amp
                run=(unit=='A.h' and deadline>=work and estimate>=work/.93)
                done=min(real,work)/work if run else 0.;incident=run and real<work
                cost=20*(1-done)+100*incident+.05*(arm!='metadata')+.2*amp*work*done/60
                ops.append(dict(pair=trial,member=ix,source=r['path'],capacity_Ah=r['value'],soc=soc,amp=amp,work=work,deadline=deadline,arm=arm,run=run,complete=done>=1-1e-9,EOD=incident,cost=cost))
    o=pd.DataFrame(ops);o.to_csv(W/'capacity_operations.csv.gz',index=False)
    o.groupby('arm').agg(n=('cost','size'),cost=('cost','mean'),completion=('complete','mean'),EOD=('EOD','mean')).to_csv(W/'capacity_metrics.csv')
    w=o.groupby(['pair','arm']).cost.mean().unstack();d=(w.source_scoped-w.metadata).to_numpy();bs=rng.choice(d,(4000,len(d))).mean(1)
    # Reuse vendor responses, never credit archive replays as newly billed requests.
    receipts=pd.read_csv(V1/'results/documents/request_receipts.csv');receipts.groupby('provider').agg(attempts=('doc','size'),unique_documents=('doc','nunique'),ok=('status',lambda x:np.mean(x=='ok')),wall_s_median=('latency_s','median'),reported_credits=('credits','sum')).to_csv(W/'prior_vendor_replay.csv')
    write(W/'summary.json',dict(available_groups=len(groups),genuinely_changed_available=len(changed),selected=len(selected),changed_selected=sum(g['changed'] for g in selected),changed_test=sum(g['changed'] for g in selected if g['split']=='TEST'),capacity_modules=len(parameters),distinct_admissible_capacity=len(records),metadata_capacity_Ah=1.9,paired_cost_delta=d.mean(),paired_cost_CI95=np.quantile(bs,[.025,.975]).tolist(),archive_commit_mtimes_UTC={k:[datetime.fromtimestamp(n,timezone.utc).isoformat() for n in v] for k,v in revisions.items()},historic_vendor_requests=len(receipts)))
    print('complete',len(selected),len(records),flush=True)
if __name__=='__main__':main()
