from paths_es import *
import time
def original():
    dest=out('legacy_numeric');bundle=predictor();p,mods,tab,ref,ttl,oldfees,lam,margin=bundle
    from policy import boot
    lock=json.loads((out('policy')/'lock.json').read_text());fees=lock['fees'];cal=scenario(9286401,4000);times=[];rng=np.random.default_rng(1121)
    funcs={'region':lambda c:tab[num.region_keys(c)]}
    for name,(m,rel,rich) in mods.items():
        funcs['module_'+name]=(lambda c,m=m,rel=rel,rich=rich:num.override(num.predicted(m,c,rich),np.zeros(c['n'],int),rich,rel,lam,margin))
    for f in funcs.values():f(num.subset(cal,[0]))
    for i in range(144):
        c=num.subset(cal,[i])
        for name in rng.permutation(list(funcs)):
            start=time.process_time_ns();funcs[name](c);times.append(dict(root=i,arm=name,cpu_ns=time.process_time_ns()-start))
    ts=pd.DataFrame(times);output(ts,dest/'timing.csv')
    base_ns=pd.read_csv(out('policy')/'calibration_timing.csv').query('method=="VoI7"').cpu_ns.median()
    newfees={**oldfees,**(.05*ts.groupby('arm').cpu_ns.median()/base_ns).to_dict()}
    newfees.update({k:fees['fixed'] if k in ['reuse','measure','physics'] else fees['rules'] if k in ['TTL','dependency','margin'] else fees[k] for k in num.NMS})
    c=scenario(9286471,24000);y=sim.evaluate_actions(c,p)[0]
    acts,hit=num.calculate(c,p,mods,tab,ref,ttl,newfees,lam,margin);summ=[];frames=[]
    for name,(a,amt) in acts.items():
        r=num.action_results(y,a,amt);res=num.frame_rec(r)
        summ.append(dict(arm=name,old_or_new='new timing with old decision rules',raw_cost=y['cost'][np.arange(c['n']),0,a].mean(),**res))
        frames.append(pd.DataFrame(dict(arm=name,root=np.arange(c['n']),action=a,fee=np.broadcast_to(amt,len(a)),cost=r['cost'],fail=r['fail'],complete=r['complete'])))
    output(pd.DataFrame(summ),dest/'summary.csv');output(pd.concat(frames),dest/'replayed_frozen_policy.csv.gz')
    # Recreate the original published action and outcome rows using original unaltered settings and original 11k seed.
    import replay_numeric
    num.SPEC['simulation']['seeds']['FINAL']=json.loads((BASE/'es3_run/config/preregistered.json').read_text())['simulation']['seeds']['FINAL']
    import io,contextlib
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):replay_numeric.main()
    write(dest/'original_replay.json',json.loads(buf.getvalue()))
    cal=scenario(9286401,4000);yc=sim.evaluate_actions(cal,p)[0];u=[]
    for name in num.NMS:
        a=num.base(cal,p,name,ttl);rr=num.action_results(yc,a,newfees[name])
        u.append(dict(arm=name,absolute_EOD_upper=num.clopper(int(rr['fail'].sum()),4000),**num.frame_rec(rr)))
    df=pd.DataFrame(u);m=df.loc[df.arm.eq('measure'),'complete'].iloc[0]
    df['eligible']=(df.absolute_EOD_upper<=.02)&(df.complete>=m-.01);output(df,dest/'calibration_classical.csv')
def documents():
    import importlib.util
    spec=importlib.util.spec_from_file_location('release_documents_v3',BASE/'es3_run/src/documents.py')
    d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
    dest=out('released_sources');d.W=dest;d.main()
    old=json.loads((BASE/'es3_run/results/documents/capacity_sources.json').read_text())
    fresh=json.loads((dest/'capacity_sources.json').read_text())
    key=lambda r:(r['group'],[(v['revision'],v['sha256'],v['line'],v['text'],v['value'],v['unit']) for v in r['records']])
    assert sorted(map(key,old))==sorted(map(key,fresh))
    write(dest/'verified.json',dict(modules=len(fresh),record_versions=2*len(fresh),identical_to_archived=True,source_archives={f.name:sha(f) for f in RAW.glob('*.tgz')}))
if __name__=='__main__':{'numeric':original,'docs':documents}[sys.argv[1]]()
