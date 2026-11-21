from data import *
sys.path.insert(0,str(BASE/'es_improve/src'))
import dispatch_test as dt
O=HERE/'out/policy'
k=dt.make_kernel()
cal=dt.collect('cal',1503970,240,k,choices=['fixed','adaptive_boundary_0.65'])
test=dt.collect('test',1503971,600,k,choices=['fixed','adaptive_boundary_0.65'])
rr=pd.concat([cal,test]);rr.to_csv(O/'archived_dispatch_replay.csv.gz',index=False)
old=pd.read_csv(BASE/'es_improve/results/dispatch/assets.csv.gz')
m=rr.merge(old,on=['phase','horizon','asset','arm'],suffixes=('_new','_old'),validate='one_to_one');err=max((m[s+'_new']-m[s+'_old']).abs().max() for s in ['cost','eod','complete','reads'])
from selector import fit,choose
from paths_es import predictor,scenario
p,*_=predictor();trees=fit(p);c=scenario(1503991,24000);act,h=choose(c,p,trees,'Exact31');orig=pd.read_csv(BASE/'es_improve/results/selector/repeat_roots.csv.gz');old=orig[orig.arm=='Exact31'].sort_values('root').action.to_numpy()
info=dict(dispatch_rows=len(m),max_abs_diff=err,Exact31_roots=len(act),Exact31_mismatches=int(np.sum(act!=old)))
(O/'archived_policy_replay.json').write_text(json.dumps(info))
