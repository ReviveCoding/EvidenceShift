"""Full study rebuild and scoring with bounded forward passes on external cells."""
import argparse,os,sys,subprocess,tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
p=argparse.ArgumentParser();p.add_argument('--raw',action='store_true');p.add_argument('--jobs',type=int,default=2);args=p.parse_args()
root=Path.cwd();h=root/'es_run38';src=h/'src';report=Path(__file__).resolve().parent
base_env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
def run(f,*a,env=None):subprocess.run([sys.executable,str(f),*map(str,a)],cwd=root,env=env or base_env,check=True)
def go(s,*a):run(src/s,*a)
if args.jobs<1:raise ValueError('--jobs must be positive')
for n in ['out','out/tables','locks','log','cache']:(h/n).mkdir(exist_ok=True,parents=True)
for f,name in [('borrowing.cpp','borrow.so'),('policy_tree.cpp','policy_tree.so')]:
 subprocess.run(['c++','-O3','-std=c++17','-fPIC','-shared',str(src/f),'-o',str(h/'cache'/name)],check=True)
if args.raw:
 for s in ['download.py','data.py','calce.py']:go(s)
run(report/'normalize_empty.py')
go('basefit.py','fit','nasa');go('onset_new.py','nasa');go('legacy_ops.py','fit','nasa');go('physical.py','nasa','rc','electro')
sys.path.insert(0,str(src));os.environ.update({k:base_env[k] for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']})
from neural import F,MODES,SEEDS
from stages import selectmode
with ThreadPoolExecutor(args.jobs) as pool:
 list(pool.map(lambda s:go('neural.py','state15',s),SEEDS));assert selectmode('state15')
 js=[(m,s,'all') for m in MODES if m!='state15' for s in SEEDS]+[('state15',s,c) for c in F for s in SEEDS]
 list(pool.map(lambda j:go('neural.py',*j),js))
go('ready_nets.py','nasa');go('stages.py','oof');go('es_oof.py');go('points.py','core','nasa');go('bands.py','nasa')
from release_run import prepare
prepare()
go('basefit.py','external')
with tempfile.TemporaryDirectory(prefix='es38_rebuild_') as work:
 isolated={**base_env,'TMPDIR':work}
 run(report/'infer_stream.py',*MODES,env=isolated);run(report/'point_by_cell.py',env=isolated)
go('physical.py','external','rc','electro');go('onset_new.py','external');go('legacy_ops.py','external')
go('bands.py','external');go('points.py','extras','external')
for tag in ['nasa','external']:
 go('sibling.py',tag);go('metrics.py',tag,'score','bandmetrics');go('stress.py',tag);go('supplement.py',tag,'stress','meta')
 go('onset_bounds.py',tag);go('ancillary.py',tag);go('interactions.py',tag);go('audit.py',tag)
go('supplement.py','nasa','sibling');go('typed_policy.py');go('legacy_policy.py');go('check_enum.py');go('policy_audit.py');go('profile_models.py')
go('metrics.py','nasa','policy_metrics');go('supplement.py','nasa','policy_more');go('primary_panel.py')
run(report/'profile_heads.py');run(report/'external_subgroups.py')
