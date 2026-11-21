"""Rebuild from the original EvidenceShift source trees, without using the deliverable's measured scores as model input."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,sys,os,argparse
parser=argparse.ArgumentParser();parser.add_argument('--jobs',type=int,default=2);parser.add_argument('--calamine-path',default='/tmp/es38-pkgs');parser.add_argument('--prepared-inputs',action='store_true',help='Use the supplied extracted physical traces including the four forecast prefixes.');args=parser.parse_args()
ROOT=Path(__file__).resolve().parents[2];H=ROOT/'es_run38';SRC=H/'src';python=sys.executable
env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
env['PYTHONPATH']=args.calamine_path+os.pathsep+env.get('PYTHONPATH','')
def run(script,*a):subprocess.run([python,str(SRC/script),*map(str,a)],cwd=ROOT,env=env,check=True)
def comp(src,name):subprocess.run(['c++','-O3','-std=c++17','-fPIC','-shared',str(SRC/src),'-o',str(H/'cache'/name)],check=True)
for dir in ['cache','out','locks','log']: (H/dir).mkdir(parents=True,exist_ok=True)
comp('borrowing.cpp','borrow.so');comp('policy_tree.cpp','policy_tree.so')
if not args.prepared_inputs:
 run('download.py');run('data.py');run('calce.py')
run('basefit.py','fit','nasa');run('onset_new.py','nasa');run('legacy_ops.py','fit','nasa');run('physical.py','nasa','rc','electro')
from neural import MODES,SEEDS,F
from stages import selectmode
with ThreadPoolExecutor(args.jobs) as pool:
 list(pool.map(lambda s:run('neural.py','state15',s),SEEDS));assert selectmode('state15')
 jobs=[(m,s,'all') for m in MODES if m!='state15' for s in SEEDS]+[('state15',s,c) for c in F for s in SEEDS]
 list(pool.map(lambda j:run('neural.py',*j),jobs))
run('ready_nets.py','nasa');run('stages.py','oof');run('es_oof.py');run('points.py','core','nasa');run('bands.py','nasa');run('release_run.py')
run('stress.py','nasa');run('stress.py','external');run('secondary_run.py','nasa');run('secondary_run.py','external')
run('typed_policy.py');run('legacy_policy.py');run('check_enum.py');run('policy_audit.py');run('profile_models.py');run('metrics.py','nasa','policy_metrics')
for tag in ['nasa','external']:
 run('onset_bounds.py',tag);run('legacy_ops.py',tag);run('interactions.py',tag);run('ancillary.py',tag)
run('supplement.py','nasa','policy_more');run('primary_panel.py')
