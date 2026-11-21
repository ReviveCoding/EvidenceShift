"""Run the independent EvidenceShift panels in dependency order."""
from pathlib import Path
import argparse,subprocess,sys,os,zipfile,json,hashlib
HERE=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--panels',nargs='*',default=['battery','policy','cache','queue','market','stress','sampling','agent','dispatch','sequential','verification','operations','archive','sources','documents'])
    ap.add_argument('--cpu',type=int,default=None,help='single available core for timed numeric experiments')
    args=ap.parse_args();env=os.environ.copy();env.setdefault('EVIDENCESHIFT_RAW',str(HERE.parent/'raw'));env.setdefault('ES_BASE',str(HERE.parent/'base'))
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    base=Path(env['ES_BASE']);raw=Path(env['EVIDENCESHIFT_RAW']);raw.mkdir(exist_ok=True,parents=True)
    if not (base/'es3_run/config/design_lock.json').exists():
        base.mkdir(exist_ok=True,parents=True)
        with zipfile.ZipFile(HERE.parent/'upstream/EvidenceShift_Research_Transfer_Reproduction.zip') as z:z.extractall(base)
    programs={'battery':['real_cells.py'],'policy':['policy.py'],'cache':['systems.py cache'],'queue':['systems.py queue'],'market':['secondary.py market'],'stress':['secondary.py stress'],'sampling':['secondary.py audit'],'agent':['docs_agent.py agents'],'dispatch':['dispatch_suite.py'],'sequential':['sequential.py'],'verification':['validate_more.py math','validate_more.py timing','validate_more.py cells','tie_checks.py'],'operations':['operations.py fraction','operations.py queue','operations.py slot','operations.py asset'],'archive':['history.py numeric'],'sources':['history.py docs'],'documents':['docs_agent.py prepare','checked_generation.py','docs_agent.py score','compare_decoder.py']}
    for panel in args.panels:
        if panel not in programs:raise ValueError(panel)
        for cmd in programs[panel]:
            script,*inputs=cmd.split();runenv=env.copy()
            if panel=='documents':
                if script=='docs_agent.py':
                    runenv['ES_TEXT_BACKEND']='prepare' if inputs==['prepare'] else 'checked_bf16'
                    inputs=['docs'];runenv['USE_TORCH']='0'
                runenv['MALLOC_ARENA_MAX']='1';runenv['MALLOC_TRIM_THRESHOLD_']='65536'
                runenv['OMP_NUM_THREADS']='4';runenv['MKL_NUM_THREADS']='4';runenv['ONEDNN_PRIMITIVE_CACHE_CAPACITY']='0';runenv['DNNL_PRIMITIVE_CACHE_CAPACITY']='0'
            cmd=[sys.executable,str(HERE/'src'/script),*inputs]
            if panel in ['policy','cache','verification','archive'] and hasattr(os,'sched_getaffinity'):
                allowed=os.sched_getaffinity(0);core=args.cpu if args.cpu is not None else max(allowed);cmd=['taskset','-c',str(core),*cmd]
            print('Running',panel,script,*inputs,flush=True);subprocess.run(cmd,env=runenv,check=True)
if __name__=='__main__':main()
