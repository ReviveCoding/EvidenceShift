"""Run each panel in a separate process to bound RAM and retain its raw outcomes."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FITS = ('historic', 'core_raw', 'aug_raw', 'aug_median', 'aug_drop', 'aug_last')
PANELS = {
    'battery': [('battery_data.py',), *[('battery_model.py', arm) for arm in FITS],
                ('battery_model.py','collect'), ('battery_model.py','sensors'), ('battery_eval.py',)],
    'adaptation': [('adapt.py',)],
    'thermal': [('hot_transfer.py','extract'), ('hot_transfer.py','assess')],
    'tails': [('tail_transfer.py',), ('tail_transfer.py','hot'), ('tail_eval.py',)],
    'onset': [('onset.py',)],
    'selector': [('selector.py',)],
    'replication': [('selector_repeat.py',)],
    'cache': [('cache_test.py',)],
    'dispatch': [('dispatch_test.py',)],
    'delay': [('delay_stress.py',)],
    'documents': [('doc_versions.py','prepare'),('unit_records.py',),('doc_decode.py',),('doc_versions.py','score')],
    'tables': [('analysis_tables.py',)]
}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panels',nargs='+',choices=PANELS,default=list(PANELS))
    args=parser.parse_args()
    for panel in args.panels:
        for script,*params in PANELS[panel]:
            env=os.environ.copy()
            env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MALLOC_ARENA_MAX='1')
            if script in ('doc_versions.py','unit_records.py'):env['USE_TORCH']='0'
            if script=='doc_decode.py':
                env.update(ES_GENERATION_THREADS='2',ES_ROWS_PER_BLOCK='1',ONEDNN_PRIMITIVE_CACHE_CAPACITY='0',DNNL_PRIMITIVE_CACHE_CAPACITY='0',MALLOC_TRIM_THRESHOLD_='65536')
            print(panel,script,*params,flush=True)
            subprocess.run([sys.executable,str(ROOT/'src'/script),*params],env=env,check=True)

if __name__=='__main__':main()
