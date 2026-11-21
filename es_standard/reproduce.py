"""Rebuild every scored baseline from the inputs in this distribution."""
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
SCRIPTS = ROOT / 'src'
ENV = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')

def main():
    for name in ['work', 'results', 'delivery']:
        (ROOT / name).mkdir(exist_ok=True)
    steps = [
        ['tree_baselines.py', 'xgb'],
        ['tree_baselines.py', 'rf'],
        ['lstm_baseline.py'],
        ['electrochem_baseline.py'],
        ['matched_features.py'],
        ['matched_trees.py', 'xgb'],
        ['matched_trees.py', 'rf'],
        ['compare.py'],
        ['verify.py'],
        ['make_report.py'],
    ]
    for script, *args in steps:
        print('Running', script, *args, flush=True)
        subprocess.run([sys.executable, str(SCRIPTS / script), *args], cwd=ROOT, env=ENV, check=True)

if __name__ == '__main__':
    main()
