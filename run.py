"""Command-line interface for the AQD-IDA study. No integration by default."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
L96 = ROOT / 'experiments/lorenz96'
SHQG = ROOT / 'experiments/shqg'
TOOLS = ROOT / 'tools'
EXPERIMENTS = {
    'l96-main': (L96, 'run_final_alpha.py', '--suite', 'independent'),
    'l96-dependent': (L96, 'run_final_alpha.py', '--suite', 'dependent'),
    'l96-inflation': (L96, 'run_inflation_final.py'),
    'shqg-main': (SHQG, 'run_shqg_both.py', '--experiment', 'main'),
    'shqg-budget': (SHQG, 'run_shqg_both.py', '--experiment', 'budget'),
    'shqg-noise': (SHQG, 'run_shqg_both.py', '--experiment', 'noise'),
    'shqg-ensemble': (SHQG, 'run_ensemble_inflation.py', '--experiment', 'ensemble'),
    'shqg-inflation': (SHQG, 'run_ensemble_inflation.py', '--experiment', 'inflation'),
}

def call(folder, *args):
    print('+', folder.name, *args, flush=True)
    subprocess.run([sys.executable, '-u', *args], cwd=folder, check=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', nargs='?', default='check',
                   choices=['check','figures','plan','smoke','run','collect','tables'])
    p.add_argument('--experiment',choices=EXPERIMENTS,help='Default: all experiments')
    p.add_argument('--source',choices=['archive','fresh'],help='Export source (default: archive)')
    p.add_argument('--workers', type=int, default=1)
    a = p.parse_args()
    if a.workers < 1:
        p.error('Use at least one worker.')
    if a.experiment and a.action in ('check','smoke'):
        p.error('Checks and smoke tests cover both models.')
    if a.source and a.action not in ('figures','tables'):
        p.error('--source applies to figures and tables.')
    names=[a.experiment] if a.experiment else list(EXPERIMENTS)
    for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ.update(JAX_PLATFORMS='cpu', MPLBACKEND='Agg', DASK_SCHEDULER='synchronous')
    if a.action in ('run','check','smoke'):
        external=ROOT/'external'
        files=[]
        if any(x.startswith('l96') for x in names):
            files.append('models/lorenz96.py')
        if any(x.startswith('shqg') for x in names):
            files.extend(['models/shqg.py','utils/ensemble.py','data/shqg/data_t63.zarr','data/shqg/test_t21_t31.zarr'])
        for item in files:
            if not (external/'dajax'/item).exists():
                sys.exit(f'Missing external/dajax/{item}. From the repository root run: git clone https://github.com/leducvn/dajax.git external/dajax')
        os.environ['PYTHONPATH']=os.pathsep.join(filter(None,[str(external),os.environ.get('PYTHONPATH')]))
    if a.action in ('figures','tables'):
        from tools.results import export
        export(names, a.source or 'archive', a.action)
    elif a.action == 'check':
        call(TOOLS, 'verify_results.py')
        for folder, script in [(L96,'test_section3.py'), (L96,'test_paired.py'),
                               (SHQG,'test_shqg.py'), (SHQG,'test_panel.py')]:
            call(folder, script)
    elif a.action == 'smoke':
        for script in ['run_final_alpha.py','run_inflation_final.py']:
            call(L96, script, '--profile','smoke','--workers',str(a.workers))
        call(SHQG, 'test_panel.py','--smoke')
    else:
        errors = []
        for name in names:
            folder, script, *args = EXPERIMENTS[name]
            print(name,flush=True)
            if a.action=='plan':
                args.append('--dry-run' if folder==L96 else '--plan')
            elif a.action=='collect':
                args.append('--collect-only')
            else:
                args.extend(['--workers',str(a.workers)])
            try:
                call(folder,script,*args)
            except subprocess.CalledProcessError:
                errors.append(name)
        if errors:
            raise SystemExit('Check the logs for: '+', '.join(errors))

if __name__ == '__main__':
    main()
