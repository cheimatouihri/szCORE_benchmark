# One command for every algorithm in this repository (needs only Python 3.11+):
#   python run.py                                   list the algorithms
#   python run.py <algorithm>                       list its stages
#   python run.py <algorithm> <stage> [--key value ...]
# Each folder's stages.toml says exactly what a stage runs. Commands run from that folder, in its environment.

import os, sys, subprocess
# Install tomli to use stages.toml with python versions < 3.11.
# If this fails, manually pip install tomli in the .venv.
try:
    import tomllib
except ModuleNotFoundError:
    import subprocess, sys, site, importlib
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", "tomli"])
    site.addsitedir(site.getusersitepackages())
    importlib.invalidate_caches()
    import tomli as tomllib

ROOT = os.path.dirname(os.path.abspath(__file__))
FOLDERS = {n: os.path.join(ROOT, 'algorithms', n) for n in sorted(os.listdir(os.path.join(ROOT, 'algorithms')))
           if os.path.exists(os.path.join(ROOT, 'algorithms', n, 'stages.toml'))}  # only folders with stages
FOLDERS['shared'] = os.path.join(ROOT, 'shared')
VENVS = {'algorithm': '.venv', 'scoring': os.path.join(ROOT, 'shared', '.venv-scoring')}

args = sys.argv[1:]
if not args or args[0] not in FOLDERS:
    sys.exit('usage: python run.py <algorithm> [<stage> [--key value ...]]\nalgorithms: ' + ', '.join(FOLDERS))
folder = FOLDERS[args[0]]
spec = tomllib.load(open(os.path.join(folder, 'stages.toml'), 'rb'))
if len(args) == 1 or args[1] not in spec['stages']:
    print(f'stages of {args[0]} (python run.py {args[0]} <stage> [--key value ...]):')
    for name, stage in spec['stages'].items():
        print(f'  {name:15s} {stage["about"]}')
    print('options and defaults:', ', '.join(f'--{k} {v}' for k, v in spec.get('defaults', {}).items()))
    sys.exit()

stage, values = spec['stages'][args[1]], dict(spec.get('defaults', {}))
values.update(zip([a.lstrip('-') for a in args[2::2]], args[3::2]))
cmd = stage['run']
for _ in range(3):  # defaults may refer to each other, e.g. reference = "../../data/{dataset}"
    cmd = cmd.format(**values)
venv = os.path.join(folder, VENVS[stage.get('env', 'algorithm')])
env = dict(os.environ, PATH=os.path.join(venv, 'bin') + os.pathsep + os.environ['PATH']) if os.path.isdir(venv) else None
print(f'[{os.path.relpath(folder, ROOT)}] $ {cmd}', flush=True)
sys.exit(subprocess.call(cmd, shell=True, cwd=folder, env=env))
