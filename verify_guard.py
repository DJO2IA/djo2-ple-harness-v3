import argparse
import hashlib
import importlib.util
import os
import pathlib
import runpy
import sys

root = pathlib.Path(__file__).resolve().parent
path = root / '.gate_guard' / 'sitecustomize.py'
parser = argparse.ArgumentParser()
parser.add_argument('--sha256', required=True)
args = parser.parse_args()
expected = args.sha256
manifest = (root / 'guard.sha256').read_text().split()
if manifest != [expected, '.gate_guard/sitecustomize.py'] or path.resolve() != path or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
    raise SystemExit('GUARD_HASH_MISMATCH')
if os.environ.get('PLE_BLOCK_EXTERNAL_NET') != '1':
    raise SystemExit('GUARD_DISABLED')
existing = sys.modules.get('sitecustomize')
if existing is not None and pathlib.Path(getattr(existing, '__file__', '/')).resolve() != path:
    raise SystemExit('HOOK_SHADOWING')
if existing is None:
    spec = importlib.util.spec_from_file_location('sitecustomize', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
if pathlib.Path(sys.modules['sitecustomize'].__file__).resolve() != path:
    raise SystemExit('HOOK_SHADOWING')
print('GUARD_SHA256=' + expected, flush=True)
sys.argv = [str(root / 'test_guard.py')]
runpy.run_path(sys.argv[0], run_name='__main__')
