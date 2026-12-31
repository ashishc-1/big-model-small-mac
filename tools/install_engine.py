#!/usr/bin/env python3
"""Copies the freshly built engine libraries into engine/app, which the launcher uses."""
import glob, os, shutil, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if '--paths-only' not in sys.argv:
    if not os.path.exists(f'{R}/engine/app/llama-server'): # first installation: the server and every library next to it
        B = os.environ.get('ENG', f'{R}/engine/src/build-arm/bin'); os.makedirs(f'{R}/engine/app', exist_ok=True)
        for f in ['llama-server'] + [os.path.basename(x) for x in glob.glob(f'{B}/lib*.dylib')]: shutil.copy2(f'{B}/{f}', f'{R}/engine/app/{f}', follow_symlinks=False)
    for l in ('libllama', 'libggml', 'libggml-base', 'libggml-cpu', 'libggml-metal', 'libggml-blas'):
        f = [x for x in glob.glob(f'{R}/engine/app/{l}.*.*.*.dylib') if not os.path.islink(x)][0]
        s = os.environ.get('ENG', f'{R}/engine/src/build-arm/bin') + '/' + os.path.basename(f); shutil.copy(s, f + '.new'); os.replace(f + '.new', f)
    # the server itself, so that changes in tools/server reach the launcher
    B = os.environ.get('ENG', f'{R}/engine/src/build-arm/bin')
    for f in ('libllama-server-impl.dylib', 'llama-server', *[os.path.basename(x) for x in glob.glob(f'{B}/libllama-common.*.*.*.dylib') + glob.glob(f'{B}/libmtmd.*.*.*.dylib')]):
        if os.path.exists(f'{R}/engine/app/{f}') and os.path.exists(f'{B}/{f}'):
            shutil.copy(f'{B}/{f}', f'{R}/engine/app/{f}.new'); os.replace(f'{R}/engine/app/{f}.new', f'{R}/engine/app/{f}')
# the copies must find their libraries next to themselves, not in the build folder
import subprocess
for f in glob.glob(f'{R}/engine/app/*'):
    if os.path.islink(f) or not (f.endswith('.dylib') or os.path.basename(f) == 'llama-server'): continue
    t = subprocess.run(['otool', '-l', f], capture_output=True, text=True).stdout.splitlines()
    old = [l.split()[1] for i, l in enumerate(t) if l.strip().startswith('path ') and 'LC_RPATH' in ''.join(t[max(0, i-2):i]) and l.split()[1].startswith('/')]
    for o in old: subprocess.run(['install_name_tool', '-rpath', o, '@loader_path', f], check=True, capture_output=True)
    if old: subprocess.run(['codesign', '-f', '-s', '-', f], check=True, capture_output=True)
# prove that it starts on its own
v = subprocess.run([f'{R}/engine/app/llama-server', '--version'], capture_output=True, text=True)
if v.returncode: raise SystemExit('the installed engine does not start: ' + (v.stderr or v.stdout).strip()[:300])
print('engine/app updated')
