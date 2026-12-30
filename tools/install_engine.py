#!/usr/bin/env python3
"""Copies the freshly built engine libraries into engine/app, which the launcher uses."""
import glob, os, shutil
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for l in ('libllama', 'libggml', 'libggml-base', 'libggml-cpu', 'libggml-metal', 'libggml-blas'):
    f = [x for x in glob.glob(f'{R}/engine/app/{l}.*.*.*.dylib') if not os.path.islink(x)][0]
    s = os.environ.get('ENG', f'{R}/engine/src/build-arm/bin') + '/' + os.path.basename(f); shutil.copy(s, f + '.new'); os.replace(f + '.new', f)
print('engine/app updated')
