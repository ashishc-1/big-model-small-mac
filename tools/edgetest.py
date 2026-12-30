#!/usr/bin/env python3
"""edgetest.py LABEL -- llama-server args...  Prompts of every length around the batch limits of the cache, short exact replies saved for comparison. Finds crashes at the boundaries."""
import json, os, signal, subprocess, sys, time, urllib.request
signal.signal(signal.SIGALRM, lambda *a: sys.exit('time limit reached')); signal.alarm(int(os.environ.get('LIMIT', '110')))
lab, args = sys.argv[1], sys.argv[3:]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); port = '18184'; log = open(f'{R}/results/{lab}.log', 'w')
p = subprocess.Popen([os.environ.get('ENG', R + '/engine/src/build-arm/bin') + '/llama-server', '--host', '127.0.0.1', '--port', port, '-np', '1', '-fit', 'off', '-ngl', '99', '-cram', '0'] + args, stdout=log, stderr=log, env=dict(os.environ, LLAMA_MOE_CACHE_DIRECT_IO='1'))
def post(path, d): return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}{path}', json.dumps(d).encode(), {'Content-Type': 'application/json'}), timeout=60))
out = {}; bad = None
try:
    for _ in range(120):
        if p.poll() is not None: sys.exit(f'{lab}: server exited while loading')
        try: urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2); break
        except Exception: time.sleep(0.5)
    words = post('/tokenize', {'content': open(R + '/README.md').read()})['tokens']
    for n in [int(x) for x in os.environ.get('SIZES', '1,2,5,8,27,30,31,32,33,34,35,36,37,40,63,64,65,68').split(',')]:
        try: r = post('/completion', {'prompt': (words*3)[n*3:n*3 + n], 'n_predict': 8, 'temperature': 0, 'cache_prompt': False})
        except Exception as e: bad = f'{n} tokens: {type(e).__name__}'; break
        assert r['timings']['prompt_n'] == n, r['timings']; out[n] = r['content']
finally:
    if p.poll() is None: p.terminate(); p.wait(20)
json.dump(out, open(f'{R}/results/{lab}.json', 'w')); print(f'{lab}: {len(out)} sizes passed' + (f', FAILED at {bad}, exit {p.returncode}' if bad else ''), flush=True)
