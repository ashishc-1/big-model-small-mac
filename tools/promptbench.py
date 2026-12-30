#!/usr/bin/env python3
"""promptbench.py LABEL PORT -- llama-server args...  Times how fast prompts of several sizes are read."""
import json, os, signal, subprocess, sys, time, urllib.request
signal.signal(signal.SIGALRM, lambda *a: sys.exit('time limit reached')); signal.alarm(int(os.environ.get('LIMIT', '100')))
lab, port = sys.argv[1], sys.argv[2]; args = sys.argv[4:]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(R + '/tools/bench.py').read() + open(R + '/tools/simcache.py').read() + open(R + '/tools/hc_to_q8.py').read()
P = [x for x in [('short', 'Explain in two sentences why the sky is blue but sunsets are red, for a curious teenager.'), ('medium', src[:1500] + '\n\nWhat does this do, in one sentence?')] + ([('long', src[1500:8500] + '\n\nWhat does this do, in one sentence?')] if os.environ.get('LONG', '1') == '1' else []) if x[0] in os.environ.get('ONLY', 'short,medium,long').split(',')]
log = open(f'{R}/results/{lab}.log', 'w')
p = subprocess.Popen([os.environ.get('ENG', f'{R}/engine/src/build-arm/bin') + '/llama-server', '--host', '127.0.0.1', '--port', port, '-np', '1', '-fit', 'off', '-ngl', '99', '-cram', '0'] + args, stdout=log, stderr=log, env=dict(os.environ, LLAMA_MOE_CACHE_DIRECT_IO='1'))
try:
    for _ in range(120):
        if p.poll() is not None: sys.exit(f'{lab}: server exited, see results/{lab}.log')
        try: urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2); break
        except Exception: time.sleep(0.5)
    out = []
    for n, q in P:
        r = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps({'messages': [{'role': 'user', 'content': q}], 'max_tokens': 24, 'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}}).encode(), {'Content-Type': 'application/json'}), timeout=90)); t = r['timings']
        out.append(f"{n} {t['prompt_n']} tok in {t['prompt_ms']/1000:.1f}s ({t['prompt_per_second']:.0f}/s)")
    fp = [l for l in subprocess.run(['footprint', '-p', str(p.pid)], capture_output=True, text=True).stdout.split('\n') if 'Footprint' in l]; print(f'{lab}: ' + ' | '.join(out) + ' | ' + (fp[0].split('Footprint:')[1].split('(')[0].strip() if fp else ''), flush=True)
finally: p.terminate(); p.wait(20)
