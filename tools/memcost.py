#!/usr/bin/env python3
"""memcost.py LABEL -- llama-server args...  System memory taken by the model after loading, a long prompt and a reply, with its buffer list."""
import collections, json, os, re, signal, subprocess, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from memwatch import snap
signal.signal(signal.SIGALRM, lambda *a: sys.exit('time limit reached')); signal.alarm(int(os.environ.get('LIMIT', '80')))
lab, args = sys.argv[1], sys.argv[3:]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); port = '18182'
src = open(R + '/tools/bench.py').read() + open(R + '/tools/simcache.py').read(); a = snap(); log = open(f'{R}/results/{lab}.log', 'w')
p = subprocess.Popen([R + '/engine/src/build-arm/bin/llama-server', '--host', '127.0.0.1', '--port', port, '-np', '1', '-fit', 'off', '-ngl', '99', '-cram', '0', '-v'] + args, stdout=log, stderr=log, env=dict(os.environ, LLAMA_MOE_CACHE_DIRECT_IO='1'))
def ask(q, n):
    r = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps({'messages': [{'role': 'user', 'content': q}], 'max_tokens': n, 'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}}).encode(), {'Content-Type': 'application/json'}), timeout=75)); return r['timings']
try:
    for _ in range(100):
        if p.poll() is not None: sys.exit(f'{lab}: server exited')
        try: urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2); break
        except Exception: time.sleep(0.5)
    b = snap(); t = ask(src[:int(os.environ.get('CHARS', '4500'))] + '\n\nExplain this in detail.', int(os.environ.get('NTOK', '120'))); c = snap()
    print(f"{lab}: wired by the model {b['wired']-a['wired']:.1f} GB after loading, {c['wired']-a['wired']:.1f} GB in use | free {c['free']:.1f} GB, swapped out {1000*(c['out']-a['out']):.0f} MB | prompt {t['prompt_n']} tok at {t['prompt_per_second']:.0f}/s, reply {t['predicted_per_second']:.1f} tok/s")
finally: p.terminate(); p.wait(20)
s = collections.Counter()
for l in open(f'{R}/results/{lab}.log', errors='ignore'):
    m = re.search(r'(\S+) +(model|KV|RS|compute|output|layer input|rotation) buffer size = +([\d.]+) MiB', l)
    if m and not m[1].startswith('CPU_Mapped'): s[m[1] + ' ' + m[2]] += float(m[3])
    m = re.search(r'MoE cache size = +([\d.]+) MiB', l)
    if m: s['expert cache'] = max(s['expert cache'], float(m[1]))
print('   MiB:', {k: round(v) for k, v in s.most_common() if v > 15})
