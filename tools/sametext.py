#!/usr/bin/env python3
"""sametext.py LABEL [REF] -- llama-server args...  Three prompts at temperature 0: saves the text, compares it with run REF, prints buffer sizes and peak memory.
Only meaningful with LLAMA_MOE_CACHE_BIAS=0: the routing preference makes the text depend on what is cached."""
import json, os, re, signal, subprocess, sys, threading, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from memwatch import snap
signal.signal(signal.SIGALRM, lambda *a: sys.exit('time limit reached')); signal.signal(signal.SIGTERM, lambda *a: sys.exit('stopped')); signal.alarm(int(os.environ.get('LIMIT', '100')))
i = sys.argv.index('--'); lab = sys.argv[1]; ref = sys.argv[2] if i > 2 else None; args = sys.argv[i+1:]
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); port = '18184'; n = int(os.environ.get('NTOK', '40'))
item = 'Item {0}: the {1} crate holds {2} parts and leaves on day {3}. '
long = ''.join(item.format(k, ('red', 'blue', 'green')[k % 3], 7*k % 23 + 2, k % 9 + 1) for k in range(1, 31)) + 'Which green crates leave on day 4, and how many parts do they hold together?'
P = ['Name three uses of a paper clip, one line each, and say which one is the safest for a small child to try out.', long, 'Write a Python function that merges two sorted lists.']
a = snap(); peak = [a['wired']]; stop = threading.Event()
def watch():
    while not stop.wait(0.7): peak[0] = max(peak[0], snap()['wired'])
log = open(f'{R}/results/{lab}.log', 'w')
p = subprocess.Popen([os.environ.get('ENG', R + '/engine/src/build-arm/bin') + '/llama-server', '--host', '127.0.0.1', '--port', port, '-np', '1', '-fit', 'off', '-ngl', '99'] + args, stdout=log, stderr=log, env=dict(os.environ, LLAMA_MOE_CACHE_DIRECT_IO='1', LLAMA_MOE_CACHE_PROF='1'))
threading.Thread(target=watch, daemon=True).start(); out = []; tm = []
try:
    for _ in range(120):
        if p.poll() is not None: sys.exit(f'{lab}: server exited, see results/{lab}.log')
        try: urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2); break
        except Exception: time.sleep(0.5)
    for q in P:
        b = {'messages': [{'role': 'user', 'content': q}], 'max_tokens': n, 'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}}
        r = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=90))
        m = r['choices'][0]['message']; out.append((m.get('reasoning_content') or '') + (m.get('content') or '')); tm.append(r['timings'])
finally: p.terminate(); p.wait(20); stop.set()
json.dump(out, open(f'{R}/results/{lab}.same.json', 'w'))
t = open(f'{R}/results/{lab}.log', errors='ignore').read()
print(f"{lab}: peak {peak[0]-a['wired']:.2f} GB | prompts " + ' '.join(f"{x['prompt_n']}t/{x['prompt_ms']/1000:.1f}s" for x in tm) + ' | write ' + ' '.join(f"{x['predicted_per_second']:.1f}" for x in tm) + ' tok/s')
print('  compute buffers MiB: ' + ' '.join(re.findall(r'compute buffer size\s*=\s*([\d.]+) MiB', t)))
if ref:
    o = json.load(open(f'{R}/results/{ref}.same.json')); print(f'  same text as {ref}: ' + ' '.join('yes' if x == y else 'NO' for x, y in zip(out, o)))
