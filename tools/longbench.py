#!/usr/bin/env python3
"""longbench.py LABEL NTOK -- llama-server args...  Six varied prompts in one session: writing speed, SSD reads and the peak system memory above the start."""
import json, os, re, signal, subprocess, sys, threading, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from memwatch import snap
signal.signal(signal.SIGALRM, lambda *a: sys.exit('time limit reached')); signal.signal(signal.SIGTERM, lambda *a: sys.exit('stopped')); signal.alarm(int(os.environ.get('LIMIT', '170')))
lab, n, args = sys.argv[1], int(sys.argv[2]), sys.argv[4:]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); port = '18183'
P = ['Write a Python class for a thread-safe LRU cache with a time limit per entry, and explain the main choices.', 'Write a short story about a lighthouse keeper who finds a message in a bottle.', 'How many ways can 8 people sit around a round table if two of them refuse to sit together? Show the steps.',
     'Draft a polite email to a client explaining that a project will be two weeks late, and offer two options.', 'Explain how vaccines train the immune system, for a 12-year-old.', 'Write a Roblox Luau script for a round timer with an intermission, and list the edge cases it handles.']
a = snap(); peak = [a['wired']]; low = [a['free'] + a['files']]; stop = threading.Event()
def watch():
    while not stop.wait(1.5): b = snap(); peak[0] = max(peak[0], b['wired']); low[0] = min(low[0], b['free'] + b['files'])
log = open(f'{R}/results/{lab}.log', 'w'); p = subprocess.Popen([os.environ.get('ENG', R + '/engine/src/build-arm/bin') + '/llama-server', '--host', '127.0.0.1', '--port', port, '-np', '1', '-fit', 'off', '-ngl', '99'] + args, stdout=log, stderr=log, env=dict(os.environ, LLAMA_MOE_CACHE_DIRECT_IO='1', LLAMA_MOE_CACHE_PROF='1'))
threading.Thread(target=watch, daemon=True).start(); rows = []
try:
    for _ in range(120):
        if p.poll() is not None: sys.exit(f'{lab}: server exited, see results/{lab}.log')
        try: urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2); break
        except Exception: time.sleep(0.5)
    for q in P[:int(os.environ.get('NP', '6'))]:
        r = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps({'messages': [{'role': 'user', 'content': q}], 'max_tokens': n, 'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}}).encode(), {'Content-Type': 'application/json'}), timeout=120)); rows.append(r['timings'])
finally: p.terminate(); p.wait(20); stop.set()
b = snap(); t = open(f'{R}/results/{lab}.log', errors='ignore').read(); g = lambda e: int((re.search(e, t) or [0, 0])[1]); tok = sum(r['predicted_n'] for r in rows); sp = [r['predicted_n']/r['predicted_ms']*1000 for r in rows]
mb = (g(r'misses (\d+) \|') + g(r'lookahead read (\d+)'))*float(os.environ.get('EXPERT_MB', '1.382'))/tok  # size of one expert, 1.382 MB on Flash-Next Q2_0
print(f"{lab}: {tok/sum(r['predicted_ms'] for r in rows)*1000:.1f} tok/s (" + ' '.join(f'{x:.0f}' for x in sp) + f") over {tok} | {mb:.0f} MB read per token | model memory peak {peak[0]-a['wired']:.1f} GB, least available {low[0]:.1f} GB, swapped out {1000*(b['out']-a['out']):.0f} MB", flush=True)
