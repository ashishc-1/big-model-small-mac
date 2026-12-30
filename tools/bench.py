#!/usr/bin/env python3
"""bench.py LABEL NTOK PORT -- llama-server args...  Starts a server, times three prompts, stops the server it started."""
import sys, subprocess, json, time, urllib.request, os, re, signal
signal.signal(signal.SIGALRM, lambda *a: sys.exit('time limit reached')); signal.signal(signal.SIGTERM, lambda *a: sys.exit('stopped')); signal.alarm(int(os.environ.get('LIMIT', '80')))
lab, n, port = sys.argv[1], int(sys.argv[2]), sys.argv[3]; args = sys.argv[5:]; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = ['Write a Python function that parses an ISO 8601 duration string into seconds, with error handling and three unit tests.', 'Explain to a curious teenager why the sky is blue but sunsets are red.', 'A train leaves at 14:10 at 80 km/h, another leaves the same station at 14:40 at 110 km/h. When and where does the second catch up? Show your working.']
def swap(): return float(re.search(r'used = ([\d.]+)M', subprocess.check_output(['sysctl', '-n', 'vm.swapusage'], text=True))[1])
def post(path, d, t=100): return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}{path}', json.dumps(d).encode(), {'Content-Type': 'application/json'}), timeout=t))
ka = subprocess.Popen([f'{R}/engine/keepalive', os.environ.get('KA', '20000'), '600']) if os.environ.get('KA', '20000') != '0' else None
T0 = time.time(); s0 = swap(); log = open(f'{R}/results/{lab}.log', 'w')
p = subprocess.Popen([os.environ.get('ENG', f'{R}/engine/src/build-arm/bin') + '/llama-server', '--host', '127.0.0.1', '--port', port, '--no-ui', '-np', '1', '-fit', 'off', '-ngl', '99', '-cram', '0'] + args, stdout=log, stderr=log, env=dict(os.environ, LLAMA_MOE_CACHE_DIRECT_IO='1'))
try:
    for _ in range(140):
        if p.poll() is not None: sys.exit(f'{lab}: server exited {p.returncode}, see results/{lab}.log')
        try: urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2); break
        except Exception: time.sleep(0.5)
    print(f'ready after {time.time()-T0:.0f}s', flush=True); out = []; txt = []; peak = 0
    for q in P:
        r = post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': q}], 'max_tokens': n, 'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}})
        t = r['timings']; out.append((t['predicted_n'], t['predicted_ms'], t.get('draft_n', 0), t.get('draft_n_accepted', 0))); txt.append(r['choices'][0]['message']['content'])
        fp = subprocess.run(['footprint', '-p', str(p.pid)], capture_output=True, text=True).stdout; m = re.search(r'Footprint: ([\d.]+) (\w+)', fp); peak = m[0] if m else '?'
    json.dump(txt, open(f'{R}/results/{lab}.json', 'w'), indent=1)
    tn, tm = sum(o[0] for o in out), sum(o[1] for o in out); dn, da = sum(o[2] for o in out), sum(o[3] for o in out)
    print(f"{lab}: {tn/tm*1000:.1f} tok/s overall | code {out[0][0]/out[0][1]*1000:.1f}, prose {out[1][0]/out[1][1]*1000:.1f}, maths {out[2][0]/out[2][1]*1000:.1f} | draft accepted {da}/{dn} | {peak} | swap {s0:.0f}->{swap():.0f} MB", flush=True)
finally:
    p.terminate(); p.wait(20)
    if ka: ka.kill()
